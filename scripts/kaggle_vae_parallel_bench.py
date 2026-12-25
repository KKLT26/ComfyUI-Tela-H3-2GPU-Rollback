#!/usr/bin/env python3
"""
Kaggle Physical 2x T4 M2.8 Benchmark:
  Native Dual-GPU Video VAE Temporal Parallel Decode (`TELA_VAE_PARALLEL=0` vs `1`)
  + Standalone `/v1/h3/vae_decode` Endpoint (both DiT-parked and DiT-resident).

Fixed controls:
  - Branch: feat/v0.5.0-vae-parallel (unified tela_2gpu_tp_eval.patch verified by SHA-256)
  - Base checkpoint: minimax_h3_ref2va_pruned_int8_convrot.safetensors
  - Text encoder: qwen3vl_32b_minimax_h3_int4.safetensors
  - Video VAE: minimax_h3_video_vae_int8_convrot.safetensors (INT8 ConvRot)
  - LoRA: minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors (0.75:fold, TELA_H3_INT8_FOLD_FP32=1)
  - 1184x672, 73 frames, 8 steps, euler, cfg=1.0, audio=generate, qkv-chunk=4096
  - Spark ON, spark-reblock-reuse=off, host_exchange 16 MiB, ram-budget=24gb

Stages:
  Stage 0: CUDA self-tests (`p2p-bench --test-fold-fp32 / --test-sp2-comm / --test-int8-swiglu-branch`)
  Stage 1: Direct `/v1/h3/vae_decode` 1-GPU vs physical 2-GPU bit-exact parity & speedup across
           t=12 (41f, 2 chunks), t=17 (57f, 3 chunks odd), t=22 (73f, 4 chunks 672p x3 warm),
           t=27 (89f, 5 chunks odd 672p), both U8 and F32, both after /free and DiT-resident.
  Stage 2: End-to-end 8-step 73f 1184x672 audio=generate persistent `tela serve` A/B:
           TP2 :fold (VAE 1gpu vs 2gpu) and SP2 :fold (VAE 1gpu vs 2gpu), asserting bit-exact MP4 SHA-256!
"""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

RELEASE_BRANCH = os.environ.get("TELA_RELEASE_BRANCH", "feat/v0.5.0-vae-parallel")
RELEASE_REF = os.environ.get("TELA_RELEASE_REF", RELEASE_BRANCH)
EXPECTED_PATCH_SHA256 = "34fa9db44fabf32449c75f01672659f7f99d2677dd96e9f8280b93500a9a56e9"
UPSTREAM_COMMIT = "3fe81c8"

WORK = Path("/kaggle/working/vae_parallel_bench")
LOGS = WORK / "logs"
OUT_MP4_DIR = WORK / "mp4"
CSV_PATH = WORK / "vae_parallel_results.csv"
JSON_PATH = WORK / "vae_parallel_results.json"
SUMMARY_MD = WORK / "vae_parallel_summary.md"

MODELS_DIR = Path("/tmp/tela_models")
CACHE_DIR = Path("/tmp/tela_cache")
TELA_DIR = Path("/tmp/tela")
RELEASE_DIR = Path("/tmp/tela_release")
BUILD_DIR = TELA_DIR / "build_sm75"
TELA_BIN = BUILD_DIR / "tela"
P2P_BENCH_BIN = BUILD_DIR / "p2p-bench"
TOKENIZER_DIR = TELA_DIR / "native" / "assets" / "qwen2-tokenizer"

PROMPT = (
    "A cinematic medium tracking shot of a silver robot walking down a rain-slicked "
    "neon Tokyo alley at night, warm reflections on wet asphalt, gentle rain ambience."
)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log("$ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {' '.join(cmd)}")
    return r


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_req(port: int, method: str, path: str, body: bytes | None = None, content_type: str | None = None, timeout: float = 900.0) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        hdrs = {}
        if content_type:
            hdrs["Content-Type"] = content_type
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def parse_st_meta(data: bytes) -> dict:
    hdr_len = struct.unpack_from("<Q", data, 0)[0]
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    return hdr.get("__metadata__", {})


def prepare_repo_and_build() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    OUT_MP4_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not RELEASE_DIR.exists():
        run_cmd(["git", "clone", "--depth", "1", "--branch", RELEASE_BRANCH,
                 "https://github.com/KKLT26/ComfyUI-Tela-H3-2GPU-Rollback.git", str(RELEASE_DIR)])
    else:
        run_cmd(["git", "-C", str(RELEASE_DIR), "fetch", "origin", RELEASE_BRANCH])
        run_cmd(["git", "-C", str(RELEASE_DIR), "checkout", "-B", RELEASE_BRANCH, f"origin/{RELEASE_BRANCH}"])
    if RELEASE_REF != RELEASE_BRANCH:
        run_cmd(["git", "-C", str(RELEASE_DIR), "checkout", RELEASE_REF])

    patch_path = RELEASE_DIR / "tela-patch" / "tela_2gpu_tp_eval.patch"
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    log(f"Patch SHA-256: {patch_sha}")
    if EXPECTED_PATCH_SHA256 != "PENDING_M28_PATCH_SHA256" and patch_sha != EXPECTED_PATCH_SHA256:
        raise RuntimeError(f"Patch SHA mismatch! got={patch_sha} expected={EXPECTED_PATCH_SHA256}")

    if not TELA_DIR.exists():
        run_cmd(["git", "clone", "https://github.com/strayly/tela.git", str(TELA_DIR)])
    run_cmd(["git", "-C", str(TELA_DIR), "fetch", "--all"])
    run_cmd(["git", "-C", str(TELA_DIR), "reset", "--hard", UPSTREAM_COMMIT])
    run_cmd(["git", "-C", str(TELA_DIR), "clean", "-fd", "-e", "build_sm75"])
    run_cmd(["git", "-C", str(TELA_DIR), "apply", str(patch_path)])

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    run_cmd([
        "cmake", "-S", str(TELA_DIR / "native"), "-B", str(BUILD_DIR), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
        "-DTELA_BUILD_BENCH=ON",
    ])
    run_cmd(["cmake", "--build", str(BUILD_DIR), "--parallel", "--target", "tela-cli", "p2p-bench"])
    assert TELA_BIN.is_file() and P2P_BENCH_BIN.is_file()


def ensure_models() -> tuple[str, str]:
    from huggingface_hub import hf_hub_download, list_repo_files

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        (MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)

    # Match existing Kaggle model cache or download from Comfy-Org/MiniMax-H3
    repo = "Comfy-Org/MiniMax-H3"
    files = sorted(list_repo_files(repo))
    wanted = {
        "ckpt": ("diffusion_models", next(f for f in files if "ref2va" in f.lower() and "int8_convrot" in f.lower() and f.endswith(".safetensors"))),
        "te": ("text_encoders", next(f for f in files if "qwen3vl_32b" in f.lower() and "int4" in f.lower() and f.endswith(".safetensors"))),
        "vvae": ("vae", next(f for f in files if "video_vae" in f.lower() and "int8_convrot" in f.lower() and f.endswith(".safetensors"))),
        "avae": ("vae", next(f for f in files if "audio_vae" in f.lower() and f.endswith(".safetensors"))),
        "lora": ("loras", next(f for f in files if "turbo" in f.lower() and "8step" in f.lower() and f.endswith(".safetensors"))),
    }
    resolved = {}
    for k, (sub, rel) in wanted.items():
        dst_dir = MODELS_DIR / sub
        local_name = os.path.basename(rel)
        target = dst_dir / local_name
        if not target.exists():
            dl = hf_hub_download(repo, rel, local_dir=str(MODELS_DIR))
            if os.path.abspath(dl) != os.path.abspath(str(target)):
                os.symlink(dl, target)
        resolved[k] = local_name
        log(f"[model:{k}] {target} ({target.stat().st_size / (1024**3):.2f} GiB)")
    return resolved["ckpt"], resolved["lora"]


def start_serve(port: int, parallel_mode: str, ckpt: str, lora_name: str, vae_parallel: str, log_path: Path) -> tuple[subprocess.Popen, object, float]:
    fold_cache_dir = CACHE_DIR / "fold_cache"
    spill_dir = CACHE_DIR / "spill"
    work_dir = WORK / f"serve_work_{log_path.stem}"
    fold_cache_dir.mkdir(parents=True, exist_ok=True)
    spill_dir.mkdir(parents=True, exist_ok=True)
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    env = {k: v for k, v in os.environ.items() if not k.startswith("TELA_")}
    env["TELA_MODELS"] = str(MODELS_DIR)
    env["TELA_CACHE"] = str(CACHE_DIR)
    env["TELA_OVERWRITE"] = "1"
    env["TELA_H3_INT8_FOLD_FP32"] = "1"
    env["TELA_FOLD_CACHE"] = "1"
    env["TELA_FOLD_CACHE_DIR"] = str(fold_cache_dir)
    env["TELA_VAE_PARALLEL"] = vae_parallel
    cmd = [
        str(TELA_BIN), "serve",
        "--listen", f"127.0.0.1:{port}",
        "--work-dir", str(work_dir),
        "--spill-dir", str(spill_dir),
        "--offline",
        "--models", str(MODELS_DIR),
        "--checkpoint", ckpt,
        "--text-encoder", "qwen3vl_32b_minimax_h3_int4.safetensors",
        "--tokenizer", str(TOKENIZER_DIR),
        "--lora", f"{lora_name}:0.75:fold",
        "--quant", "dit=int8", "--quant", "text=auto", "--quant", "vae-video-dec=int8",
        "--spark", "on", "--spark-reblock-reuse", "off",
        "--sampler", "euler", "--steps", "8", "--cfg", "1.0",
        "--audio", "generate",
        "--qkv-chunk", "4096",
        "--preload-codecs", "off",
        "--ram-budget", "24gb",
        "--tp-transport", "host_exchange",
        "--tp-chunk-mb", "16",
        "--tp-timing", "on",
        "--allow-legacy-render",
    ]
    if parallel_mode == "tp2":
        cmd.extend(["--tp-devices", "0,1"])
    elif parallel_mode == "sp2":
        cmd.extend(["--sp-devices", "0,1"])
    else:
        raise ValueError(f"Unsupported parallel_mode: {parallel_mode!r}")

    lf = open(log_path, "wb")
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=lf)
    while time.time() - t0 < 600.0:
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"tela serve exited early rc={proc.returncode}:\n{log_path.read_text(errors='replace')[-2500:]}")
        try:
            st, body = http_req(port, "GET", "/health", timeout=3.0)
            if st == 200:
                info = json.loads(body.decode("utf-8"))
                if info.get("ready"):
                    assert info.get("parallel_mode") == parallel_mode, f"Wrong parallel_mode: {info}"
                    assert info.get("has_vae_decode") is True, f"has_vae_decode missing: {info}"
                    return proc, lf, time.time() - t0
        except AssertionError:
            proc.terminate()
            lf.close()
            raise
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    lf.close()
    raise TimeoutError("tela serve ready timeout")


def stop_serve(proc: subprocess.Popen, lf) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        lf.close()
    except Exception:
        pass


def stage1_api_benchmark(ckpt: str, lora_name: str) -> dict:
    import torch
    from safetensors.torch import load as st_load_bytes
    from safetensors.torch import save as st_save_bytes

    log("=== STAGE 1: Direct /v1/h3/vae_decode 1-GPU vs Physical 2-GPU ===")
    g = torch.Generator().manual_seed(20260401)
    cases = [
        ("t12_41f_672p", (1, 24, 12, 42, 74), 1),
        ("t17_57f_672p_odd", (1, 24, 17, 42, 74), 1),
        ("t22_73f_672p_x3", (1, 24, 22, 42, 74), 3),
        ("t27_89f_672p_odd", (1, 24, 27, 42, 74), 1),
    ]
    latents = {n: torch.randn(sh, generator=g, dtype=torch.float32) * 0.5 for n, sh, _ in cases}

    out = {"parked": {}, "resident_73f": {}}
    saved_ref: dict[str, dict[str, torch.Tensor]] = {}

    for mode_label, env_val in (("1gpu", "0"), ("2gpu", "1")):
        port = free_port()
        log_path = LOGS / f"stage1_{mode_label}.log"
        proc, lf, ready_s = start_serve(port, "tp2", ckpt, lora_name, env_val, log_path)
        try:
            log(f"[stage1:{mode_label}] ready in {ready_s:.2f}s")
            # 1a. Resident DiT 73f decode check (measures real ensure_vram + 2gpu parallel while TP2 DiT is resident!)
            req73 = st_save_bytes({"latent": latents["t22_73f_672p_x3"]}, metadata={"return_dtype": "u8"})
            t0 = time.time()
            st, body = http_req(port, "POST", "/v1/h3/vae_decode", body=req73, content_type="application/octet-stream")
            assert st == 200, f"resident decode HTTP {st}: {body[:300]!r}"
            res_wall = time.time() - t0
            res_meta = parse_st_meta(body)
            res_u8 = st_load_bytes(body)["frames"]
            out["resident_73f"][mode_label] = {
                "wall_s": round(res_wall, 3),
                "server_ms": float(res_meta["elapsed_ms"]),
                "parallel": res_meta["parallel"],
                "sha256": hashlib.sha256(res_u8.numpy().tobytes()).hexdigest(),
            }
            log(f"[stage1:{mode_label}] DiT-resident 73f U8: server={res_meta['elapsed_ms']}ms wall={res_wall:.2f}s par={res_meta['parallel']}")

            # 1b. Parked DiT (POST /free -> full VRAM on both T4s!)
            st_f, _ = http_req(port, "POST", "/free", body=b"")
            assert st_f == 200
            out["parked"][mode_label] = {}
            for name, shape, reps in cases:
                lat = latents[name]
                u8_ms_list = []
                last_u8 = None
                last_meta = {}
                for r_idx in range(reps):
                    req = st_save_bytes({"latent": lat}, metadata={"return_dtype": "u8"})
                    st, body = http_req(port, "POST", "/v1/h3/vae_decode", body=req, content_type="application/octet-stream")
                    assert st == 200, f"{name} u8 HTTP {st}: {body[:300]!r}"
                    last_meta = parse_st_meta(body)
                    u8_ms_list.append(float(last_meta["elapsed_ms"]))
                    last_u8 = st_load_bytes(body)["frames"]

                # Also check F32 exact parity once per shape
                req_f = st_save_bytes({"latent": lat}, metadata={"return_dtype": "f32"})
                st, body_f = http_req(port, "POST", "/v1/h3/vae_decode", body=req_f, content_type="application/octet-stream")
                assert st == 200
                f32_meta = parse_st_meta(body_f)
                f32_t = st_load_bytes(body_f)["frames"]

                u8_sha = hashlib.sha256(last_u8.numpy().tobytes()).hexdigest()
                f32_sha = hashlib.sha256(f32_t.numpy().tobytes()).hexdigest()
                if mode_label == "1gpu":
                    saved_ref[name] = {"u8_sha": u8_sha, "f32_sha": f32_sha}
                else:
                    assert u8_sha == saved_ref[name]["u8_sha"], f"U8 PARITY MISMATCH on {name}"
                    assert f32_sha == saved_ref[name]["f32_sha"], f"F32 PARITY MISMATCH on {name}"

                out["parked"][mode_label][name] = {
                    "u8_ms_all": u8_ms_list,
                    "u8_ms_med": round(statistics.median(u8_ms_list), 2),
                    "f32_ms": float(f32_meta["elapsed_ms"]),
                    "parallel": last_meta["parallel"],
                    "u8_sha256": u8_sha,
                    "f32_sha256": f32_sha,
                }
                log(f"  [parked:{mode_label}] {name:18s}: u8_med={statistics.median(u8_ms_list):.1f}ms f32={f32_meta['elapsed_ms']}ms par={last_meta['parallel']}")
        finally:
            stop_serve(proc, lf)

    assert out["resident_73f"]["1gpu"]["sha256"] == out["resident_73f"]["2gpu"]["sha256"], "DiT-resident 73f SHA mismatch!"
    return out


def stage2_e2e_benchmark(ckpt: str, lora_name: str) -> list[dict]:
    log("=== STAGE 2: End-to-End 8-step 73f 1184x672 audio=generate A/B ===")
    rows = []
    mp4_shas: dict[str, dict[str, str]] = {}
    for pmode in ("tp2", "sp2"):
        mp4_shas[pmode] = {}
        for vlabel, vval in (("vae_1gpu", "0"), ("vae_2gpu", "1")):
            port = free_port()
            log_path = LOGS / f"stage2_{pmode}_{vlabel}.log"
            proc, lf, ready_s = start_serve(port, pmode, ckpt, lora_name, vval, log_path)
            try:
                for run_idx in range(2):  # 1 warmup + 1 warm measured (seed=42)
                    out_mp4 = OUT_MP4_DIR / f"{pmode}_{vlabel}_r{run_idx}.mp4"
                    payload = json.dumps({
                        "prompt": PROMPT,
                        "out": str(out_mp4),
                        "size": "1184x672",
                        "frames": 73,
                        "steps": 8,
                        "sampler": "euler",
                        "cfg": 1.0,
                        "seed": 42,
                        "audio": "generate",
                    }).encode("utf-8")
                    t0 = time.time()
                    st, body = http_req(port, "POST", "/render", body=payload, content_type="application/json")
                    wall_s = time.time() - t0
                    assert st == 200, f"POST /render failed HTTP {st}: {body[:512]!r}"
                    rr = json.loads(body.decode("utf-8"))
                    sha = hashlib.sha256(out_mp4.read_bytes()).hexdigest()
                    mp4_shas[pmode][f"{vlabel}_r{run_idx}"] = sha
                    rows.append({
                        "parallel_mode": pmode,
                        "vae_mode": vlabel,
                        "run_idx": run_idx,
                        "ready_s": round(ready_s, 2),
                        "wall_s": round(wall_s, 2),
                        "dit_ms": round(float(rr.get("dit_ms", 0.0)), 1),
                        "decode_ms": round(float(rr.get("decode_ms", 0.0)), 1),
                        "encode_ms": round(float(rr.get("encode_ms", 0.0)), 1),
                        "io_ms": round(float(rr.get("io_ms", 0.0)), 1),
                        "sha256": sha,
                    })
                    log(f"  [{pmode}/{vlabel}/r{run_idx}] wall={wall_s:.2f}s dit={rr.get('dit_ms',0)/1000:.2f}s decode={rr.get('decode_ms',0)/1000:.2f}s sha={sha[:16]}")
            finally:
                stop_serve(proc, lf)
        # Compare r1 (warm prompt_cache=hit on both servers; r0 of the very first server is cold prompt_cache=miss)
        assert mp4_shas[pmode]["vae_1gpu_r1"] == mp4_shas[pmode]["vae_2gpu_r1"], (
            f"{pmode} warm MP4 r1 SHA mismatch: {mp4_shas[pmode]['vae_1gpu_r1']} vs {mp4_shas[pmode]['vae_2gpu_r1']}"
        )
        log(f"[PARITY PASS] {pmode} 1-GPU vs 2-GPU VAE warm MP4 SHA-256 IDENTICAL ({mp4_shas[pmode]['vae_2gpu_r1']})")
    return rows


def main() -> None:
    prepare_repo_and_build()
    log("=== STAGE 0: CUDA Self-Tests on Physical SM75 T4 ===")
    for flag in ("--test-fold-fp32", "--test-sp2-comm", "--test-int8-swiglu-branch"):
        run_cmd([str(P2P_BENCH_BIN), flag])

    ckpt, lora_name = ensure_models()
    s1 = stage1_api_benchmark(ckpt, lora_name)
    s2 = stage2_e2e_benchmark(ckpt, lora_name)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s2[0].keys()))
        w.writeheader()
        w.writerows(s2)

    report = {"stage1_api": s1, "stage2_e2e": s2}
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write concise summary markdown
    lines = ["# M2.8 Physical 2x T4 Video VAE Parallel Decode Results", ""]
    lines.append("## Stage 1: `/v1/h3/vae_decode` (1-GPU vs 2-GPU, Parked DiT)")
    lines.append("| Case | 1-GPU U8 (ms) | 2-GPU U8 (ms) | Speedup | Parity (U8 & F32) |")
    lines.append("|---|---:|---:|---:|---|")
    for name in s1["parked"]["1gpu"]:
        m0 = s1["parked"]["1gpu"][name]["u8_ms_med"]
        m1 = s1["parked"]["2gpu"][name]["u8_ms_med"]
        lines.append(f"| `{name}` | {m0:.1f} | {m1:.1f} | {m0/m1:.2f}x | bit-exact |")
    lines.append("")
    r0 = s1["resident_73f"]["1gpu"]["server_ms"]
    r1 = s1["resident_73f"]["2gpu"]["server_ms"]
    lines.append(f"- DiT-resident 73f 672p U8: 1-GPU `{r0:.1f} ms` vs 2-GPU `{r1:.1f} ms` (**{r0/r1:.2f}x**, bit-exact)")
    lines.append("")
    lines.append("## Stage 2: End-to-End 8-step 73f 1184x672 `audio=generate`")
    lines.append("| Mode | VAE | Run | Wall (s) | DiT (s) | Decode (s) | SHA-256 |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for r in s2:
        lines.append(
            f"| {r['parallel_mode']} | {r['vae_mode']} | {r['run_idx']} | {r['wall_s']:.2f} | "
            f"{r['dit_ms']/1000:.2f} | {r['decode_ms']/1000:.2f} | `{r['sha256'][:12]}` |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"ALL M2.8 PHYSICAL 2x T4 BENCHMARKS PASSED! Summary -> {SUMMARY_MD}")


if __name__ == "__main__":
    main()
