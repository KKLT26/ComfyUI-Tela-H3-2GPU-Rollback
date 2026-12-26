#!/usr/bin/env python3
"""
Kaggle Physical 2x T4 M2.8 Benchmark:
  Native Dual-GPU Video VAE Temporal Parallel Decode (`TELA_VAE_PARALLEL=0` vs `1`)
  + Standalone `/v1/h3/vae_decode` Endpoint (both DiT-parked and DiT-resident).

Fixed controls:
  - Branch: feat/v0.5.0-vae-parallel (unified tela_2gpu_tp_eval.patch verified by SHA-256)
  - Upstream base: https://github.com/sfumato-ai/tela.git @ 3fe81c8
  - Base checkpoint: Comfy-Org/MiniMax-H3 -> minimax_h3_ref2va_pruned_int8_convrot.safetensors
  - Text encoder: sfumato-ai/MiniMax-H3-INT4 -> qwen3vl_32b_minimax_h3_int4.safetensors (offloaded to /kaggle/working/_te_tmp)
  - Video VAE: Comfy-Org/MiniMax-H3 -> minimax_h3_video_vae_int8_convrot.safetensors (INT8 ConvRot)
  - Audio VAE: Comfy-Org/MiniMax-H3 -> minimax_h3_audio_vae_fp32.safetensors
  - LoRA: Comfy-Org/MiniMax-H3 -> minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors (0.75:fold, TELA_H3_INT8_FOLD_FP32=1)
  - 1184x672, 73 frames, 8 steps, euler, cfg=1.0, audio=generate, qkv-chunk=4096
  - Spark ON, spark-reblock-reuse=off, host_exchange 16 MiB, ram-budget=24gb

Stages:
  Stage 0: Kaggle build bootstrap (g++-13, cmake>=3.28, ninja, ffmpeg), SM75 build, & CUDA self-tests
           (`p2p-bench --test-fold-fp32 / --test-sp2-comm / --test-int8-swiglu-branch`)
  Stage 1: Direct `/v1/h3/vae_decode` 1-GPU vs physical 2-GPU bit-exact parity & speedup across
           t=12 (39f, 2 chunks), t=14 (47f, 3 chunks pad=3), t=17 (56f, 3 chunks odd),
           t=22 (73f, 4 chunks 672p x3 warm), t=27 (90f, 5 chunks odd 672p),
           both U8 and F32, both DiT-resident and after /free.
  Stage 2: End-to-end 8-step 73f 1184x672 audio=generate persistent `tela serve` A/B:
           TP2 :fold (reuses Stage 1 TP2 .telafold, VAE 1gpu vs 2gpu), then purge TP2 .telafold
           before SP2 :fold (VAE 1gpu vs 2gpu) so /tmp stays comfortably under Kaggle's 57.6 GiB cap.
           Asserts bit-exact warm MP4 SHA-256 and logs `[tela:vae]` GPU0/GPU1/seam timings.
"""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

RELEASE_BRANCH = os.environ.get("TELA_RELEASE_BRANCH", "feat/v0.5.0-vae-parallel")
RELEASE_REF = os.environ.get("TELA_RELEASE_REF", RELEASE_BRANCH)
EXPECTED_PATCH_SHA256 = "2964a25f6e7cfedf18c967c9f528f9964e52a7a96c23096df1acf621abd9731d"
UPSTREAM_COMMIT = "3fe81c8"

WORK = Path("/kaggle/working/vae_parallel_bench")
LOGS = WORK / "logs"
OUT_MP4_DIR = WORK / "mp4" / str(time.time_ns())
TE_OFFLOAD_DIR = Path("/kaggle/working/_te_tmp")
CSV_PATH = WORK / "vae_parallel_results.csv"
JSON_PATH = WORK / "vae_parallel_results.json"
SUMMARY_MD = WORK / "vae_parallel_summary.md"

MODELS_DIR = Path("/tmp/tela_models")
CACHE_DIR = Path("/tmp/tela_cache")
FOLD_CACHE_DIR = CACHE_DIR / "fold_cache"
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


def log_disk_headroom(tag: str) -> None:
    tmp_free = shutil.disk_usage("/tmp").free / (1024**3)
    work_free = shutil.disk_usage("/kaggle/working").free / (1024**3) if Path("/kaggle/working").exists() else 0.0
    log(f"[DISK:{tag}] /tmp free={tmp_free:.2f} GiB | /kaggle/working free={work_free:.2f} GiB")


def purge_fold_cache_blobs() -> None:
    """Remove .telafold payloads before switching TP2 -> SP2 while keeping .ckpt_digests for instant hashing."""
    if not FOLD_CACHE_DIR.exists():
        return
    removed = 0
    freed_gb = 0.0
    for p in list(FOLD_CACHE_DIR.glob("*.telafold*")):
        if p.is_file():
            sz = p.stat().st_size
            try:
                p.unlink()
                removed += 1
                freed_gb += sz / (1024**3)
            except OSError:
                pass
    log(f"[DISK] Purged {removed} .telafold cache file(s), freed {freed_gb:.2f} GiB")
    log_disk_headroom("post_purge")


def cleanup_te_offload() -> None:
    if TE_OFFLOAD_DIR.exists():
        shutil.rmtree(TE_OFFLOAD_DIR, ignore_errors=True)
        log(f"[CLEAN] Removed temporary TE offload dir {TE_OFFLOAD_DIR}")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_req(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 900.0,
) -> tuple[int, bytes]:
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


def checked_ms(meta, expected):
    if meta.get("parallel") != expected:
        raise RuntimeError(f"Expected {expected}, received {meta!r}")
    ms = float(meta["elapsed_ms"])
    if not math.isfinite(ms) or ms <= 0:
        raise RuntimeError(f"Invalid decode time: {ms}")
    return ms


def check_request_log(log_path, start_offset, expected):
    with log_path.open("rb") as f:
        f.seek(start_offset)
        text = f.read().decode("utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if "[tela:vae]" in ln]
    if expected == "2gpu":
        if len(lines) != 1 or not re.search(r"parallel=2gpu devs=0,1\b", lines[0]):
            raise RuntimeError(f"Missing physical dual VAE log for this render: {lines}")
    elif lines:
        raise RuntimeError(f"Unexpected parallel VAE log during single-GPU control: {lines}")
    return lines[-1] if lines else ""


def parse_last_vae_log(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if "[tela:vae]" in ln]
    return lines[-1] if lines else ""


def prepare_repo_and_build() -> str:
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    OUT_MP4_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FOLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    run_cmd(["nvidia-smi", "-L"])
    run_cmd(["nvidia-smi", "topo", "-m"])
    log_disk_headroom("start")

    if not (RELEASE_DIR / ".git").exists():
        run_cmd([
            "git", "clone", "--branch", RELEASE_BRANCH,
            "https://github.com/KKLT26/ComfyUI-Tela-H3-2GPU-Rollback.git",
            str(RELEASE_DIR),
        ])
    else:
        run_cmd(["git", "-C", str(RELEASE_DIR), "fetch", "origin", RELEASE_BRANCH])
    run_cmd([
        "git", "-C", str(RELEASE_DIR), "checkout", "--force",
        f"origin/{RELEASE_REF}" if RELEASE_REF == RELEASE_BRANCH else RELEASE_REF,
    ])

    patch_path = RELEASE_DIR / "tela-patch" / "tela_2gpu_tp_eval.patch"
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    log(f"[PATCH] ref={RELEASE_REF} sha256={patch_sha}")
    if EXPECTED_PATCH_SHA256 != "PENDING_M28_PATCH_SHA256" and patch_sha != EXPECTED_PATCH_SHA256:
        raise RuntimeError(f"Patch SHA mismatch! got={patch_sha} expected={EXPECTED_PATCH_SHA256}")

    build_id = f"{UPSTREAM_COMMIT}:{patch_sha}"
    stamp_file = BUILD_DIR / ".m28_vae_patch_stamp"
    if not (TELA_BIN.exists() and P2P_BENCH_BIN.exists() and stamp_file.exists() and stamp_file.read_text().strip() == build_id):
        deps_sh = (
            "set -euo pipefail; "
            "apt-get update -qq; "
            "apt-get install -y -qq software-properties-common ninja-build ffmpeg > /dev/null; "
            "if ! command -v g++-13 > /dev/null 2>&1; then "
            "  add-apt-repository -y ppa:ubuntu-toolchain-r/test > /dev/null 2>&1; "
            "  apt-get update -qq; "
            "  apt-get install -y -qq g++-13 > /dev/null; "
            "fi; "
            "pip install -q 'cmake>=3.28' 'huggingface_hub[hf_transfer]' safetensors"
        )
        log("[DEPS] Ensuring g++-13, cmake>=3.28, ninja, ffmpeg, huggingface_hub[hf_transfer]...")
        run_cmd(["bash", "-lc", deps_sh])

        if not (TELA_DIR / ".git").exists():
            run_cmd(["git", "clone", "https://github.com/sfumato-ai/tela.git", str(TELA_DIR)])
        run_cmd(["git", "-C", str(TELA_DIR), "fetch", "--all"])
        run_cmd(["git", "-C", str(TELA_DIR), "reset", "--hard", UPSTREAM_COMMIT])
        run_cmd(["git", "-C", str(TELA_DIR), "clean", "-fd", "-e", "build_sm75"])
        run_cmd(["git", "-C", str(TELA_DIR), "apply", str(patch_path)])
        log("[PATCH] Applied cleanly to upstream 3fe81c8!")

        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        run_cmd([
            "cmake", "-S", str(TELA_DIR / "native"), "-B", str(BUILD_DIR), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DCMAKE_CXX_COMPILER=g++-13",
            "-DCMAKE_CUDA_HOST_COMPILER=g++-13",
            "-DTELA_TESTS=OFF",
            "-DTELA_ROOFLINE_BENCH=OFF",
        ])
        t0 = time.time()
        run_cmd(["cmake", "--build", str(BUILD_DIR), "--parallel", "--target", "tela-cli", "p2p-bench"])
        stamp_file.write_text(build_id)
        log(f"[BUILD] SM75 build complete in {time.time() - t0:.1f}s")
    else:
        log(f"[BUILD] Reusing cached SM75 binaries for patch {patch_sha[:12]}")

    assert TELA_BIN.is_file() and P2P_BENCH_BIN.is_file() and TOKENIZER_DIR.is_dir()
    return patch_sha


def ensure_models() -> tuple[str, str]:
    try:
        import hf_transfer  # noqa: F401
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    except ImportError:
        os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    from huggingface_hub import hf_hub_download, list_repo_files

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        (MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)

    files = [
        ("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors"),
        ("sfumato-ai/MiniMax-H3-INT4", "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors"),
    ]
    for repo, fn in files:
        t0 = time.time()
        dl = Path(hf_hub_download(repo_id=repo, filename=fn, local_dir=str(MODELS_DIR)))
        log(f"[MODEL] {fn} ready ({time.time() - t0:.1f}s)")
        # Offload ~17 GiB text encoder to /kaggle/working/_te_tmp so /tmp keeps ample headroom for .telafold.
        if fn.startswith("text_encoders/") and not dl.is_symlink() and dl.exists():
            sz = dl.stat().st_size
            TE_OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)
            free_b = shutil.disk_usage(TE_OFFLOAD_DIR).free
            if free_b > sz + (1 << 30):
                dst = TE_OFFLOAD_DIR / dl.name
                shutil.move(str(dl), str(dst))
                os.symlink(dst, dl)
                log(f"[DISK ] Offloaded {dl.name} ({sz / (1024**3):.2f} GiB) -> {dst}")

    repo_files = sorted(list_repo_files("Comfy-Org/MiniMax-H3"))
    lora_files = [f for f in repo_files if "lora" in f.lower() and f.endswith(".safetensors")]
    target_name = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    candidates = [f for f in lora_files if Path(f).name == target_name]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one {target_name}, found {candidates}")
    dl_path = Path(hf_hub_download("Comfy-Org/MiniMax-H3", candidates[0], local_dir=str(MODELS_DIR)))
    dst_lora = MODELS_DIR / "loras" / dl_path.name
    if dst_lora.exists() and dst_lora.resolve() != dl_path.resolve():
        raise RuntimeError(f"Conflicting LoRA file at {dst_lora}")
    if dl_path.resolve() != dst_lora.resolve() and not dst_lora.exists():
        os.symlink(dl_path, dst_lora)
    log(f"[LORA ] {dl_path.name} ({dst_lora.stat().st_size / (1024**3):.2f} GiB)")
    log_disk_headroom("models_ready")
    return "minimax_h3_ref2va_pruned_int8_convrot.safetensors", dl_path.name


def start_serve(
    port: int,
    parallel_mode: str,
    ckpt: str,
    lora_name: str,
    vae_parallel: str,
    log_path: Path,
) -> tuple[subprocess.Popen, object, float]:
    spill_dir = CACHE_DIR / "spill"
    work_dir = WORK / f"serve_work_{log_path.stem}"
    FOLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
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
    env["TELA_FOLD_CACHE_DIR"] = str(FOLD_CACHE_DIR)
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
    while time.time() - t0 < 900.0:
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(
                f"tela serve exited early rc={proc.returncode}:\n{log_path.read_text(errors='replace')[-2500:]}"
            )
        try:
            st, body = http_req(port, "GET", "/health", timeout=3.0)
            if st == 200:
                info = json.loads(body.decode("utf-8"))
                if info.get("ready"):
                    actual = tuple(info.get(k) for k in ("tp_world", "tp_dev0", "tp_dev1", "tp_mode"))
                    if actual != (2, 0, 1, "host_exchange"):
                        raise AssertionError(f"Unexpected topology/transport: {actual}")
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
    # Exact H3 frame counts: 17 frames per 5 latent tokens + 5 boundary frames (for pad=0)
    cases = [
        ("t12_39f_672p", (1, 24, 12, 42, 74), 39, 1),
        ("t14_47f_672p_pad3", (1, 24, 14, 42, 74), 47, 1),
        ("t17_56f_672p_odd", (1, 24, 17, 42, 74), 56, 1),
        ("t22_73f_672p_x3", (1, 24, 22, 42, 74), 73, 3),
        ("t27_90f_672p_odd", (1, 24, 27, 42, 74), 90, 1),
    ]
    latents = {n: torch.randn(sh, generator=g, dtype=torch.float32) * 0.5 for n, sh, _, _ in cases}

    out: dict = {"parked": {}, "resident_73f": {}, "vae_logs": {}}
    saved_ref: dict[str, dict[str, str]] = {}

    for mode_label, env_val in (("1gpu", "0"), ("2gpu", "1")):
        port = free_port()
        log_path = LOGS / f"stage1_{mode_label}.log"
        proc, lf, ready_s = start_serve(port, "tp2", ckpt, lora_name, env_val, log_path)
        try:
            log(f"[stage1:{mode_label}] ready in {ready_s:.2f}s")
            # 1a. Resident DiT 73f decode check (measures real ensure_vram + 2gpu parallel while TP2 DiT is resident)
            req73 = st_save_bytes({"latent": latents["t22_73f_672p_x3"]}, metadata={"return_dtype": "u8"})
            t0 = time.time()
            st, body = http_req(port, "POST", "/v1/h3/vae_decode", body=req73, content_type="application/octet-stream")
            assert st == 200, f"resident decode HTTP {st}: {body[:300]!r}"
            res_wall = time.time() - t0
            res_meta = parse_st_meta(body)
            res_u8 = st_load_bytes(body)["frames"]
            assert tuple(res_u8.shape) == (73, 672, 1184, 3), f"Unexpected shape {res_u8.shape}"
            out["resident_73f"][mode_label] = {
                "wall_s": round(res_wall, 3),
                "server_ms": checked_ms(res_meta, mode_label),
                "parallel": res_meta["parallel"],
                "sha256": hashlib.sha256(res_u8.numpy().tobytes()).hexdigest(),
            }
            log(
                f"[stage1:{mode_label}] DiT-resident 73f U8: server={res_meta['elapsed_ms']}ms "
                f"wall={res_wall:.2f}s par={res_meta['parallel']}"
            )

            # 1b. Parked DiT (POST /free -> full VRAM on both T4s)
            st_f, _ = http_req(port, "POST", "/free", body=b"")
            assert st_f == 200
            out["parked"][mode_label] = {}
            for name, shape, exp_f, reps in cases:
                lat = latents[name]
                u8_ms_list = []
                last_u8 = None
                last_meta: dict = {}
                repeat_sha = None
                for _ in range(reps):
                    req = st_save_bytes({"latent": lat}, metadata={"return_dtype": "u8"})
                    st, body = http_req(
                        port, "POST", "/v1/h3/vae_decode", body=req, content_type="application/octet-stream"
                    )
                    assert st == 200, f"{name} u8 HTTP {st}: {body[:300]!r}"
                    last_meta = parse_st_meta(body)
                    u8_ms_list.append(checked_ms(last_meta, mode_label))
                    last_u8 = st_load_bytes(body)["frames"]
                    if last_u8.dtype != torch.uint8:
                        raise RuntimeError(f"{name}: expected uint8, got {last_u8.dtype}")
                    current_sha = hashlib.sha256(last_u8.numpy().tobytes()).hexdigest()
                    if repeat_sha is not None and current_sha != repeat_sha:
                        raise RuntimeError(f"{name}: U8 output changed across repetitions")
                    repeat_sha = current_sha
                    assert tuple(last_u8.shape) == (exp_f, shape[3] * 16, shape[4] * 16, 3)

                req_f = st_save_bytes({"latent": lat}, metadata={"return_dtype": "f32"})
                st, body_f = http_req(
                    port, "POST", "/v1/h3/vae_decode", body=req_f, content_type="application/octet-stream"
                )
                assert st == 200
                f32_meta = parse_st_meta(body_f)
                f32_t = st_load_bytes(body_f)["frames"]
                if f32_t.dtype != torch.float32:
                    raise RuntimeError(f"{name}: expected float32, got {f32_t.dtype}")
                assert tuple(f32_t.shape) == (exp_f, shape[3] * 16, shape[4] * 16, 3)

                u8_sha = hashlib.sha256(last_u8.numpy().tobytes()).hexdigest()
                f32_sha = hashlib.sha256(f32_t.numpy().tobytes()).hexdigest()
                if mode_label == "1gpu":
                    saved_ref[name] = {"u8_sha": u8_sha, "f32_sha": f32_sha}
                else:
                    assert u8_sha == saved_ref[name]["u8_sha"], f"U8 PARITY MISMATCH on {name}"
                    assert f32_sha == saved_ref[name]["f32_sha"], f"F32 PARITY MISMATCH on {name}"

                out["parked"][mode_label][name] = {
                    "frames": exp_f,
                    "u8_ms_all": u8_ms_list,
                    "u8_ms_med": round(statistics.median(u8_ms_list), 2),
                    "f32_ms": checked_ms(f32_meta, mode_label),
                    "parallel": last_meta["parallel"],
                    "u8_sha256": u8_sha,
                    "f32_sha256": f32_sha,
                }
                log(
                    f"  [parked:{mode_label}] {name:18s}: f={exp_f} u8_med={statistics.median(u8_ms_list):.1f}ms "
                    f"f32={f32_meta['elapsed_ms']}ms par={last_meta['parallel']}"
                )
        finally:
            stop_serve(proc, lf)
        out["vae_logs"][mode_label] = parse_last_vae_log(log_path)

    assert out["resident_73f"]["1gpu"]["sha256"] == out["resident_73f"]["2gpu"]["sha256"], "DiT-resident 73f SHA mismatch!"
    log_disk_headroom("after_stage1")
    return out


def stage2_e2e_benchmark(ckpt: str, lora_name: str, stage1: dict) -> list[dict]:
    log("=== STAGE 2: End-to-End 8-step 73f 1184x672 audio=generate A/B ===")
    rows = []
    mp4_shas: dict[str, dict[str, str]] = {}
    for pmode in ("tp2", "sp2"):
        if pmode == "sp2":
            # Keep /tmp comfortably below Kaggle's 57.6 GiB cap by evicting TP2 .telafold before building SP2 .telafold.
            purge_fold_cache_blobs()
        mp4_shas[pmode] = {}
        for vlabel, vval in (("vae_1gpu", "0"), ("vae_2gpu", "1")):
            port = free_port()
            log_path = LOGS / f"stage2_{pmode}_{vlabel}.log"
            proc, lf, ready_s = start_serve(port, pmode, ckpt, lora_name, vval, log_path)
            try:
                for run_idx in range(2):  # r0 warmup (populates prompt cache on first call), r1 warm measured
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
                    offset = log_path.stat().st_size
                    if out_mp4.exists():
                        raise RuntimeError(f"Output already exists: {out_mp4}. Use a fresh run directory.")
                    t0 = time.time()
                    st, body = http_req(port, "POST", "/render", body=payload, content_type="application/json")
                    wall_s = time.time() - t0
                    assert st == 200, f"POST /render failed HTTP {st}: {body[:512]!r}"
                    rr = json.loads(body.decode("utf-8"))
                    current_log = check_request_log(log_path, offset, "2gpu" if vval == "1" else "1gpu")
                    if run_idx == 1 and not rr.get("cache_hit"):
                        raise RuntimeError(f"Warm render did not hit prompt cache: {rr}")
                    if any(not (0 < float(rr.get(k, 0)) < math.inf) for k in ("dit_ms", "decode_ms")):
                        raise RuntimeError(f"Invalid timings: {rr}")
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
                        "vae_log": current_log.replace("|", " / "),
                        "prompt_cache_hit": bool(rr.get("cache_hit")),
                    })
                    log(
                        f"  [{pmode}/{vlabel}/r{run_idx}] wall={wall_s:.2f}s dit={rr.get('dit_ms', 0)/1000:.2f}s "
                        f"decode={rr.get('decode_ms', 0)/1000:.2f}s sha={sha[:16]}"
                    )
            finally:
                stop_serve(proc, lf)
            JSON_PATH.write_text(json.dumps({"stage1_api": stage1, "stage2_e2e": rows, "complete": False}, indent=2), encoding="utf-8")

        # Compare r1 (warm prompt_cache=hit on both servers; r0 of the very first server is cold prompt_cache=miss)
        assert mp4_shas[pmode]["vae_1gpu_r1"] == mp4_shas[pmode]["vae_2gpu_r1"], (
            f"{pmode} warm MP4 r1 SHA mismatch: {mp4_shas[pmode]['vae_1gpu_r1']} vs {mp4_shas[pmode]['vae_2gpu_r1']}"
        )
        log(f"[PARITY PASS] {pmode} 1-GPU vs 2-GPU VAE warm MP4 SHA-256 IDENTICAL ({mp4_shas[pmode]['vae_2gpu_r1']})")
    return rows


def main() -> None:
    if not __debug__:
        raise RuntimeError("Assertions required. Run Python without -O.")
    try:
        prepare_repo_and_build()
        log("=== STAGE 0: CUDA Self-Tests on Physical SM75 T4 ===")
        for flag in ("--test-fold-fp32", "--test-sp2-comm", "--test-int8-swiglu-branch"):
            run_cmd([str(P2P_BENCH_BIN), flag])

        ckpt, lora_name = ensure_models()
        s1 = stage1_api_benchmark(ckpt, lora_name)
        JSON_PATH.write_text(json.dumps({"stage1_api": s1, "complete": False}, indent=2), encoding="utf-8")
        s2 = stage2_e2e_benchmark(ckpt, lora_name, s1)

        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(s2[0].keys()))
            w.writeheader()
            w.writerows(s2)

        report = {"complete": True, "stage1_api": s1, "stage2_e2e": s2}
        JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

        lines = ["# M2.8 Physical 2x T4 Video VAE Parallel Decode Results", ""]
        lines.append("## Stage 1: `/v1/h3/vae_decode` (1-GPU vs 2-GPU, Parked DiT)")
        lines.append("| Case | Frames | 1-GPU U8 (ms) | 2-GPU U8 (ms) | Speedup | Parity (U8 & F32) |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for name, d0 in s1["parked"]["1gpu"].items():
            m0 = d0["u8_ms_med"]
            m1 = s1["parked"]["2gpu"][name]["u8_ms_med"]
            lines.append(f"| `{name}` | {d0['frames']} | {m0:.1f} | {m1:.1f} | {m0/m1:.2f}x | bit-exact |")
        lines.append("")
        r0 = s1["resident_73f"]["1gpu"]["server_ms"]
        r1 = s1["resident_73f"]["2gpu"]["server_ms"]
        lines.append(
            f"- DiT-resident 73f 672p U8: 1-GPU `{r0:.1f} ms` vs 2-GPU `{r1:.1f} ms` (**{r0/r1:.2f}x**, bit-exact)"
        )
        lines.append("")
        lines.append("## Stage 2: End-to-End 8-step 73f 1184x672 `audio=generate`")
        lines.append("| Mode | VAE | Run | Ready (s) | Wall (s) | DiT (s) | Decode (s) | SHA-256 | `[tela:vae]` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---|")
        for r in s2:
            lines.append(
                f"| {r['parallel_mode']} | {r['vae_mode']} | {r['run_idx']} | {r['ready_s']:.2f} | "
                f"{r['wall_s']:.2f} | {r['dit_ms']/1000:.2f} | {r['decode_ms']/1000:.2f} | "
                f"`{r['sha256'][:12]}` | `{r['vae_log']}` |"
            )
        SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log(f"ALL M2.8 PHYSICAL 2x T4 BENCHMARKS PASSED! Summary -> {SUMMARY_MD}")
    finally:
        cleanup_te_offload()


if __name__ == "__main__":
    main()
