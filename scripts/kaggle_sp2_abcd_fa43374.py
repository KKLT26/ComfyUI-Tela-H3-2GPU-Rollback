import array
import csv
import hashlib
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

EXPECTED_COMMIT = "fa43374c38095d770a1b5455ce9480679ff7329a"
EXPECTED_PATCH_SHA256 = "3e89809aa03644f88d7eff21258eee84e074c562fc5d3ba179bca8faac8307d1"
UPSTREAM_COMMIT = "3fe81c8"

WORK = Path("/kaggle/working/sp2_abcd_fa43374")
LOGS = WORK / "logs"
OUT_MP4_DIR = WORK / "mp4"
CSV_PATH = WORK / "sp2_t4_abcd_results.csv"
SUMMARY_MD = WORK / "sp2_t4_abcd_summary.md"
MODELS_DIR = Path("/tmp/tela_models")
CACHE_DIR = Path("/tmp/tela_cache")
TELA_DIR = Path("/tmp/tela")
RELEASE_DIR = Path("/tmp/tela_release")
BUILD_DIR = TELA_DIR / "build_sm75"
TELA_BIN = BUILD_DIR / "tela"
BENCH_BIN = BUILD_DIR / "p2p-bench"

PROMPT = (
    "A cinematic medium tracking shot of a silver robot walking down a rain-slicked "
    "neon Tokyo alley at night, warm reflections on wet asphalt, gentle rain ambience."
)

WORK.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
OUT_MP4_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
    (MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)


def run_sh(cmd, cwd=None, env=None, check=True, stream_print=False):
    if stream_print:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        lines = []
        assert p.stdout is not None
        for line in p.stdout:
            lines.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        p.wait()
        out = "".join(lines)
        if check and p.returncode != 0:
            raise RuntimeError(f"Command failed (rc={p.returncode}): {cmd}")
        return p.returncode, out
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and p.returncode != 0:
        print(p.stdout[-3000:], flush=True)
        raise RuntimeError(f"Command failed (rc={p.returncode}): {cmd}")
    return p.returncode, p.stdout


class GpuTelemetrySampler:
    def __init__(self, interval_s=5.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.samples = {0: [], 1: []}

    def _loop(self):
        q5 = "index,power.draw,clocks.current.graphics,temperature.gpu,clocks_event_reasons.active"
        q4 = "index,power.draw,clocks.current.graphics,temperature.gpu"
        q = q5
        while not self._stop.is_set():
            try:
                p = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=4,
                )
                if p.returncode != 0 and q == q5:
                    q = q4
                    p = subprocess.run(
                        ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=4,
                    )
                if p.returncode == 0:
                    for line in p.stdout.strip().splitlines():
                        parts = [x.strip() for x in line.split(",")]
                        if len(parts) >= 4:
                            idx = int(parts[0])
                            if idx in self.samples:
                                pw = float(parts[1]) if parts[1] not in ("N/A", "[N/A]", "") else 0.0
                                clk = float(parts[2]) if parts[2] not in ("N/A", "[N/A]", "") else 0.0
                                tmp = float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else 0.0
                                rsn = parts[4] if len(parts) > 4 else ""
                                self.samples[idx].append((pw, clk, tmp, rsn))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop_summary(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        res = {}
        for idx in (0, 1):
            arr = self.samples[idx]
            if arr:
                res[idx] = {
                    "pwr_med": statistics.median([x[0] for x in arr]),
                    "clk_med": statistics.median([x[1] for x in arr]),
                    "tmp_max": max([x[2] for x in arr]),
                    "reasons": sorted(set(x[3] for x in arr if x[3])),
                }
            else:
                res[idx] = {"pwr_med": 0.0, "clk_med": 0.0, "tmp_max": 0.0, "reasons": []}
        return res


def stage0_build():
    print("================ STAGE 0: GPU TOPOLOGY & SM75 BUILD ================", flush=True)
    run_sh(["nvidia-smi", "-L"], stream_print=True)
    run_sh(["nvidia-smi", "topo", "-m"], stream_print=True)

    # Fetch release repo pinned to EXPECTED_COMMIT
    if not (RELEASE_DIR / ".git").exists():
        run_sh(["git", "clone", "--branch", "feat/v0.5.0-sp2", "https://github.com/KKLT26/ComfyUI-Tela-H3-2GPU-Rollback.git", str(RELEASE_DIR)])
    else:
        run_sh(["git", "-C", str(RELEASE_DIR), "fetch", "origin", "feat/v0.5.0-sp2"])
    run_sh(["git", "-C", str(RELEASE_DIR), "checkout", "--force", EXPECTED_COMMIT])
    _, head_sha = run_sh(["git", "-C", str(RELEASE_DIR), "rev-parse", "HEAD"])
    assert head_sha.strip() == EXPECTED_COMMIT, f"Commit mismatch: {head_sha}"

    patch_path = RELEASE_DIR / "tela-patch" / "tela_2gpu_tp_eval.patch"
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    print(f"[PATCH] commit={EXPECTED_COMMIT[:7]} sha256={patch_sha}", flush=True)
    assert patch_sha == EXPECTED_PATCH_SHA256, f"Patch SHA mismatch: {patch_sha} != {EXPECTED_PATCH_SHA256}"

    # Rebuild if binary missing or stamp differs
    stamp_file = BUILD_DIR / ".sp2_commit_stamp"
    if not (TELA_BIN.exists() and BENCH_BIN.exists() and stamp_file.exists() and stamp_file.read_text().strip() == EXPECTED_COMMIT):
        # Ensure Ubuntu 22.04 Kaggle has g++-13 (for C++20 <format>), ninja-build, ffmpeg, cmake>=3.28, huggingface_hub
        deps_sh = (
            "set -euo pipefail; "
            "apt-get update -qq; "
            "apt-get install -y -qq software-properties-common ninja-build ffmpeg > /dev/null; "
            "if ! command -v g++-13 > /dev/null 2>&1; then "
            "  add-apt-repository -y ppa:ubuntu-toolchain-r/test > /dev/null 2>&1; "
            "  apt-get update -qq; "
            "  apt-get install -y -qq g++-13 > /dev/null; "
            "fi; "
            "pip install -q 'cmake>=3.28' 'huggingface_hub[hf_transfer]'"
        )
        print("[DEPS] Ensuring g++-13, cmake>=3.28, ninja, ffmpeg, huggingface_hub...", flush=True)
        run_sh(["bash", "-lc", deps_sh])

        if not (TELA_DIR / ".git").exists():
            run_sh(["git", "clone", "https://github.com/sfumato-ai/tela.git", str(TELA_DIR)])
        run_sh(["git", "-C", str(TELA_DIR), "reset", "--hard", UPSTREAM_COMMIT])
        run_sh(["git", "-C", str(TELA_DIR), "clean", "-fd", "-e", "build_sm75"])
        run_sh(["git", "-C", str(TELA_DIR), "apply", str(patch_path)])
        print("[PATCH] Applied cleanly to upstream 3fe81c8!", flush=True)

        cmake_cmd = [
            "cmake", "-S", str(TELA_DIR / "native"), "-B", str(BUILD_DIR), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DCMAKE_CXX_COMPILER=g++-13",
            "-DCMAKE_CUDA_HOST_COMPILER=g++-13",
            "-DTELA_TESTS=OFF",
            "-DTELA_ROOFLINE_BENCH=OFF",
        ]
        t0 = time.time()
        run_sh(cmake_cmd)
        run_sh(["cmake", "--build", str(BUILD_DIR), "--parallel", "--target", "tela-cli", "p2p-bench"])
        stamp_file.write_text(EXPECTED_COMMIT)
        print(f"[BUILD] SM75 build complete in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"[BUILD] Reusing cached SM75 binaries for {EXPECTED_COMMIT[:7]}", flush=True)


def stage1_p2p_bench():
    print("\n================ STAGE 1: PHYSICAL 2x T4 p2p-bench ================", flush=True)
    for label, args in [
        ("sp2_comm_host_exchange", ["--test-sp2-comm", "--devices", "0,1", "--transport", "host_exchange", "--rows", "20000", "--cols", "5376", "--chunk-mb", "16", "--iters", "15"]),
        ("sp2_comm_p2p", ["--test-sp2-comm", "--devices", "0,1", "--transport", "p2p", "--rows", "20000", "--cols", "5376", "--chunk-mb", "16", "--iters", "15"]),
        ("diag", ["--diag", "--markdown", "--iters", "10"]),
    ]:
        print(f"\n--- p2p-bench ({label}) ---", flush=True)
        _, out = run_sh([str(BENCH_BIN), *args], stream_print=True)
        (LOGS / f"bench_{label}.log").write_text(out, encoding="utf-8")


def stage2_models():
    print("\n================ STAGE 2: MODELS & TURBO LORA ================", flush=True)
    try:
        import hf_transfer  # noqa: F401
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    except ImportError:
        os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    from huggingface_hub import hf_hub_download, list_repo_files

    files = [
        ("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors"),
        ("sfumato-ai/MiniMax-H3-INT4", "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors"),
    ]
    for repo, fn in files:
        t0 = time.time()
        hf_hub_download(repo_id=repo, filename=fn, local_dir=str(MODELS_DIR))
        print(f"[MODEL] {fn} ready ({time.time() - t0:.1f}s)", flush=True)

    repo_files = sorted(list_repo_files("Comfy-Org/MiniMax-H3"))
    lora_files = [f for f in repo_files if "lora" in f.lower() and f.endswith(".safetensors")]
    lora_rel = (
        next((f for f in lora_files if "fl2v" in f.lower() and "8step" in f.lower()), None)
        or next((f for f in lora_files if "ref2v" in f.lower() and "8step" in f.lower()), None)
        or next((f for f in lora_files if "8step" in f.lower()), None)
        or lora_files[0]
    )
    dl_path = Path(hf_hub_download("Comfy-Org/MiniMax-H3", lora_rel, local_dir=str(MODELS_DIR)))
    dst_lora = MODELS_DIR / "loras" / dl_path.name
    if dl_path.resolve() != dst_lora.resolve() and not dst_lora.exists():
        os.symlink(dl_path, dst_lora)
    print(f"[LORA] {dl_path.name} ({dst_lora.stat().st_size / (1024**3):.2f} GiB)", flush=True)
    return dl_path.name


def parse_metrics(out: str, wall_s: float):
    def m1(pat, default=""):
        m = re.search(pat, out)
        return m.group(1) if m else default

    m_perf = re.search(
        r"\[tela:perf\].*?streamed_blocks=(\d+/\d+).*?(?:load=([\d.]+)s.*?)?enc=([\d.]+)s.*?dit=([\d.]+)s.*?vae=([\d.]+)s.*?total=([\d.]+)s.*?peak_vram=([\d.]+)GiB",
        out,
    )
    m_load = re.search(r"\[tela:(?:tp|sp)\] loaded .*?rank0_mib=([\d.]+)\(br=([\d.]+),(\d+/\d+)\) rank1_mib=([\d.]+)\(br=([\d.]+),(\d+/\d+)\)", out)
    m_sum = re.search(r"\[tela:(tp|sp)\] world=2 mode=(\S+).*?dit_ms=([\d.]+) compute_ms=([\d.]+) (?:exposed_)?comm_ms=([\d.]+) \(([\d.]+)%\).*?rb=(\S+) rank0_mib=([\d.]+)\(br=([\d.]+)\) rank1_mib=([\d.]+)\(br=([\d.]+)\)", out)
    coord_lines = [l.strip() for l in out.splitlines() if "reblock_cache coord=" in l]
    rb_dis_lines = [l.strip() for l in out.splitlines() if "reblock_cache rank=" in l]
    ag_ms = m1(r"ag_ms=([\d.]+)", "0")
    a2a_ms = m1(r"a2a_ms=([\d.]+)", "0")
    bcast_ms = m1(r"bcast_ms=([\d.]+)", "0")
    bw = m1(r"bidir_bw=([\d.]+GB/s per_gpu_bw=[\d.]+GB/s)", m1(r"eff(?:_exposed)?_bw=([\d.]+GB/s)", "N/A"))
    dit_streams = re.findall(r"dit_stream resident=(\d+/\d+) streamed=(\d+) ring=(\S+)", out)
    dit_ms_val = float(m_sum.group(3)) if m_sum else 0.0
    perf_dit_val = float(m_perf.group(4)) if m_perf else (dit_ms_val / 1000.0)

    return {
        "wall_s": round(wall_s, 2),
        "dit_ms": dit_ms_val,
        "dit_s": perf_dit_val,
        "vae_s": float(m_perf.group(5)) if m_perf else 0.0,
        "total_s": float(m_perf.group(6)) if m_perf else 0.0,
        "load_s": float(m_perf.group(2)) if (m_perf and m_perf.group(2)) else 0.0,
        "enc_s": float(m_perf.group(3)) if m_perf else 0.0,
        "peak_vram_gib": float(m_perf.group(7)) if m_perf else 0.0,
        "streamed_blocks": m_perf.group(1) if m_perf else "?",
        "res_r0": dit_streams[0][0] if len(dit_streams) >= 1 else (m_load.group(3) if m_load else "?"),
        "res_r1": dit_streams[1][0] if len(dit_streams) >= 2 else (m_load.group(6) if m_load else "?"),
        "comm_ms": float(m_sum.group(5)) if m_sum else 0.0,
        "comm_pct": float(m_sum.group(6)) if m_sum else 0.0,
        "ag_ms": float(ag_ms),
        "a2a_ms": float(a2a_ms),
        "bcast_ms": float(bcast_ms),
        "bw": bw,
        "rb": m_sum.group(7) if m_sum else "?",
        "rank0_mib": f"{m_sum.group(8)}(br={m_sum.group(9)})" if m_sum else "?",
        "rank1_mib": f"{m_sum.group(10)}(br={m_sum.group(11)})" if m_sum else "?",
        "coord": "; ".join(coord_lines) if coord_lines else "none",
        "rb_notes": "; ".join(rb_dis_lines),
    }


def run_one(run_id: str, group: str, mode: str, reblock_reuse: str, lora_name: str, steps: int = 8, profile: bool = False):
    out_mp4 = OUT_MP4_DIR / f"{run_id}.mp4"
    cmd = [
        str(TELA_BIN), "render",
        "--models", str(MODELS_DIR),
        "--checkpoint", "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "--text-encoder", "qwen3vl_32b_minimax_h3_int4.safetensors",
        "--lora", f"{lora_name}:0.75:branch",
        "--quant", "dit=int8", "--quant", "text=auto", "--quant", "vae-video-dec=int8",
        "--spark", "on", "--sampler", "euler", "--steps", str(steps), "--cfg", "1.0",
        "--frames", "73", "--size", "1184x672", "--audio", "generate",
        "--qkv-chunk", "4096",
        "--preview", "off", "--offline", "--ram-budget", "24gb", "--seed", "42",
        "--tp-transport", "host_exchange", "--tp-chunk-mb", "16", "--tp-timing", "on",
        "--prompt", PROMPT,
        "-o", str(out_mp4),
    ]
    if mode == "tp2":
        cmd.extend(["--tp-devices", "0,1"])
    else:
        cmd.extend(["--sp-devices", "0,1"])
    if reblock_reuse == "off":
        cmd.extend(["--spark-reblock-reuse", "off"])

    env = {k: v for k, v in os.environ.items() if not k.startswith("TELA_")}
    env["TELA_MODELS"] = str(MODELS_DIR)
    env["TELA_CACHE"] = str(CACHE_DIR)
    env["TELA_OVERWRITE"] = "1"
    if profile:
        env["TELA_H3_PROFILE"] = "1"

    sampler = GpuTelemetrySampler(interval_s=5.0)
    sampler.start()
    t0 = time.time()
    rc, out = run_sh(cmd, env=env, check=False)
    wall_s = time.time() - t0
    gpu_t = sampler.stop_summary()

    (LOGS / f"{run_id}.log").write_text(out, encoding="utf-8")
    if rc != 0:
        print(f"[ERROR] {run_id} failed (rc={rc}):\n{out[-2000:]}", flush=True)
        raise RuntimeError(f"{run_id} failed rc={rc}")

    m = parse_metrics(out, wall_s)
    m["run_id"] = run_id
    m["group"] = group
    m["mode"] = mode
    m["reblock_req"] = reblock_reuse
    m["profile"] = int(profile)
    m["g0_pwr_w"] = round(gpu_t[0]["pwr_med"], 1)
    m["g1_pwr_w"] = round(gpu_t[1]["pwr_med"], 1)
    m["g0_clk_mhz"] = round(gpu_t[0]["clk_med"], 0)
    m["g1_clk_mhz"] = round(gpu_t[1]["clk_med"], 0)
    m["g0_tmp_c"] = round(gpu_t[0]["tmp_max"], 0)
    m["g1_tmp_c"] = round(gpu_t[1]["tmp_max"], 0)

    print(
        f"[RUN {run_id:12s}] grp={group} ({mode:3s},rb_req={reblock_reuse:3s},prof={int(profile)}) | "
        f"dit={m['dit_s']:6.2f}s total={m['total_s']:6.2f}s wall={m['wall_s']:6.2f}s | "
        f"comm={m['comm_ms']/1000:5.2f}s ({m['comm_pct']:4.1f}%) | "
        f"res=({m['res_r0']},{m['res_r1']}) peak={m['peak_vram_gib']:.2f}G | "
        f"rb={m['rb']} | P=({m['g0_pwr_w']}W,{m['g1_pwr_w']}W) clk=({m['g0_clk_mhz']:.0f},{m['g1_clk_mhz']:.0f})",
        flush=True,
    )
    if m["coord"] != "none":
        print(f"    coord: {m['coord']}", flush=True)
    return m, out_mp4, out


def compare_mp4(ref_mp4: Path, cand_mp4: Path, label: str):
    try:
        _, out = run_sh(["ffmpeg", "-hide_banner", "-i", str(ref_mp4), "-i", str(cand_mp4), "-lavfi", "psnr", "-f", "null", "-"])
        psnr_line = [l for l in out.splitlines() if "PSNR" in l][-1].strip()
        a1, a2 = WORK / "tmp_a1.f32", WORK / "tmp_a2.f32"
        run_sh(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(ref_mp4), "-vn", "-f", "f32le", str(a1)])
        run_sh(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(cand_mp4), "-vn", "-f", "f32le", str(a2)])
        b1, b2 = a1.read_bytes(), a2.read_bytes()
        x1, x2 = array.array("f"), array.array("f")
        x1.frombytes(b1); x2.frombytes(b2)
        max_abs = max((abs(u - v) for u, v in zip(x1, x2)), default=0.0)
        rmse = math.sqrt(sum((u - v) ** 2 for u, v in zip(x1, x2)) / len(x1)) if x1 else 0.0
        res = f"{label}: {psnr_line} | audio max_abs={max_abs:.6g} rmse={rmse:.6g} bit_exact={b1 == b2}"
    except Exception as e:
        res = f"{label}: parity check error ({e})"
    print(f"[PARITY] {res}", flush=True)
    return res


def main():
    t_all = time.time()
    stage0_build()
    stage1_p2p_bench()
    lora_name = stage2_models()

    print("\n================ STAGE 3: WARMUP (2-step prompt cache + OS page cache) ================", flush=True)
    run_one("warmup_tp2", "W", "tp2", "off", lora_name, steps=2, profile=False)

    groups = {
        "A": ("tp2", "off"),
        "B": ("sp2", "off"),
        "C": ("tp2", "def"),
        "D": ("sp2", "def"),
    }
    schedule = [
        (1, ["A", "B", "C", "D"]),
        (2, ["B", "A", "D", "C"]),
        (3, ["C", "D", "A", "B"]),
    ]

    fieldnames = [
        "run_id", "group", "mode", "reblock_req", "profile",
        "dit_ms", "dit_s", "total_s", "wall_s", "vae_s", "load_s", "enc_s",
        "comm_ms", "comm_pct", "ag_ms", "a2a_ms", "bcast_ms", "bw",
        "res_r0", "res_r1", "streamed_blocks", "peak_vram_gib",
        "rank0_mib", "rank1_mib", "rb", "coord",
        "g0_pwr_w", "g1_pwr_w", "g0_clk_mhz", "g1_clk_mhz", "g0_tmp_c", "g1_tmp_c",
    ]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore").writeheader()

    print("\n================ STAGE 4: 4-GROUP A/B/C/D (Profiler OFF, 3 Alternating Rounds) ================", flush=True)
    rows_by_group = {g: [] for g in groups}
    first_mp4 = {}
    for rnd, order in schedule:
        print(f"\n--- Round {rnd}/3: order={order} ---", flush=True)
        for g in order:
            mode, rb_req = groups[g]
            m, mp4, _ = run_one(f"r{rnd}_{g}_{mode}_{rb_req}", g, mode, rb_req, lora_name, steps=8, profile=False)
            rows_by_group[g].append(m)
            if g not in first_mp4:
                first_mp4[g] = mp4
            with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore").writerow(m)

    print("\n================ STAGE 5: AUDIO/VIDEO PARITY CHECKS ================", flush=True)
    parity_lines = [
        compare_mp4(first_mp4["A"], first_mp4["B"], "A(TP2_off)_vs_B(SP2_off)"),
        compare_mp4(first_mp4["C"], first_mp4["D"], "C(TP2_def)_vs_D(SP2_def)"),
        compare_mp4(first_mp4["A"], first_mp4["C"], "A(TP2_off)_vs_C(TP2_def)"),
        compare_mp4(first_mp4["B"], first_mp4["D"], "B(SP2_off)_vs_D(SP2_def)"),
    ]

    print("\n================ STAGE 6: PROFILER ON DIAGNOSTIC PASS (1 run each) ================", flush=True)
    prof_rows = {}
    for g in ("A", "B", "C", "D"):
        mode, rb_req = groups[g]
        m, _, raw_out = run_one(f"prof_{g}_{mode}_{rb_req}", g, mode, rb_req, lora_name, steps=8, profile=True)
        prof_rows[g] = (m, raw_out)
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore").writerow(m)

    # Print final summary table
    lines = [
        f"# Kaggle Physical 2x T4 TP2 vs SP2 (A/B/C/D) Results (`feat/v0.5.0-sp2 @ {EXPECTED_COMMIT[:7]}`)",
        "",
        "| Group | Mode | Reblock Req | DiT Med (s) | DiT Range (s) | Total Med (s) | Wall Med (s) | Comm Med (s / %) | Residency (R0, R1) | Actual `rb` |",
        "|---|---|---|---:|---|---:|---:|---|---|---|",
    ]
    meds = {}
    for g in ("A", "B", "C", "D"):
        arr = rows_by_group[g]
        dit_m = statistics.median([x["dit_s"] for x in arr])
        tot_m = statistics.median([x["total_s"] for x in arr])
        wal_m = statistics.median([x["wall_s"] for x in arr])
        com_m = statistics.median([x["comm_ms"] for x in arr]) / 1000.0
        pct_m = statistics.median([x["comm_pct"] for x in arr])
        meds[g] = (dit_m, tot_m, wal_m, com_m)
        dit_rng = f"{min(x['dit_s'] for x in arr):.2f}–{max(x['dit_s'] for x in arr):.2f}"
        mode, rb_req = groups[g]
        lines.append(
            f"| **{g}** | `{mode}` | `{rb_req}` | **{dit_m:.2f}** | {dit_rng} | {tot_m:.2f} | {wal_m:.2f} | "
            f"{com_m:.2f}s ({pct_m:.1f}%) | `{arr[0]['res_r0']}`, `{arr[0]['res_r1']}` | `{arr[0]['rb']}` |"
        )

    def pct_delta(num: float, den: float) -> str:
        return f"{((num - den) / den * 100):+.2f}%" if den > 0.0 else "N/A"

    lines.extend([
        "",
        f"- **B vs A (SP2 vs TP2, Reblock off)**: DiT `{pct_delta(meds['B'][0], meds['A'][0])}` ({meds['B'][0]:.2f}s vs {meds['A'][0]:.2f}s), Comm `{meds['B'][3]:.2f}s` vs `{meds['A'][3]:.2f}s`",
        f"- **D vs C (SP2 vs TP2, Reblock default)**: DiT `{pct_delta(meds['D'][0], meds['C'][0])}` ({meds['D'][0]:.2f}s vs {meds['C'][0]:.2f}s), Comm `{meds['D'][3]:.2f}s` vs `{meds['C'][3]:.2f}s`",
        f"- **C vs A (TP2 Reblock default vs off)**: DiT `{pct_delta(meds['C'][0], meds['A'][0])}`",
        f"- **D vs B (SP2 Reblock default vs off)**: DiT `{pct_delta(meds['D'][0], meds['B'][0])}`",
        "",
        "## Parity",
        *[f"- {p}" for p in parity_lines],
        "",
        f"Total wall time: {(time.time() - t_all) / 60:.1f} min",
    ])
    md_text = "\n".join(lines)
    SUMMARY_MD.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    print("\n================ ALL KAGGLE 2x T4 A/B/C/D BENCHMARKS COMPLETE! ================", flush=True)


if __name__ == "__main__":
    main()
