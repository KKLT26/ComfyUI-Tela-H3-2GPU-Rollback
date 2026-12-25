#!/usr/bin/env python3
"""
Kaggle Physical 2x T4 Persistent `tela serve` Benchmark:
  Group A: TP2 + Turbo 8-step LoRA (:branch, TELA_H3_INT8_FOLD_FP32=0)
  Group B: TP2 + Turbo 8-step LoRA (:fold,   TELA_H3_INT8_FOLD_FP32=1)
  Group C: SP2 + Turbo 8-step LoRA (:branch, TELA_H3_INT8_FOLD_FP32=0)
  Group D: SP2 + Turbo 8-step LoRA (:fold,   TELA_H3_INT8_FOLD_FP32=1)

Fixed controls:
  - Branch: feat/v0.5.0-fold-fp32 (unified tela_2gpu_tp_eval.patch verified by SHA-256)
  - Base checkpoint: minimax_h3_ref2va_pruned_int8_convrot.safetensors
  - Text encoder: qwen3vl_32b_minimax_h3_int4.safetensors
  - LoRA: minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors (0.75)
  - 1184x672, 73 frames, 8 steps, euler, cfg=1.0, audio=generate, qkv-chunk=4096
  - Spark ON, spark-reblock-reuse=off (fixed across all 4 groups to eliminate cache-degradation confounds)
  - Transport: host_exchange, chunk_mb=16, tp-timing=on, ram-budget=24gb, preload-codecs=off

Measurements per group (inside one persistent `tela serve` process):
  0. Stage 0 CUDA self-test: `p2p-bench --test-fold-fp32` on SM75 T4
  1. Startup to /readyz (`ready_s`), `/health` residency, `[lora_fold]` log assertion, and host RAM
  2. First full render (`first`, seed=42)
  3. 3x consecutive warm renders (`warm1` seed=42, `warm2` seed=43, `warm3` seed=44)
  4. POST /free + post-free recovery render (`after_free`, seed=42)
  5. Per-GPU peak VRAM, power, clock, temperature, throttle reasons via nvidia-smi
  6. Separate Profiler-ON diagnostic pass (`TELA_H3_PROFILE=1`) for Step 1 (Dense) & Step 3 (Spark) breakdown
  7. Multi-seed (42/43/44) Audio/Video parity (PSNR, Audio RMS/RMSE/corr/bit_exact) + 4x3 keyframe grids
"""

import array
import csv
import hashlib
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

RELEASE_BRANCH = os.environ.get("TELA_RELEASE_BRANCH", "feat/v0.5.0-fold-lifecycle")
RELEASE_REF = os.environ.get("TELA_RELEASE_REF", RELEASE_BRANCH)
EXPECTED_PATCH_SHA256 = "34fa9db44fabf32449c75f01672659f7f99d2677dd96e9f8280b93500a9a56e9"
UPSTREAM_COMMIT = "3fe81c8"

WORK = Path("/kaggle/working/fold_vs_branch_serve")
LOGS = WORK / "logs"
OUT_MP4_DIR = WORK / "mp4"
FRAMES_DIR = WORK / "frames"
CSV_PATH = WORK / "fold_vs_branch_serve_results.csv"
JSON_PATH = WORK / "fold_vs_branch_serve_results.json"
SUMMARY_MD = WORK / "fold_vs_branch_serve_summary.md"

MODELS_DIR = Path("/tmp/tela_models")
TE_OFFLOAD_DIR = Path("/kaggle/working/_te_tmp")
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


def cleanup_stale_spills():
    """Only sweep large spill shards in Tela's dedicated spill directory (never delete .telafold caches)."""
    removed = 0
    freed_mb = 0.0
    spill_dir = CACHE_DIR / "spill"
    if spill_dir.exists():
        for p in spill_dir.rglob("shard_*.spill"):
            try:
                if p.is_file():
                    sz = p.stat().st_size
                    if sz > 100 * 1024 * 1024:
                        p.unlink()
                        removed += 1
                        freed_mb += sz / (1024 * 1024)
            except OSError:
                pass
    if removed:
        print(f"[CACHE ] Swept {removed} stale spill file(s) ({freed_mb / 1024:.2f} GiB freed)", flush=True)


def ensure_dirs():
    for d in (WORK, LOGS, OUT_MP4_DIR, FRAMES_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        (MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)


def avail_ram_gib() -> float:
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        m = re.search(r"MemAvailable:\s+(\d+)\s+kB", meminfo)
        if m:
            return round(int(m.group(1)) / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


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


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(method: str, url: str, payload=None, timeout: float = 30.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body


def http_download(url: str, dst: Path, timeout: float = 120.0):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        dst.write_bytes(resp.read())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def query_gpu_mem_mib():
    """Return {0: used_mib, 1: used_mib} snapshot from nvidia-smi."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=4,
        )
        res = {}
        if p.returncode == 0:
            for line in p.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 2:
                    res[int(parts[0])] = float(parts[1])
        return res
    except Exception:
        return {}


class GpuTelemetrySampler:
    def __init__(self, interval_s: float = 2.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.samples = {0: [], 1: []}

    def _loop(self):
        q6 = "index,memory.used,power.draw,clocks.current.graphics,temperature.gpu,clocks_event_reasons.active"
        q5 = "index,memory.used,power.draw,clocks.current.graphics,temperature.gpu"
        q = q6
        while not self._stop.is_set():
            try:
                p = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=4,
                )
                if p.returncode != 0 and q == q6:
                    q = q5
                    p = subprocess.run(
                        ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=4,
                    )
                if p.returncode == 0:
                    for line in p.stdout.strip().splitlines():
                        parts = [x.strip() for x in line.split(",")]
                        if len(parts) >= 5:
                            idx = int(parts[0])
                            if idx in self.samples:
                                def pf(s):
                                    return float(s) if s not in ("N/A", "[N/A]", "") else 0.0
                                mem = pf(parts[1])
                                pw = pf(parts[2])
                                clk = pf(parts[3])
                                tmp = pf(parts[4])
                                rsn = parts[5] if len(parts) > 5 else ""
                                self.samples[idx].append((mem, pw, clk, tmp, rsn))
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
                    "mem_max_mib": round(max(x[0] for x in arr), 1),
                    "pwr_med_w": round(statistics.median(x[1] for x in arr), 1),
                    "clk_med_mhz": round(statistics.median(x[2] for x in arr), 0),
                    "tmp_max_c": round(max(x[3] for x in arr), 0),
                    "reasons": sorted(set(x[4] for x in arr if x[4])),
                }
            else:
                res[idx] = {"mem_max_mib": 0.0, "pwr_med_w": 0.0, "clk_med_mhz": 0.0, "tmp_max_c": 0.0, "reasons": []}
        return res


class LogBuffer:
    def __init__(self, proc: subprocess.Popen, log_file: Path):
        self.proc = proc
        self.log_file = log_file
        self.lines = []
        self.lock = threading.Lock()
        self._t = threading.Thread(target=self._reader, daemon=True)
        self._t.start()

    def _reader(self):
        assert self.proc.stdout is not None
        with open(self.log_file, "w", encoding="utf-8") as f:
            for line in self.proc.stdout:
                f.write(line)
                f.flush()
                with self.lock:
                    self.lines.append(line)

    def cursor(self) -> int:
        with self.lock:
            return len(self.lines)

    def since(self, cur: int) -> str:
        with self.lock:
            return "".join(self.lines[cur:])

    def join(self, timeout: float = 5.0):
        self._t.join(timeout=timeout)


def parse_segment_metrics(seg: str):
    def last1(pat, default=""):
        ms = re.findall(pat, seg)
        return ms[-1] if ms else default

    perf = {}
    for line in seg.splitlines():
        if "[tela:perf]" in line and "dit=" in line:
            perf = dict(re.findall(r"(\w+)=([^\s]+)", line))
    m_load = re.findall(
        r"\[tela:(?:tp|sp)\] loaded .*?rank0_mib=([\d.]+)\(br=([\d.]+),(\d+/\d+)\) rank1_mib=([\d.]+)\(br=([\d.]+),(\d+/\d+)\)",
        seg,
    )
    m_sum = re.findall(
        r"\[tela:(tp|sp)\] world=2 mode=(\S+).*?dit_ms=([\d.]+) compute_ms=([\d.]+) (?:exposed_)?comm_ms=([\d.]+) \(([\d.]+)%\).*?rb=(\S+) rank0_mib=([\d.]+)\(br=([\d.]+)\) rank1_mib=([\d.]+)\(br=([\d.]+)\)",
        seg,
    )
    m_dit_stream = re.findall(r"dit_stream resident=(\d+/\d+) streamed=(\d+) ring=(\S+)", seg)
    m_ready = re.findall(r"ready_s=([\d.]+)", seg)
    m_dual = re.findall(r"dual_swiglu=(\S+)", seg)
    m_fold = re.findall(r"^lora_fold\s+(.*)$", seg, re.MULTILINE)
    m_park = re.findall(r"^dit_park\s+(.*)$", seg, re.MULTILINE)
    m_timing = re.findall(r"^dit_load_timing\s+(.*)$", seg, re.MULTILINE)
    m_spill_added = [float(x) for x in re.findall(r"spill_added_mib=([\d.]+)", seg)]
    m_ag = last1(r"ag_ms=([\d.]+)", "0")
    m_a2a = last1(r"a2a_ms=([\d.]+)", "0")

    out = {
        "quant_norm": "",
        "swiglu_quant": "",
        "dual_swiglu": m_dual[-1] if m_dual else "",
        "lora_fold_logs": m_fold,
        "dit_park_logs": m_park,
        "dit_load_timing_logs": m_timing,
        "spill_added_mib_sum": round(sum(m_spill_added), 1),
        "has_host_reg_fallback": int("cudaHostRegister" in seg),
        "has_spill": int(any(x > 0.0 for x in m_spill_added) or ("spill_session" in seg.lower())),
        "streamed_blocks": "",
        "load_s": 0.0,
        "enc_s": 0.0,
        "dit_s": 0.0,
        "vae_s": 0.0,
        "total_s": 0.0,
        "peak_vram_gib": 0.0,
        "dit_ms": 0.0,
        "comm_ms": 0.0,
        "comm_pct": 0.0,
        "ag_ms": float(m_ag),
        "a2a_ms": float(m_a2a),
        "rb": "",
        "rank0_mib": "",
        "rank1_mib": "",
        "res_r0": "",
        "res_r1": "",
        "load_r0": "",
        "load_r1": "",
        "server_ready_s": float(m_ready[-1]) if m_ready else 0.0,
    }
    if perf:
        for key in ("quant_norm", "swiglu_quant", "streamed_blocks"):
            out[key] = perf.get(key, "")
        for key in ("load", "enc", "dit", "vae", "total"):
            if key in perf:
                out[key + "_s"] = float(perf[key].removesuffix("s"))
        if "peak_vram" in perf:
            out["peak_vram_gib"] = float(perf["peak_vram"].removesuffix("GiB"))
    if m_load:
        ld = m_load[-1]
        out["load_r0"] = f"{ld[0]}(br={ld[1]},{ld[2]})"
        out["load_r1"] = f"{ld[3]}(br={ld[4]},{ld[5]})"
        out["res_r0"] = ld[2]
        out["res_r1"] = ld[5]
    if m_dit_stream:
        tail = m_dit_stream[-2:] if len(m_dit_stream) >= 2 else m_dit_stream
        out["res_r0"] = tail[0][0]
        if len(tail) >= 2:
            out["res_r1"] = tail[1][0]
    if m_sum:
        sm = m_sum[-1]
        out.update({
            "dit_ms": float(sm[2]),
            "comm_ms": float(sm[4]),
            "comm_pct": float(sm[5]),
            "rb": sm[6],
            "rank0_mib": f"{sm[7]}(br={sm[8]})",
            "rank1_mib": f"{sm[9]}(br={sm[10]})",
        })
    return out


def parse_profiler_steps(raw_log: str):
    """Extract per-step profiler summary matching h3_profiler.cpp verbatim output."""
    steps = {}
    blocks = re.split(r"(?=Tela H3 Performance Report \[Step \d+/)", raw_log)
    for blk in blocks:
        m_hdr = re.search(r"Tela H3 Performance Report \[Step (\d+)/(\d+) \| rows=(\d+), heads=(\d+)\]", blk)
        if not m_hdr:
            continue
        step_idx = int(m_hdr.group(1))

        def grab(pat):
            m = re.search(pat, blk, re.MULTILINE)
            return float(m.group(1)) if m else 0.0

        def grab_str(pat):
            m = re.search(pat, blk, re.MULTILINE)
            return m.group(1).strip() if m else ""

        steps[step_idx] = {
            "rows": int(m_hdr.group(3)),
            "heads": int(m_hdr.group(4)),
            "attn_mode": grab_str(r"Backend / Attn\s*:\s*[^|]+\|\s*([^|]+)\|"),
            "step_wall_ms": grab(r"Step Wall / GPU\s*:\s*([\d.]+)\s*ms wall"),
            "gpu_stream_ms": grab(r"Step Wall / GPU\s*:\s*[\d.]+\s*ms wall \|\s*([\d.]+)\s*ms GPU stream"),
            "accounted_ms": grab(r"Accounted Ops\s*:\s*([\d.]+)\s*ms"),
            "weight_stream_ms": grab(r"Weight Stream\s*:\s*([\d.]+)\s*ms"),
            "comm_ms": grab(r"Communication\s*:\s*([\d.]+)\s*ms"),
            "unaccounted_ms": grab(r"Unaccounted Strm:\s*([\d.]+)\s*ms"),
            "qkv_ms": grab(r"^\s*QKV GEMM\s+([\d.]+)\b"),
            "out_proj_ms": grab(r"^\s*Out Projection\s+([\d.]+)\b"),
            "dense_attn_ms": grab(r"^\s*Dense Attention\s+([\d.]+)\b"),
            "spark_attn_ms": grab(r">>\s*Total Spark Attn \(sum\)\s+([\d.]+)\b"),
            "mlp_ms": grab(r">>\s*Total MLP \(sum\)\s+([\d.]+)\b"),
            "lora_ms": grab(r">>\s*Total LoRA \(sum\)\s+([\d.]+)\b"),
            "swiglu_fusion": grab_str(r"SwiGLU Fusion\s*:\s*(\S+)"),
            "quant_norm": grab_str(r"Quant Norm\s*:\s*(\S+)"),
            "swiglu_quant": grab_str(r"SwiGLU Quant\s*:\s*(\S+)"),
            "gpu0_compute_ms": grab(r"GPU 0 Compute\s*:\s*([\d.]+)\s*ms"),
            "gpu1_compute_ms": grab(r"GPU 1 Compute\s*:\s*([\d.]+)\s*ms"),
        }
    return steps


def validate_start(health, mode, apply, logs):
    expected = (True, mode, 2, "host_exchange", 0, 1)
    actual = tuple(health.get(k) for k in ("ready", "parallel_mode", "tp_world", "tp_mode", "tp_dev0", "tp_dev1"))
    if actual != expected:
        raise RuntimeError(f"Wrong topology: {actual}, expected {expected}")
    if apply == "fold":
        found_hit = [
            m.groups()
            for line in logs if "h3_int8_fp32=ON" in line
            for m in re.finditer(
                r"(\d+) INT8 block matrices cached_fp32=(\d+) cached_bf16_fallback=(\d+) "
                r"executed_fp32=(\d+) bf16_fallback=(\d+) cache=(hit)\b",
                line,
            )
        ]
        found_exec = [
            m.groups()
            for line in logs if "h3_int8_fp32=ON" in line
            for m in re.finditer(
                r"(\d+) INT8 block matrices executed_fp32=(\d+) bf16_fallback=(\d+) cache=(miss|off)\b",
                line,
            )
        ]
        if len(found_hit) + len(found_exec) != 1:
            raise RuntimeError(f"Expected exactly 1 structured FP32 lora_fold log line: {logs}")
        if found_hit:
            if found_hit[0][:5] != ("200", "200", "0", "0", "0"):
                raise RuntimeError(f"Unexpected FP32 Fold cache=hit counts: {found_hit[0]} | {logs}")
            return found_hit[0][5]
        if found_exec[0][:3] != ("200", "200", "0"):
            raise RuntimeError(f"Expected 200 FP32-folded matrices and zero BF16 fallback: {found_exec[0]} | {logs}")
        return found_exec[0][3]
    if apply == "branch" and any("h3_int8_fp32=ON" in line for line in logs):
        raise RuntimeError("Unexpected FP32 Fold in branch group")
    return None


def validate_render(pm, seg, mode, profile):
    # cache_hit is the input encoder cache, not proof of DiT execution.
    if not all(math.isfinite(pm[k]) and pm[k] > 0 for k in ("dit_s","vae_s","total_s","dit_ms","comm_ms")):
        raise RuntimeError(f"Incomplete timing data for {mode}. See raw server log: {pm}")
    expected = "[tela:" + mode[:2] + "] world=2 mode=host_exchange devs=0,1 "
    summaries = [s for s in seg.splitlines() if expected in s]
    if len(summaries) != 1 or " steps=8 " not in summaries[0] or not pm["rb"].startswith("off"):
        raise RuntimeError(f"Unexpected render configuration: {summaries}")
    if profile:
        reports = parse_profiler_steps(seg)
        if set(reports) != set(range(1,9)) or not all(r["step_wall_ms"] > 0 for r in reports.values()):
            raise RuntimeError(f"Missing profiler data: {sorted(reports)}")
        if re.search(r"(?:record_errors|overflows|dropped)=[1-9]", seg):
            raise RuntimeError("Profiler event failure")


def stage0_build():
    print("================ STAGE 0: GPU TOPOLOGY, SM75 BUILD & CUDA FOLD SELF-TEST ================", flush=True)
    run_sh(["nvidia-smi", "-L"], stream_print=True)
    run_sh(["nvidia-smi", "topo", "-m"], stream_print=True)

    if not (RELEASE_DIR / ".git").exists():
        run_sh([
            "git", "clone", "--branch", RELEASE_BRANCH,
            "https://github.com/KKLT26/ComfyUI-Tela-H3-2GPU-Rollback.git",
            str(RELEASE_DIR),
        ])
    else:
        run_sh(["git", "-C", str(RELEASE_DIR), "fetch", "origin", RELEASE_BRANCH])
    run_sh(["git", "-C", str(RELEASE_DIR), "checkout", "--force", f"origin/{RELEASE_REF}" if RELEASE_REF == RELEASE_BRANCH else RELEASE_REF])
    _, head_sha = run_sh(["git", "-C", str(RELEASE_DIR), "rev-parse", "HEAD"])
    head_sha = head_sha.strip()

    patch_path = RELEASE_DIR / "tela-patch" / "tela_2gpu_tp_eval.patch"
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    print(f"[PATCH] ref={RELEASE_REF} head={head_sha[:12]} sha256={patch_sha}", flush=True)
    if patch_sha != EXPECTED_PATCH_SHA256:
        raise RuntimeError(f"Unexpected patch: {patch_sha}")

    build_id = f"{UPSTREAM_COMMIT}:{patch_sha}"
    stamp_file = BUILD_DIR / ".fold_fp32_patch_stamp"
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
        stamp_file.write_text(build_id)
        print(f"[BUILD] SM75 build complete in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"[BUILD] Reusing cached SM75 binaries for patch {patch_sha[:12]}", flush=True)

    assert TOKENIZER_DIR.exists(), f"Missing tokenizer dir: {TOKENIZER_DIR}"
    print("[SELF-TEST] Running p2p-bench --test-fold-fp32 on physical T4...", flush=True)
    _, st_out = run_sh([str(P2P_BENCH_BIN), "--test-fold-fp32"], stream_print=True)
    (LOGS / "stage0_fold_fp32_selftest.log").write_text(st_out, encoding="utf-8")
    return head_sha, patch_sha


def stage1_models():
    print("\n================ STAGE 1: MODELS & TURBO LORA ================", flush=True)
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
        dl = Path(hf_hub_download(repo_id=repo, filename=fn, local_dir=str(MODELS_DIR)))
        print(f"[MODEL] {fn} ready ({time.time() - t0:.1f}s)", flush=True)
        # Keep ~17 GiB text encoder on the separate 20 GiB /kaggle/working mount so /tmp retains >33 GiB for /free spills.
        if fn.startswith("text_encoders/") and not dl.is_symlink() and dl.exists():
            sz = dl.stat().st_size
            TE_OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)
            free_b = shutil.disk_usage(TE_OFFLOAD_DIR).free
            if free_b > sz + (1 << 30):
                dst = TE_OFFLOAD_DIR / dl.name
                shutil.move(str(dl), str(dst))
                os.symlink(dst, dl)
                print(f"[DISK ] Offloaded {dl.name} ({sz / (1024**3):.2f} GiB) -> {dst} (freed /tmp headroom)", flush=True)

    repo_files = sorted(list_repo_files("Comfy-Org/MiniMax-H3"))
    lora_files = [f for f in repo_files if "lora" in f.lower() and f.endswith(".safetensors")]
    target_name = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    candidates = [f for f in lora_files if Path(f).name == target_name]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one {target_name}, found {candidates}")
    lora_rel = candidates[0]
    dl_path = Path(hf_hub_download("Comfy-Org/MiniMax-H3", lora_rel, local_dir=str(MODELS_DIR)))
    dst_lora = MODELS_DIR / "loras" / dl_path.name
    dst_lora.parent.mkdir(exist_ok=True, parents=True)
    if dst_lora.exists() and dst_lora.resolve() != dl_path.resolve():
        raise RuntimeError(f"Conflicting LoRA file at {dst_lora}")
    if dl_path.resolve() != dst_lora.resolve() and not dst_lora.exists():
        os.symlink(dl_path, dst_lora)
    print(f"[LORA] {dl_path.name} ({dst_lora.stat().st_size / (1024**3):.2f} GiB)", flush=True)
    return dl_path.name


def stage2_warmup(lora_name: str):
    print("\n================ STAGE 2: WARMUP (2-step prompt cache + OS page cache) ================", flush=True)
    out_mp4 = WORK / "warmup_2step.mp4"
    cmd = [
        str(TELA_BIN), "render",
        "--models", str(MODELS_DIR),
        "--tokenizer", str(TOKENIZER_DIR),
        "--checkpoint", "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "--text-encoder", "qwen3vl_32b_minimax_h3_int4.safetensors",
        "--lora", f"{lora_name}:0.75:branch",
        "--quant", "dit=int8", "--quant", "text=auto", "--quant", "vae-video-dec=int8",
        "--spark", "on", "--spark-reblock-reuse", "off",
        "--sampler", "euler", "--steps", "2", "--cfg", "1.0",
        "--frames", "73", "--size", "1184x672", "--audio", "generate",
        "--qkv-chunk", "4096",
        "--preview", "off", "--offline", "--ram-budget", "24gb", "--seed", "42",
        "--tp-devices", "0,1", "--tp-transport", "host_exchange", "--tp-chunk-mb", "16", "--tp-timing", "on",
        "--prompt", PROMPT,
        "-o", str(out_mp4),
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("TELA_")}
    env["TELA_MODELS"] = str(MODELS_DIR)
    env["TELA_CACHE"] = str(CACHE_DIR)
    env["TELA_OVERWRITE"] = "1"
    env["TELA_H3_INT8_FOLD_FP32"] = "0"
    t0 = time.time()
    _, out = run_sh(cmd, env=env)
    (LOGS / "warmup_2step.log").write_text(out, encoding="utf-8")
    print(f"[WARMUP] 2-step warmup finished in {time.time() - t0:.1f}s (avail_ram={avail_ram_gib():.1f}G)", flush=True)


def submit_video_and_wait(base_url: str, out_mp4: Path, seed: int = 42, timeout_s: float = 1200.0):
    payload = {
        "prompt": PROMPT,
        "size": "1184x672",
        "frames": 73,
        "seed": seed,
        "cfg": 1.0,
    }
    t0 = time.time()
    code, body = http_json("POST", f"{base_url}/v1/videos", payload, timeout=30.0)
    if code != 202:
        raise RuntimeError(f"POST /v1/videos failed: HTTP {code} {body}")
    vid = body["id"]
    while True:
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Video job {vid} timed out after {timeout_s}s")
        time.sleep(0.25)
        code, st = http_json("GET", f"{base_url}/v1/videos/{vid}", timeout=15.0)
        if code != 200:
            raise RuntimeError(f"GET /v1/videos/{vid} failed: HTTP {code} {st}")
        status = st.get("status")
        if status == "completed":
            wall_s = time.time() - t0
            http_download(f"{base_url}/v1/videos/{vid}/content", out_mp4)
            return wall_s, st
        if status == "failed":
            raise RuntimeError(f"Video job {vid} failed: {st}")


def run_checked_group(results, gid, mode, apply, lora_name, phases, patch_sha, profile, writer, csv_f):
    key = "prof" if profile else "main"
    with tempfile.TemporaryDirectory(prefix="m27_", dir=CACHE_DIR) as fold_dir:
        kwargs = dict(
            patch_sha=patch_sha,
            profile=profile,
            csv_writer=writer,
            csv_file=csv_f,
            fold_dir=fold_dir,
        )
        start = run_serve_group(
            gid, mode, apply, lora_name, phases,
            expected_fold="miss" if apply == "fold" else None,
            **kwargs,
        )
        results[key][gid] = start
        if apply != "fold" or profile:
            return
        JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        # Separate process with unchanged models and the exact same on-disk .telafold cache.
        restart = run_serve_group(
            gid + "_hit", mode, apply, lora_name,
            [("first", 42), ("after_free", 42)],
            expected_fold="hit",
            **kwargs,
        )
        results.setdefault("restart", {})[gid] = restart
        ref = start["phases"]["first"]
        for name, row in restart["phases"].items():
            if row["sha256"] != ref["sha256"] and not streams_equal(ref["mp4"], row["mp4"]):
                raise RuntimeError(f"{gid} output changed on cache hit: {name}")
        print(
            f"[FOLD RESTART] {gid} miss={start['ready_s']}s hit={restart['ready_s']}s "
            f"free={restart.get('free_s')}s spill_mib={restart.get('free_spill_mib', 0.0)} "
            f"after_free={restart['phases']['after_free']['wall_s']}s",
            flush=True,
        )


def run_serve_group(
    group_id: str,
    mode: str,
    lora_apply: str,
    lora_name: str,
    phases,
    patch_sha: str,
    profile: bool = False,
    csv_writer=None,
    csv_file=None,
    fold_dir=None,
    expected_fold=None,
):
    tag = f"{group_id}{'_prof' if profile else ''}"
    cleanup_stale_spills()
    spill_dir = CACHE_DIR / "spill"
    spill_dir.mkdir(parents=True, exist_ok=True)
    fp32_flag = "1" if lora_apply == "fold" else "0"
    print(f"\n================ {tag}: mode={mode} lora={lora_apply} fp32={fp32_flag} prof={int(profile)} ================", flush=True)
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    work_dir = WORK / f"serve_work_{tag}"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(TELA_BIN), "serve",
        "--listen", f"127.0.0.1:{port}",
        "--work-dir", str(work_dir),
        "--spill-dir", str(spill_dir),
        "--offline",
        "--models", str(MODELS_DIR),
        "--tokenizer", str(TOKENIZER_DIR),
        "--checkpoint", "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "--text-encoder", "qwen3vl_32b_minimax_h3_int4.safetensors",
        "--lora", f"{lora_name}:0.75:{lora_apply}",
        "--quant", "dit=int8", "--quant", "text=auto", "--quant", "vae-video-dec=int8",
        "--spark", "on", "--spark-reblock-reuse", "off",
        "--sampler", "euler", "--steps", "8", "--cfg", "1.0",
        "--audio", "generate",
        "--qkv-chunk", "4096",
        "--ram-budget", "24gb",
        "--preload-codecs", "off",
        "--tp-transport", "host_exchange", "--tp-chunk-mb", "16", "--tp-timing", "on",
    ]
    if mode == "tp2":
        cmd.extend(["--tp-devices", "0,1"])
    else:
        cmd.extend(["--sp-devices", "0,1"])

    env = {k: v for k, v in os.environ.items() if not k.startswith("TELA_")}
    env["TELA_MODELS"] = str(MODELS_DIR)
    env["TELA_CACHE"] = str(CACHE_DIR)
    env["TELA_OVERWRITE"] = "1"
    if fold_dir is not None:
        env["TELA_FOLD_CACHE"] = "1"
        env["TELA_FOLD_CACHE_DIR"] = str(fold_dir)
    env["TELA_H3_INT8_FOLD_FP32"] = fp32_flag
    print(f"[FOLD  ] {tag} TELA_H3_INT8_FOLD_FP32={fp32_flag} patch={patch_sha[:12]} ram_before={avail_ram_gib():.1f}G", flush=True)
    if profile:
        env["TELA_H3_PROFILE"] = "1"

    log_path = LOGS / f"{tag}.log"
    t_start = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    logbuf = LogBuffer(proc, log_path)

    res = {
        "group": group_id,
        "tag": tag,
        "mode": mode,
        "lora": lora_apply,
        "fp32_fold": int(fp32_flag),
        "profile": int(profile),
        "phases": {},
    }
    try:
        ready_s = None
        while time.time() - t_start < 1200.0:
            if proc.poll() is not None:
                raise RuntimeError(f"Server {tag} exited prematurely (rc={proc.returncode}):\n{logbuf.since(0)[-2500:]}")
            try:
                code, _ = http_json("GET", f"{base_url}/readyz", timeout=3.0)
                if code == 200:
                    ready_s = time.time() - t_start
                    break
            except Exception:
                pass
            time.sleep(0.25)
        if ready_s is None:
            raise TimeoutError(f"Server {tag} did not become ready in 1200s")

        _, health = http_json("GET", f"{base_url}/health", timeout=10.0)
        startup_mem = query_gpu_mem_mib()
        startup_m = parse_segment_metrics(logbuf.since(0))
        has_fp32_log = any("h3_int8_fp32=ON" in x for x in startup_m["lora_fold_logs"])
        fold_state = validate_start(health, mode, lora_apply, startup_m["lora_fold_logs"])
        res["fold_cache_state"] = fold_state
        if expected_fold is not None and fold_state != expected_fold:
            raise RuntimeError(f"{tag}: expected fold cache={expected_fold}, got {fold_state}")

        res["ready_s"] = round(ready_s, 2)
        res["health_startup"] = health
        res["startup_gpu_mib"] = startup_mem
        res["startup_metrics"] = startup_m
        res["ram_after_ready_gib"] = avail_ram_gib()
        print(
            f"[READY ] {tag:8s} ready_s={ready_s:6.2f}s | parallel={health.get('parallel_mode')} "
            f"res=({health.get('resident_blocks')},{health.get('peer_resident_blocks')}) "
            f"gpu_mib=({startup_mem.get(0,0):.0f},{startup_mem.get(1,0):.0f}) "
            f"ram={res['ram_after_ready_gib']:.1f}G fp32_log={int(has_fp32_log)} fb={startup_m['has_host_reg_fallback']} "
            f"load=({startup_m.get('load_r0','-')}, {startup_m.get('load_r1','-')})",
            flush=True,
        )

        for ph_name, seed in phases:
            if ph_name == "after_free":
                cf = logbuf.cursor()
                t_f0 = time.time()
                code, fb = http_json("POST", f"{base_url}/free", timeout=300.0)
                if code != 200:
                    raise RuntimeError(f"POST /free failed: HTTP {code} {fb}")
                free_s = round(time.time() - t_f0, 2)
                after_free_mem = query_gpu_mem_mib()
                free_m = parse_segment_metrics(logbuf.since(cf))
                res["free_s"] = free_s
                res["free_resp"] = fb
                res["free_gpu_mib"] = after_free_mem
                res["free_park_logs"] = free_m["dit_park_logs"]
                res["free_spill_mib"] = free_m["spill_added_mib_sum"]
                print(
                    f"[FREE  ] {tag:8s} free_s={free_s:.2f}s spill_mib={res['free_spill_mib']:.1f} "
                    f"| gpu_mib=({after_free_mem.get(0,0):.0f},{after_free_mem.get(1,0):.0f})",
                    flush=True,
                )

            cur = logbuf.cursor()
            sampler = GpuTelemetrySampler(interval_s=2.0)
            sampler.start()
            out_mp4 = OUT_MP4_DIR / f"{tag}_{ph_name}.mp4"
            try:
                wall_s, job_json = submit_video_and_wait(base_url, out_mp4, seed=seed)
            finally:
                gpu_t = sampler.stop_summary()
            time.sleep(0.3)
            seg = logbuf.since(cur)
            pm = parse_segment_metrics(seg)
            validate_render(pm, seg, mode, profile)
            sha = sha256_file(out_mp4)
            tela_meta = job_json.get("tela", {})

            row = {
                "group": group_id,
                "mode": mode,
                "lora": lora_apply,
                "fp32_fold": int(fp32_flag),
                "profile": int(profile),
                "phase": ph_name,
                "seed": seed,
                "ready_s": res["ready_s"],
                "wall_s": round(wall_s, 2),
                "api_dit_s": round(tela_meta.get("dit_ms", 0.0) / 1000.0, 2),
                "api_enc_s": round(tela_meta.get("encode_ms", 0.0) / 1000.0, 2),
                "api_dec_s": round(tela_meta.get("decode_ms", 0.0) / 1000.0, 2),
                "cache_hit": int(bool(tela_meta.get("cache_hit", False))),
                "perf_load_s": pm["load_s"],
                "perf_enc_s": pm["enc_s"],
                "perf_dit_s": pm["dit_s"],
                "perf_vae_s": pm["vae_s"],
                "perf_total_s": pm["total_s"],
                "dit_ms": pm["dit_ms"],
                "comm_ms": pm["comm_ms"],
                "comm_pct": pm["comm_pct"],
                "ag_ms": pm["ag_ms"],
                "a2a_ms": pm["a2a_ms"],
                "quant_norm": pm["quant_norm"],
                "swiglu_quant": pm["swiglu_quant"],
                "res_r0": pm["res_r0"] or f"{health.get('resident_blocks','?')}/50",
                "res_r1": pm["res_r1"] or f"{health.get('peer_resident_blocks','?')}/50",
                "streamed_blocks": pm["streamed_blocks"],
                "rank0_mib": pm["rank0_mib"],
                "rank1_mib": pm["rank1_mib"],
                "rb": pm["rb"],
                "g0_peak_mib": gpu_t[0]["mem_max_mib"],
                "g1_peak_mib": gpu_t[1]["mem_max_mib"],
                "g0_pwr_w": gpu_t[0]["pwr_med_w"],
                "g1_pwr_w": gpu_t[1]["pwr_med_w"],
                "g0_clk_mhz": gpu_t[0]["clk_med_mhz"],
                "g1_clk_mhz": gpu_t[1]["clk_med_mhz"],
                "g0_tmp_c": gpu_t[0]["tmp_max_c"],
                "g1_tmp_c": gpu_t[1]["tmp_max_c"],
                "g0_reasons": "|".join(gpu_t[0]["reasons"]),
                "g1_reasons": "|".join(gpu_t[1]["reasons"]),
                "host_reg_fb": pm["has_host_reg_fallback"],
                "spill": pm["has_spill"],
                "sha256": sha,
                "mp4": str(out_mp4),
            }
            if profile:
                row["prof_steps"] = parse_profiler_steps(seg)

            res["phases"][ph_name] = row
            if csv_writer is not None:
                csv_writer.writerow(row)
                csv_file.flush()

            print(
                f"[{ph_name:10s}] wall={row['wall_s']:6.2f}s dit={row['perf_dit_s']:6.2f}s "
                f"vae={row['perf_vae_s']:5.2f}s load={row['perf_load_s']:5.2f}s "
                f"comm={row['comm_ms']/1000:5.2f}s ({row['comm_pct']:4.1f}%) | "
                f"res=({row['res_r0']},{row['res_r1']}) peak_mib=({row['g0_peak_mib']:.0f},{row['g1_peak_mib']:.0f}) "
                f"qn={row['quant_norm']} sq={row['swiglu_quant']} rb={row['rb']} | "
                f"P=({row['g0_pwr_w']}W,{row['g1_pwr_w']}W) clk=({row['g0_clk_mhz']:.0f},{row['g1_clk_mhz']:.0f}) "
                f"sha={sha[:10]}",
                flush=True,
            )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        logbuf.join(timeout=5.0)
        shutil.rmtree(work_dir, ignore_errors=True)
        cleanup_stale_spills()
    return res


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
        if not x1 or len(x1) != len(x2) or not all(math.isfinite(v) for x in (x1,x2) for v in x):
            raise ValueError(f"Invalid audio sample counts or nonfinite data: {len(x1)}, {len(x2)}")
        n = len(x1)
        rms1 = math.sqrt(sum(u * u for u in x1) / len(x1)) if x1 else 0.0
        rms2 = math.sqrt(sum(v * v for v in x2) / len(x2)) if x2 else 0.0
        max_abs = max((abs(x1[i] - x2[i]) for i in range(n)), default=0.0)
        rmse = math.sqrt(sum((x1[i] - x2[i]) ** 2 for i in range(n)) / n) if n else 0.0
        dot = sum(x1[i] * x2[i] for i in range(n))
        corr = dot / (math.sqrt(sum(u * u for u in x1[:n])) * math.sqrt(sum(v * v for v in x2[:n])) + 1e-18)
        res = (
            f"{label}: {psnr_line} | audio rms=({rms1:.4f},{rms2:.4f}) "
            f"max_abs={max_abs:.6g} rmse={rmse:.6g} corr={corr:.4f} bit_exact={b1 == b2}"
        )
    except Exception as e:
        raise RuntimeError(f"{label}: parity check error ({e})") from e
    print(f"[PARITY] {res}", flush=True)
    return res


def export_keyframes_and_grid(mp4_map, tag_suffix: str):
    """Extract frames 0, 36, 72 for A/B/C/D and build a 4x3 comparison sheet."""
    try:
        row_imgs = []
        for g in ("A", "B", "C", "D"):
            mp4 = Path(mp4_map[g])
            strip = FRAMES_DIR / f"{g}_{tag_suffix}_strip.png"
            run_sh([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(mp4),
                "-vf", "select='eq(n\\,0)+eq(n\\,36)+eq(n\\,72)',scale=592:336,tile=3x1",
                "-frames:v", "1", str(strip),
            ])
            row_imgs.append(strip)
        grid = FRAMES_DIR / f"fold_vs_branch_grid_{tag_suffix}.png"
        run_sh([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(row_imgs[0]), "-i", str(row_imgs[1]),
            "-i", str(row_imgs[2]), "-i", str(row_imgs[3]),
            "-filter_complex", "vstack=inputs=4",
            str(grid),
        ])
        print(f"[FRAMES] Saved 4x3 comparison grid ({tag_suffix}) -> {grid}", flush=True)
    except Exception as e:
        print(f"[FRAMES] Warning: keyframe grid export ({tag_suffix}) failed ({e})", flush=True)


def check_media(path):
    _, meta = run_sh(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                      "stream=codec_type,width,height,nb_read_frames,sample_rate,channels", "-of", "json", str(path)])
    streams = json.loads(meta)["streams"]
    video = [x for x in streams if x["codec_type"] == "video"]
    audio = [x for x in streams if x["codec_type"] == "audio"]
    if (len(video) != 1 or len(audio) != 1 or int(video[0]["nb_read_frames"]) != 73
            or (video[0]["width"], video[0]["height"]) != (1184,672)):
        raise ValueError(f"Unexpected streams in {path}: {streams}")
    return int(audio[0]["sample_rate"]), int(audio[0]["channels"])


def streams_equal(a,b):
    for stream,fmt in (("0:v:0","rawvideo"), ("0:a:0","pcm_f32le")):
        def digest(p):
            _, result = run_sh(["ffmpeg","-nostdin","-v","error","-i",str(p),"-map",stream,
                                "-c",fmt,"-f","hash","-hash","sha256","-"])
            return result.strip()
        if digest(a) != digest(b):
            return False
    return True


def main():
    t_all = time.time()
    ensure_dirs()
    cleanup_stale_spills()
    head_sha, patch_sha = stage0_build()
    lora_name = stage1_models()
    stage2_warmup(lora_name)

    groups = [
        ("A", "tp2", "branch"),
        ("B", "tp2", "fold"),
        ("C", "sp2", "branch"),
        ("D", "sp2", "fold"),
    ]
    main_phases = [
        ("first", 42),
        ("warm1", 42),
        ("warm2", 43),
        ("warm3", 44),
        ("after_free", 42),
    ]

    fieldnames = [
        "group", "mode", "lora", "fp32_fold", "profile", "phase", "seed", "ready_s",
        "wall_s", "api_dit_s", "api_enc_s", "api_dec_s", "cache_hit",
        "perf_load_s", "perf_enc_s", "perf_dit_s", "perf_vae_s", "perf_total_s",
        "dit_ms", "comm_ms", "comm_pct", "ag_ms", "a2a_ms",
        "quant_norm", "swiglu_quant", "res_r0", "res_r1", "streamed_blocks",
        "rank0_mib", "rank1_mib", "rb",
        "g0_peak_mib", "g1_peak_mib", "g0_pwr_w", "g1_pwr_w",
        "g0_clk_mhz", "g1_clk_mhz", "g0_tmp_c", "g1_tmp_c", "g0_reasons", "g1_reasons",
        "host_reg_fb", "spill", "sha256",
    ]
    csv_f = open(CSV_PATH, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    csv_f.flush()

    all_res = {
        "release_branch": RELEASE_BRANCH,
        "head_commit": head_sha,
        "patch_sha256": patch_sha,
        "main": {},
        "prof": {},
        "parity": [],
    }

    print("\n================ STAGE 3: 4-GROUP PERSISTENT `tela serve` MAIN SUITE (Profiler OFF) ================", flush=True)
    audio_formats = set()
    for gid, mode, lora_apply in groups:
        run_checked_group(all_res, gid, mode, lora_apply, lora_name, main_phases, patch_sha, False, writer, csv_f)

        JSON_PATH.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        phases = all_res["main"][gid]["phases"]
        audio_formats.update(check_media(row["mp4"]) for row in phases.values())
        if len(audio_formats) != 1:
            raise RuntimeError(f"Inconsistent audio formats: {audio_formats}")
        for name in ("warm1", "after_free"):
            if phases[name]["sha256"] != phases["first"]["sha256"] and not streams_equal(
                    phases["first"]["mp4"], phases[name]["mp4"]):
                raise RuntimeError(f"{gid} seed 42 decoded output changed in {name}")

    print("\n================ STAGE 4: MULTI-SEED AUDIO/VIDEO PARITY & KEYFRAMES ================", flush=True)
    parity = []
    for gid, _, _ in groups:
        ph = all_res["main"][gid]["phases"]
        s1, s2, s3 = ph["first"]["sha256"], ph["warm1"]["sha256"], ph["after_free"]["sha256"]
        msg = f"{gid} seed=42 decoded A/V identical, MP4 SHA first==warm1:{s1==s2} first==after_free:{s1==s3}"
        print(f"[DET   ] {msg}", flush=True)
        parity.append(msg)

    for ph_key, seed_label in [("first", "seed42"), ("warm2", "seed43"), ("warm3", "seed44")]:
        mp4s = {gid: Path(all_res["main"][gid]["phases"][ph_key]["mp4"]) for gid, _, _ in groups}
        parity.append(compare_mp4(mp4s["A"], mp4s["B"], f"[{seed_label}] A(TP2_branch)_vs_B(TP2_fold_fp32)"))
        parity.append(compare_mp4(mp4s["C"], mp4s["D"], f"[{seed_label}] C(SP2_branch)_vs_D(SP2_fold_fp32)"))
        parity.append(compare_mp4(mp4s["A"], mp4s["C"], f"[{seed_label}] A(TP2_branch)_vs_C(SP2_branch)"))
        parity.append(compare_mp4(mp4s["B"], mp4s["D"], f"[{seed_label}] B(TP2_fold_fp32)_vs_D(SP2_fold_fp32)"))
        export_keyframes_and_grid(mp4s, seed_label)
    all_res["parity"] = parity
    JSON_PATH.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    print("\n================ STAGE 5: PROFILER-ON DIAGNOSTIC PASS (1 run per group) ================", flush=True)
    for gid, mode, lora_apply in groups:
        run_checked_group(all_res, gid, mode, lora_apply, lora_name, [("prof", 42)], patch_sha, True, writer, csv_f)

    csv_f.close()
    if TE_OFFLOAD_DIR.exists():
        shutil.rmtree(TE_OFFLOAD_DIR, ignore_errors=True)
        print(f"[DISK ] Cleaned temporary {TE_OFFLOAD_DIR}", flush=True)
    JSON_PATH.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# Kaggle Physical 2x T4 `tela serve` A/B/C/D: Branch vs Opt-in FP32 Fold (`{RELEASE_BRANCH} @ {head_sha[:7]}`, patch `{patch_sha[:12]}`)",
        "",
        "## 1. Persistent `tela serve` Lifecycle Summary (Profiler OFF, 1184x672, 73f, 8 steps, ReblockCache=off)",
        "",
        "| Group | Mode | LoRA | FP32 | Ready (s) | First Wall / DiT (s) | Warm Med Wall / DiT / VAE (s) | Post-`/free` Wall / Load / DiT (s) | Comm Med (s / %) | First render residency (R0, R1) | Sampled render peak VRAM G0/G1 (MiB) | `qn` / `sq` |",
        "|---|---|---|---:|---:|---|---|---|---|---|---|---|",
    ]
    warm_med = {}
    for gid, mode, lora_apply in groups:
        g = all_res["main"][gid]
        ph = g["phases"]
        ws = [ph["warm1"], ph["warm2"], ph["warm3"]]
        w_wall = statistics.median(x["wall_s"] for x in ws)
        w_dit = statistics.median(x["perf_dit_s"] for x in ws)
        w_vae = statistics.median(x["perf_vae_s"] for x in ws)
        w_comm = statistics.median(x["comm_ms"] for x in ws) / 1000.0
        w_cpct = statistics.median(x["comm_pct"] for x in ws)
        p0 = max(x["g0_peak_mib"] for x in ph.values())
        p1 = max(x["g1_peak_mib"] for x in ph.values())
        warm_med[gid] = (w_wall, w_dit, w_vae, w_comm)
        f1 = ph["first"]
        af = ph["after_free"]
        lines.append(
            f"| **{gid}** | `{mode}` | `{lora_apply}` | `{g['fp32_fold']}` | `{g['ready_s']:.2f}` | "
            f"`{f1['wall_s']:.2f}` / `{f1['perf_dit_s']:.2f}` | "
            f"**`{w_wall:.2f}`** / **`{w_dit:.2f}`** / `{w_vae:.2f}` | "
            f"`{af['wall_s']:.2f}` / `{af['perf_load_s']:.2f}` / `{af['perf_dit_s']:.2f}` | "
            f"`{w_comm:.2f}s` (`{w_cpct:.1f}%`) | `{f1['res_r0']}`, `{f1['res_r1']}` | "
            f"`{p0:.0f}` / `{p1:.0f}` | `{f1['quant_norm']}` / `{f1['swiglu_quant']}` |"
        )

    def pct(a, b):
        return f"{((a - b) / b * 100):+.2f}%" if b > 0 else "N/A"

    lines.extend([
        "",
        "### Warm Steady-State Deltas",
        f"- **B vs A (TP2 FP32 fold vs TP2 branch)**: Warm Wall `{pct(warm_med['B'][0], warm_med['A'][0])}` (`{warm_med['B'][0]:.2f}s` vs `{warm_med['A'][0]:.2f}s`), DiT `{pct(warm_med['B'][1], warm_med['A'][1])}` (`{warm_med['B'][1]:.2f}s` vs `{warm_med['A'][1]:.2f}s`)",
        f"- **D vs C (SP2 FP32 fold vs SP2 branch)**: Warm Wall `{pct(warm_med['D'][0], warm_med['C'][0])}` (`{warm_med['D'][0]:.2f}s` vs `{warm_med['C'][0]:.2f}s`), DiT `{pct(warm_med['D'][1], warm_med['C'][1])}` (`{warm_med['D'][1]:.2f}s` vs `{warm_med['C'][1]:.2f}s`)",
        f"- **D vs B (SP2 FP32 fold vs TP2 FP32 fold)**: Warm Wall `{pct(warm_med['D'][0], warm_med['B'][0])}` (`{warm_med['D'][0]:.2f}s` vs `{warm_med['B'][0]:.2f}s`), DiT `{pct(warm_med['D'][1], warm_med['B'][1])}` (`{warm_med['D'][1]:.2f}s` vs `{warm_med['B'][1]:.2f}s`)",
        f"- **D vs A (SP2 FP32 fold vs TP2 branch baseline)**: Warm Wall `{pct(warm_med['D'][0], warm_med['A'][0])}` (`{warm_med['D'][0]:.2f}s` vs `{warm_med['A'][0]:.2f}s`), DiT `{pct(warm_med['D'][1], warm_med['A'][1])}` (`{warm_med['D'][1]:.2f}s` vs `{warm_med['A'][1]:.2f}s`)",
        "",
        "## 1b. M2.7 Fold Cache Restart (`hit`) & `/free` Lifecycle Summary",
        "",
        "| Group | Cache State | Ready (s) | `POST /free` (s) | `/free` Spill (MiB) | Post-`/free` Wall / Load / DiT (s) |",
        "|---|---|---:|---:|---:|---|",
    ])
    for gid, _, _ in groups:
        g = all_res["main"][gid]
        af = g["phases"]["after_free"]
        lines.append(
            f"| **{gid}** | `{g.get('fold_cache_state') or 'n/a'}` | `{g['ready_s']:.2f}` | "
            f"`{g.get('free_s', 0.0):.2f}` | `{g.get('free_spill_mib', 0.0):.1f}` | "
            f"`{af['wall_s']:.2f}` / `{af['perf_load_s']:.2f}` / `{af['perf_dit_s']:.2f}` |"
        )
        rg = all_res.get("restart", {}).get(gid)
        if rg:
            raf = rg["phases"]["after_free"]
            lines.append(
                f"| **{gid}_hit** | `{rg.get('fold_cache_state') or 'hit'}` | **`{rg['ready_s']:.2f}`** | "
                f"**`{rg.get('free_s', 0.0):.2f}`** | **`{rg.get('free_spill_mib', 0.0):.1f}`** | "
                f"`{raf['wall_s']:.2f}` / `{raf['perf_load_s']:.2f}` / `{raf['perf_dit_s']:.2f}` |"
            )

    lines.extend([
        "",
        "## 2. Profiler-ON Step 3 (Spark Sparse) Breakdown (ms)",
        "",
        "| Group | Step Wall | Comm | Weight Stream | QKV GEMM | OutProj | Spark Attn | MLP | LoRA | Unaccounted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for gid, _, _ in groups:
        st = all_res["prof"][gid]["phases"]["prof"].get("prof_steps", {}).get(3, {})
        lines.append(
            f"| **{gid}** | `{st.get('step_wall_ms',0):.1f}` | `{st.get('comm_ms',0):.1f}` | "
            f"`{st.get('weight_stream_ms',0):.2f}` | `{st.get('qkv_ms',0):.1f}` | "
            f"`{st.get('out_proj_ms',0):.1f}` | `{st.get('spark_attn_ms',0):.1f}` | "
            f"`{st.get('mlp_ms',0):.1f}` | `{st.get('lora_ms',0):.1f}` | `{st.get('unaccounted_ms',0):.1f}` |"
        )

    lines.extend([
        "",
        "## 3. Multi-Seed Parity & Determinism",
        *[f"- {p}" for p in parity],
        "",
        f"Total wall time: {(time.time() - t_all) / 60:.1f} min",
    ])
    md = "\n".join(lines)
    SUMMARY_MD.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print("\n================ KAGGLE 2x T4 FOLD vs BRANCH SERVE BENCHMARK COMPLETE! ================", flush=True)


if __name__ == "__main__":
    main()
