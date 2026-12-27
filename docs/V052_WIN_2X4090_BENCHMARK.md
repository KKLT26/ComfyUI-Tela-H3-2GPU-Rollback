# Physical Windows Native `2× RTX 4090` (WDDM / No P2P) Benchmark & P0 File-Cache Fix (`v0.5.2`)

> **Scope**: First full end-to-end validation of Zero-NCCL dual-GPU MiniMax H3 (`TP2`, `SP2`, `2-GPU Parallel VAE`, `SP2 Fold`) on **physical Windows Server 2022 WDDM with two RTX 4090 GPUs and zero CUDA P2P / zero NVLink**, plus root-cause diagnosis and verification of the Windows Direct I/O (`FILE_FLAG_NO_BUFFERING`) file-cache fix (`v0.5.2`).

---

## 1. Test Environment & Unified Workload

| Item | Specification |
| :--- | :--- |
| **OS / Driver / CUDA** | Windows Server 2022 64-bit · NVIDIA Driver `610.47` (WDDM) · CUDA UMD `13.3` |
| **GPUs / Interconnect** | `2× NVIDIA GeForce RTX 4090` (`sm_89`, `23.99 GiB × 2`, `128 SMs × 2`), PCIe Gen4 ×16, **CUDA P2P = Unavailable (`canAccessPeer = 0`)**, no NVLink |
| **Host CPU / RAM / Disk** | 32 vCPU · 128 GB RAM · Cloud VirtIO disk (`~134–154 MB/s` sequential read) |
| **ComfyUI Launch** | ComfyUI `v0.49.0`, `torch 2.16.0+cu132`, `comfy-kitchen 0.2.45` (`sol_attn` ON), started with **`--cuda-device all --reserve-vram 0.8 --use-ck-attention`** |
| **Workload** | `1344×768` (768p) · `243 frames (10.125 s)` · 2-Pass SelfLift (`8+4 = 12` steps, `lowres_scale=0.55`) · Spark ON · Audio ON · `minimax_h3_ref2va_pruned_int8_convrot` + `turbo_8step @ 0.75` · Seed `20261203` (main comparison) / `20261202` (visual/baseline) |

> **Important Windows ComfyUI `v0.49+` Launch Requirement**:
> On Windows, ComfyUI `main.py` sets `os.environ["CUDA_VISIBLE_DEVICES"] = "0"` by default whenever no explicit device flag or environment variable is provided, hiding GPU 1+. Start ComfyUI with **`--cuda-device all`** to expose both GPUs (not needed if you already expose multiple GPUs via `CUDA_VISIBLE_DEVICES` or other launch flags; if only one GPU is still visible after adding `--cuda-device all`, check whether `CUDA_VISIBLE_DEVICES=0` is set in your launch script or environment variables).

---

## 2. Phase 1: Physical Windows WDDM Interconnect (`p2p-bench.exe`)

- **CUDA P2P**: Unavailable both directions (`canAccessPeer = 0`, standard Windows WDDM).
- **Transport Sweep (`205.1 MiB` BF16 `[20000 × 5376]`, 10 iters)**:
  - `host_exchange` (`chunk=32 MiB`): **`14.048 ms`** (`15.31 GB/s` uni / `30.6 GB/s` bidir, `peer_mismatch = 0` PASS)
  - `host_bounce`: `17.462 ms` (`12.31 GB/s`)
  - `host_pipeline`: `23.984 ms` (`8.97 GB/s`)
- **TP2 vs SP2 Per-Layer Comm Micro-Benchmark (`host_exchange`, `20000×5376`, 30 iters)**:
  - TP2 (`2× AllReduce`): `28.575 ms/layer`
  - **SP2 (`AllGather + AllToAll`)**: **`13.375 ms/layer`** (**`-53.2%`**, `2.14×` faster comm)
- **Self-Tests**: `--test-sp2-comm` 5/5 PASS (incl. 400 rounds odd-row `ag_err=0 a2a_err=0 g10_err=0`); `--test-fold-fp32` 4/4 PASS (`max_abs=0.00e+00`).

---

## 3. Main End-to-End Comparison (Same Seed `20261203`, `v0.5.2` P0 Fix Active)

| Configuration | Residency | Pass 1 Step | Pass 2 Step | Video VAE (Server / Wall) | End-to-End Wall | vs. Native 1-GPU |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: |
| **ComfyUI Native 1-GPU** *(isolated process, OS cache warm)* | — | `3.88 s/it` *(stage avg)* | `14.00 s/it` *(stage avg)* | Native | **`142.21 s`** | Baseline |
| **Tela 1-GPU Branch** *(warm server)* | `48→37/50` | `5.81 s/it` *(steady)* | `15.75 s/it` *(steady)* | `9.36 s / 11.31 s` (1gpu) | `173.12 s` | `+21.7%` slower |
| **Tela 2-GPU SP2 Branch** *(warm server)* | `50+50` | **`3.05 s/it`** *(steady)* | **`10.37 s/it`** *(steady)* | **`5.61 s / 8.27 s`** (2gpu) | **`128.39 s`** | **`-9.7%` (`-13.82 s`)** |
| **Tela 2-GPU SP2 Fold** *(warm server, `.telafold` hit)* | `50+50` | **`2.60 s/it`** *(steady)* | **`9.05 s/it`** *(steady)* | **`5.49 s / 7.60 s`** (2gpu) | **`115.31 s`** | **`-18.9%` (`-26.90 s`)** |

**Methodology & Caveats**:
1. **Native 1-GPU isolation**: Native ComfyUI 1-GPU encountered `CUDA_ERROR_OUT_OF_MEMORY` (sticky CUDA context error) on its second consecutive run on a 24 GB RTX 4090, so the `142.21 s` seed-`20261203` measurement was taken in a freshly restarted ComfyUI process with Windows OS file cache already warmed, whereas Tela groups are warm server runs. Treat the `-9.7%` / `-18.9%` wall-clock deltas accordingly rather than as identical back-to-back single-process warm runs.
2. **Per-step timing definitions**: ComfyUI Native `3.88 s/it` (`31s / 8`) and `14.00 s/it` (`56s / 4`) are full-stage averages (`stage_time / steps`); Tela per-step figures are steady-state averages excluding warmup/prep step overhead.
3. **SP2 Fold trade-off**: Initial `E_tela_2gpu_sp2_fold_cold` (including `.telafold` creation) took `306.35 s` (`179.8 s` managed server boot), while warm server hits (`29.9 s` restart boot) cut each run by `~13 s` vs SP2 Branch (`115.31 s` vs `128.39 s`). Dual-GPU `auto` therefore keeps **`branch` as the default**; switch to `fold` for repeated batch runs using a fixed LoRA.
4. **Multi-run stability**: `v0.5.1` baseline completed 3 consecutive SP2 runs without observing continuous VRAM growth (`23747 → 23751 → 23751 MiB` on GPU 0; `21763 → 21761 → 21761 MiB` on GPU 1); `v0.5.2` (P0 fixed) completed 2 consecutive SP2 regression runs (`23676 → 23680 MiB`; `21761 → 21761 MiB`).

---

## 4. 12-Step Hardware CUDA-Event Communication Breakdown (Windows WDDM No-P2P)

Measured with `TELA_H3_PROFILE=1` + `TELA_TP_TIMING=1` (`host_exchange`, `Branch`, `1344×768 243f`, denominator = GPU 0 per-step stream time):

| 12-Step Aggregate | TP2 (`host_exchange`) | **SP2 (`host_exchange`)** | SP2 vs TP2 Delta |
| :--- | ---: | ---: | :---: |
| GPU 0 Total Stream Time | `91.31 s` | **`69.95 s`** | `-21.36 s` |
| **Total Communication Time** | `35.91 s` (`39.33%`) | **`15.83 s` (`22.63%`)** | **`-20.08 s` (`-55.9%`)** |
| Non-Comm Compute Time | `55.39 s` | `54.12 s` | `-1.28 s` |
| Pass 1 Comm % (All 8 / Spark 6) | `44.59%` / `45.97%` | **`27.72%`** / **`28.64%`** | `-53.9%` comm time |
| **Pass 2 768p Comm % (All 4 / Spark 3)** | `36.45%` / `40.46%` | **`19.99%`** / **`22.55%`** | **`-57.2%` comm time** |

- **94% of SP2's GPU stream speedup over TP2 (`20.08 s / 21.36 s`) came directly from cutting non-P2P communication** (`AllGather 8.92 s [56.3%] + AllToAll 6.92 s [43.7%]`).
- Pure 2-GPU Video VAE decode kernel time (`243f 768p`): **`4.88 s`** (`gpu0 = 4.59 s`, `gpu1 = 4.57 s`, `seam = 6.6 ms`, balanced 50/50 split).

---

## 5. P0 Windows File-Cache Fix (`native/src/core/os/fs.cpp`)

### Root Cause
Prior to `v0.5.2`, `MappedFile::prefers_cached_read_cold()` checked host RAM budget only under `#ifdef __linux__` and unconditionally returned `false` on Windows, while `MappedFile::is_cached()` latched the initial cold-cache probe via `std::call_once`. Consequently, `PinnedUploader::plan_read()` permanently selected `JobKind::read_direct` (`FILE_FLAG_NO_BUFFERING`), bypassing the Windows OS file cache even on 64–128 GB RAM hosts. Every `/free` unpark (`prep`), single-GPU streamed block, and VAE reload re-read gigabytes straight from physical disk.

### Fix (`TELA_WIN_CACHED_READ=auto|1|0`)
- **Physical-RAM Decoupled Budget (`auto`, default)**: On Windows, `prefers_cached_read_cold()` checks real physical host RAM via `GlobalMemoryStatusEx` (`avail_phys - reserve >= file_size`, reserving `max(host_reserve_bytes, 8 GiB)` on `>= 32 GiB` hosts) **independently of the engine's private `--ram-budget` cap** (because Windows Standby RAM consumes zero commit charge and is instantly reclaimed by the OS under memory pressure). Thus 64 GB workstations running managed `--ram-budget 12gb` still hit OS file cache while keeping Tela's private/pinned heap capped at `12 GiB`, and 16–32 GB hosts safely fall back to Direct I/O (`read_direct`). Optional `TELA_WIN_CACHE_BUDGET_MB` caps the cache-eligibility check independently.
- **Removed `FILE_FLAG_SEQUENTIAL_SCAN` Eviction Trap (`fs.cpp`)**: On Windows 11 64 GB desktops, `ReOpenFile(..., FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN)` demoted >16 GiB sequential reads to Priority-0 Standby and recycled views before the full 19.5 GiB checkpoint finished (`0%` cache hit on reload, `15.93 s / 19.61 GiB` re-read on local NVMe). Switching `read_cached()` to plain `FILE_FLAG_OVERLAPPED` keeps checkpoint pages in Normal-Priority Standby RAM across reloads.
- **TTL Re-probe, Override & Diagnostics**: Replaces permanent `std::call_once` cold latch in `is_cached()` with a 15-second re-probe interval; supports `TELA_WIN_CACHED_READ=0` (`direct`) / `1` (`cached`) / `auto`; emits a single `[tela:io] win_io_plan` line per large file (`>= 64 MiB`, filename only).

### Controlled Verification (Physical `2× RTX 4090` Cloud Disk + Local Windows 11 64 GB NVMe / `2080 Ti`)
1. **Isolated TP2 6-Step `/free` Recovery (`Y` group, strict `VALID`: 6/6 steps + 1 dual-rank park)**:

| Metric | Control (`TELA_WIN_CACHED_READ=0` Direct I/O) | **`v0.5.2` (`TELA_WIN_CACHED_READ=auto`)** | Delta |
| :--- | ---: | ---: | :---: |
| **`/free` Weight Recovery (`prep`)** | `104.35 s` | **`4.81 s`** | **`-95.4%` (`21.69×`)** |
| **Physical Disk Read (`disk_io_counters`)** | `16.320 GiB` | **`0.0 GiB`** | **`-100.0%` (0 physical disk I/O)** |
| `tela.exe` Logical IO Read | `16.320 GiB` | `16.316 GiB` | Served from Windows Standby RAM |
| Hard Page Faults (`Pages Input/sec` max) | `1.0` | **`0.0`** | Zero paging |
| End-to-End Case Wall (incl. Qwen + VAE) | `165.57 s` | **`49.76 s`** | `3.33×` *(slow cloud-disk env)* |

2. **Full 2-Pass Cloud-Disk Impact (`145 MB/s` VirtIO disk, OS cache warmed after Step 1B)**:
   - `B_tela_1gpu_branch`: `725.04 s` (`41.61 s/it` P2 streaming, `156.7 s` boot) → **`189.59 s`** (`15.80 s/it` P2, **`6.1 s`** boot)
   - `C_tela_2gpu_tp2_branch`: `406.90 s` (`40.6 s` boot) → **`188.91 s`** (`34.5 s` boot)
   - `D_tela_2gpu_sp2_branch`: `814.71 s` (`210.0 s` boot) → **`149.09 s`** (**`16.7 s`** boot, `-193.3 s` boot + `-456 s` prep)
   - `D_stab_run2` (SP2 warm): `596.76 s` → **`128.39 s`** (2-GPU VAE `21.41 s → 5.61 s`)
   - *Note*: The `3.8×–5.5×` full-run speedups above reflect removing Direct I/O thrashing on a `~145 MB/s` cloud disk; speedup on local NVMe SSDs is measured separately below.
3. **Local Windows 11 64 GB NVMe SSD + `RTX 2080 Ti` Regression (Exact Managed `--ram-budget 12gb`)**:
   - **Direct I/O Control (`TELA_WIN_CACHED_READ=0`, `--ram-budget 12gb`)**: `cold_cached=0`, `ready_s = 14.58 s`, `phys_disk_IO = 19.54 GiB` (same ~14.3 s / 19.5 GiB observed before removing `FILE_FLAG_SEQUENTIAL_SCAN`).
   - **`v0.5.2` Managed Default (`TELA_WIN_CACHED_READ=auto`, `--ram-budget 12gb`, Run 1 / Run 2)**: `phys_avail_mib = 49935 MiB`, `engine_budget_mib = 12288 MiB`, `mode=auto cold_cached=1`, **`dit_load_timing = 3.35–3.37 s`**, **`serve ready_s = 3.67–3.74 s`**, **`phys_disk_IO = 0.001–0.006 GiB`** (`3.9×` faster reload even on a local NVMe SSD, retaining 19.5 GiB across server restarts).
   - **32 GB Low-RAM Fallback (`TELA_WIN_CACHED_READ=auto`, `TELA_WIN_CACHE_BUDGET_MB=24576`, `--ram-budget 4gb`)**: logged `mode=auto cold_cached=0` (safely falls back to Direct I/O).

---

## 6. Output Consistency & Visual Fidelity Verification

- **P0 Cache Fix Byte-Identity (5/5 Pairs, Full 64-char SHA-256)**:
  - `B_tela_1gpu_branch`, `C_tela_2gpu_tp2_branch`, `D_tela_2gpu_sp2_branch`, `D_stab_run2`, and `P_prof_tp2_branch` produced **100% byte-identical MP4 files** before and after the P0 cache fix (`samefile == False`, full 64-char SHA-256 exact match).
- **SP2 Fold Cold vs. Warm 3-Layer Media Audit (Seed `20261202`)**:
  - Container MP4 file hash differs solely due to ComfyUI workflow metadata (`spillNonce` / filename prefix).
  - **Encoded video stream**, **encoded audio stream**, **decoded `rawvideo` pixels**, and **decoded `pcm_f32le` audio** are **100% SHA-256 identical** across cold and warm Fold runs.
- **Cross-Mode Differences (Full 243-Frame FFmpeg PSNR, Seed `20261203`)**:
  - Native 1-GPU vs SP2 Branch: `15.94 dB` | Native 1-GPU vs SP2 Fold: `15.90 dB`
  - Tela 1-GPU Branch vs SP2 Branch: `20.64 dB` | SP2 Branch vs SP2 Fold: `20.06 dB`
  - *Conclusion*: Different execution backends/LoRA modes produce measurable trajectory/detail differences (motion shifts strongly reduce pixelwise PSNR and do not by themselves imply quality degradation), so **do not claim lossless/pixel-identical parity across Native, SP2, and Fold**.
