# v0.4.0-perf Milestone 1: Four-Layer H3 Profiler + SM75 Spark INT8 Attention Optimization

> Branch: `feat/v0.4.0-perf` (branched from `feat/v0.3.0 @ 2ad727c`; `main` stays on stable `v0.1.1` and `feat/v0.3.0` stays on `v0.3.0-beta.1`)

## 1. What Was Built

### A. Four-Layer Zero-Overhead H3 DiT + Spark Stage Profiler (`TELA_H3_PROFILE=1`)
- **Default OFF** (`TELA_H3_PROFILE` unset or `0`): zero runtime allocations and zero overhead.
- **Pre-allocated reusable per-device CUDA Event pool** (up to 8,192 events per GPU rank, single synchronization at step end, zero inter-operator `cudaStreamSynchronize()`).
- **Covers both `qkv_chunk=OFF` and `qkv_chunk>0` execution paths**, achieving **99.6% – 100.0% accounted stream coverage** on real 50-layer MiniMax H3 steps (note: `Unaccounted Stream Time` measures gaps outside operator spans; inner-operator GPU idle / host launch bubbles require Nsight Systems for micro-level attribution):
  - **Layer 1**: GPU / SM architecture, backend, attention mode, LoRA mode, TP topology & block residency, step wall / GPU stream time, Accounted Ops, Weight Streaming stall, Communication exposed, and Unaccounted Stream Time (plus per-rank CUDA event pool overflow / record error diagnostics).
  - **Layer 2**: Per-operator, Spark sub-stage, and fine-grained Sub-MLP breakdown (`AdaLN`, `QKV GEMM`, `Dense Attention`, `Spark Reblock`, `Spark Reblock Cache`, `Spark Quant QKV`, `Spark Summarize KV`, `Spark Route Score`, `Spark Route Top-K`, `Spark Exact Sparse`, `Spark Exact Dense Tail`, `Out Projection`, `MLP Norm2+Quant`, `MLP FC1 (+SwiGLU)`, `MLP FC1 LoRA`, `MLP SwiGLU`, `MLP Act Quant`, `MLP FC2 (+Gate)`, `AllReduce #1/#2`, `Residual Gate`, `Weight Streaming`).
  - **Layer 3**: Live runtime fusion & kernel state sourced directly from `perf::state().snapshot()` and active kernel dispatchers (zero inference/guessing).
  - **Layer 4**: Dual-GPU compute balance (per-rank `RankGuard` + per-rank CUDA event pool matching device context) & exposed/hidden communication overlap ratio.
- **Bit-exactness & overhead**: `TELA_H3_PROFILE=1` vs `OFF` on identical `vram_plan` + `qkv_chunk=OFF` (73f 4-step render) produces **`ffmpeg PSNR = inf dB`** (zero pixel difference across all frames). No measurable performance penalty was observed in current tests (`sample_ms` `34.92 s` vs `35.83 s`, `-2.54%` within run-to-run boost jitter; total wall `57.15 s` vs `57.51 s`, `0.63%`; note that enabling the Profiler intentionally disables CUDA Graph so per-op CUDA events execute).

### B. SM75 (Turing) Spark INT8 Sparse Attention Kernel (`sm75_16k_sb2`)
- **Root Cause Found**: Upstream `exact_sparse_int8_kernel` declares `2 * (2 * 8 KiB + 512 B) = 33 KiB` of shared memory while intending `__launch_bounds__(128, 2)`. On Turing (`sm_75`: RTX 2080 Ti / Tesla T4), max shared memory per SM is `64 KiB` (`33 KiB × 2 = 66 KiB > 64 KiB`), capping occupancy to **1 block/SM (4 warps = 12.5%)**. Furthermore, `cp_async16` has no hardware async copy on `< sm_80` and falls back to synchronous loads/stores.
- **Solution (strictly isolated under `cc < 80`, zero SM80+ impact)**:
  - `sm75_16k_sb2` (**new SM75 default**): `16.0 KiB` single-buffer KV staging + read-only `__ldg` scale loads + `__launch_bounds__(128, 2)` → **2 blocks/SM (25% occupancy)**, **64 KiB L1 cache preserved**, **0 bytes register/local memory spill**.
  - `sm75_32k_db` (`32k`): `32.0 KiB` double-buffer + `__ldg` scale + `MaxShared` 64 KiB carveout → 2 blocks/SM, 0 spills.
  - Runtime selector preserved for A/B testing: `TELA_SM75_SPARK_MODE=16k|32k|16k3|baseline`.

---

## 2. RTX 2080 Ti (`sm_75`) Hardware Benchmarks

Test hardware: `NVIDIA GeForce RTX 2080 Ti 22 GiB` (`sm_75`, 68 SMs, L2 = 5.5 MiB, Windows WDDM, empirical `TC_INT8 ≈ 154–155 TOPS`).

### 2.1 Microbenchmark (`test_kernels_roofline --filter spark::exact_sparse`)

| Mode (`TELA_SM75_SPARK_MODE`) | Design (`sm_75`) | `16mp` (17,644 rows)<br>Cold / Warm | `16mp` Achieved / SOL | `crush` (30,435 rows)<br>Cold / Warm | `crush` Achieved / SOL | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | Upstream 33 KiB DB (1 blk/SM) | 27.39 / 27.36 ms | 82.33 TOPS (53.0%) | 91.64 / 88.98 ms | 81.69 TOPS (52.6%) | 1.00× |
| `32k` (`sm75_32k_db`) | 32 KiB DB + `__ldg`, 2 blk/SM, 0 spill | 22.28 / 22.45 ms | 101.22 TOPS (65.7%) | **68.48** / 68.68 ms | **109.32 TOPS (70.9%)** | 1.23× / **1.34×** |
| **`16k` (`sm75_16k_sb2`, default)** | 16 KiB SB + `__ldg` + **64 KiB L1**, 2 blk/SM, 0 spill | **21.13 / 21.48 ms** | **106.70 TOPS (68.9%)** | 69.36 / **68.47 ms** | 107.93 TOPS (69.7%) | **1.30×** / 1.32× |
| `16k3` (`sm75_16k_sb3`) | 16 KiB SB, 3 blk/SM (32 B stack spill) | 22.11 / 21.87 ms | 101.98 TOPS (66.5%) | 72.62 / 71.98 ms | 103.08 TOPS (67.2%) | 1.24× / 1.26× |

All 4 modes passed `kernels_roofline ok`.

### 2.2 Real End-to-End MiniMax H3 Render (`1184×672, 129 frames / 5.9s, 8 steps, --spark on, --audio generate, seed=42`)

Workload: `rows=33,137`, `heads=56`, `INT8 ConvRot`, `44/50` resident blocks (`qkv_chunk=4096`), cached prompt encoding.

| SM75 Mode | `Spark Exact Sparse`<br>Avg / Step | 6 Spark Steps<br>`Exact Sparse` Sum | 6 Spark Steps<br>Wall Sum | Full 8-Step DiT<br>Total | Video Parity (`ffmpeg PSNR`) |
|---|---:|---:|---:|---:|---|
| `baseline` (33 KiB) | 4,881.2 ms | 29.29 s | 114.68 s | 172.26 s | Reference |
| `32k` (`sm75_32k_db`) | 3,757.7 ms (-23.0%) | 22.55 s (-6.74 s) | 106.47 s (-7.2%) | 163.91 s (-8.35 s / -4.8%) | **`inf dB` (bit-exact)** |
| `16k` (`sm75_16k_sb2`, default) | **3,730.7 ms (-23.6% / 1.31×)** | **22.38 s (-6.91 s)** | **106.08 s (-8.60 s / -7.5%)** | **162.05 s (-10.21 s / -5.9%)** | **`inf dB` (bit-exact)** |

> **Methodology notes**:
> - `Spark Exact Sparse` directly accounts for **6.91 s** of the `10.21 s` single-run full-DiT drop; the remaining `3.30 s` includes dense-step / system-level boost & memory-contention variance and should not be attributed solely to the sparse kernel.
> - Between `16k` and `32k`, the single-run sparse delta is small (`~0.72%`, `3,730.7 ms` vs `3,757.7 ms`); `16k` is retained as the current SM75 default based on its `+5.1%` win on `16mp` Roofline (`21.13 ms` vs `22.28 ms`) and halved shared-memory footprint (`16 KiB` vs `32 KiB`), with `TELA_SM75_SPARK_MODE` preserved for multi-round alternating A/B verification.

### 2.3 Full 100%-Accounted Operator Breakdown (Default `sm75_16k_sb2`, `1184×672, 129f, rows=33,137`)

| Operator / Stage | Dense Step (Step 1)<br>`28.48 s` (100.0% GPU) | Spark Reblock Step (Step 2)<br>`18.14 s` (100.0% GPU) | Spark Cached Step (Step 3)<br>`16.97 s` (99.6% GPU) |
|---|---:|---:|---:|
| `Dense Attention` | **16,196.0 ms (56.9%)** | — | — |
| `MLP (Norm2+FC1+SwiGLU+FC2)` | 7,616.2 ms (26.7%) | **7,667.2 ms (42.3%)** | **7,629.9 ms (45.0%)** |
| `Spark Exact Sparse (sm75_16k_sb2)` | — | **3,726.8 ms (20.5%)** | **3,813.9 ms (22.5%)** |
| `QKV GEMM` | 3,367.8 ms (11.8%) | 3,397.7 ms (18.7%) | 3,388.0 ms (20.0%) |
| `Out Projection` | 1,232.2 ms (4.3%) | 1,256.0 ms (6.9%) | 1,242.8 ms (7.3%) |
| `Spark Reblock` | — | 1,095.3 ms (6.0%) | 0.0 ms (cached) |
| `Spark Quant QKV` + `Summarize KV` | — | 630.0 ms (3.5%) | 430.3 ms (2.6%) |
| `Spark Exact Dense Tail` | — | 318.9 ms (1.8%) | 335.5 ms (2.0%) |
| `Spark Route Score` + `Top-K` | — | 37.8 ms (0.2%) | 39.3 ms (0.3%) |
| `Spark Reblock Cache` (H2D/D2H) | — | 0.30 ms (0.0%) | 1.89 ms (0.0%) |
| `Weight Streaming` (4/50 blocks) | 0.01 ms (0.0%) | 0.01 ms (0.0%) | 0.01 ms (0.0%) |
| `Unaccounted Stream Time` | 4.10 ms (0.0%) | 5.15 ms (0.0%) | 72.70 ms (0.4%) |

---

## 3. Data-Driven Next Priorities (v0.4.0 Milestone 2+)

1. **Deprioritized (proven near-zero impact on single-GPU)**: Single-GPU Partial CUDA Graphs (`CPU/Sync Gap = 0.0%`), Spark Route/Top-K (`0.2%`), single-GPU Reblock Host Cache (`0.0%`), and 4-block async Weight Streaming (`0.0%`).
2. **High-ROI Dual-GPU (Windows no-P2P / 2× T4)**:
   - `host_exchange` + MLP Residual Gate kernel fusion (eliminates one full 205 MiB BF16 read/write round-trip per block on all 50 layers).
   - Uniform-chunk (e.g. 1536-row) FC2 / OutProj compute-communication overlap.
3. **High-ROI Single & Dual-GPU**:
   - Inspect SM75 `Dense Attention` (`16.2 s/step` on warmup steps) & `MLP` (`42–45%` of Spark steps, `SwiGLU Quant` currently `OFF (SM75)`, `:branch` LoRA disabling `quant_norm` & `swiglu_quant`).
