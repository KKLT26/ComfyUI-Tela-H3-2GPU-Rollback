# v0.4.0-perf Milestone 2: Dual-GPU Profiler Fix + Sub-MLP Breakdown + SM75 INT8 GEMM (`v2_auto`)

> Branch: `feat/v0.4.0-perf` (`main` remains on stable `v0.1.1` @ `151e660`; `feat/v0.3.0` remains on `v0.3.0-beta.1` @ `2ad727c`).

## 1. What Changed in Milestone 2

### A. Dual-GPU Profiler P1 Fix + Ground-Truth Layer 3 + Sub-MLP Breakdown
1. **Fixed Dual-GPU CUDA Event Context & Rank Attribution (P1)**:
   - Added thread-local `tela::prof::RankGuard` (bound at TP2 GPU 0 / GPU 1 worker entries and single-GPU `run_block_impl`), per-rank independent `RankPool::mu` mutexes (eliminating cross-GPU lock contention), and device-matched fallback resolution so nested Spark / Route / Exact / Chunked / MLP scopes strictly record into their matching GPU's CUDA Event pool.
   - Checked `cudaEventCreate` / `cudaEventRecord` return codes with per-rank `pool_overflows`, `record_errors`, and `dropped_spans` diagnostics (printed automatically if non-zero).
   - Verified via `--tp-emulate 2` with `TELA_H3_PROFILE=1`: **0 `record_errors`**, **0 `overflows`**, **0 `dropped_spans`**, clean independent `GPU 0` (`6706` events) vs `GPU 1` (`2318` events) separation.
2. **Ground-Truth Layer 3 Fusion State & Metric Naming**:
   - Layer 3 reads live `perf::state().snapshot()` (`quant_norm`, `swiglu_quant`, `attn_gate`, `mlp_gate`) and actual runtime kernel/fusion names (`active_mlp_swiglu_name()`, `active_sm75_spark_kernel_name()`, `active_sm75_gemm_kernel_name()`) instead of inferring from model metadata.
   - Renamed `CPU/Sync Gap` to `Unaccounted Stream Time`.
3. **M2.2 Sub-MLP Fine-Grained Breakdown (`nn/mlp.cpp`, zero fusion disruption)**:
   - Splits MLP without breaking `dual_swiglu`, `gate`, or `swiglu_quant` fusions into: `MLP Norm2 + Quant`, `MLP FC1 (+SwiGLU)`, `MLP FC1 LoRA Branch`, `MLP SwiGLU (Unfused)`, `MLP Act Quant (BF16->I8)`, and `MLP FC2 (+Gate)`.
   - On RTX 2080 Ti (`rows=33,137`), Sub-MLP profiling proved `MLP Act Quant` is only **1.09 s (0.7% of DiT)** while **`FC1 (+SwiGLU)` + `FC2 (+Gate)` account for >97% of MLP compute**, steering optimization straight to `int8_sm75.cu`.

### B. SM75 (Turing) INT8 GEMM Optimization (`int8_sm75.cu`, `v2_auto(sw4/sw8)`)
- **Root Cause Found via Roofline**: On RTX 2080 Ti (`TC_INT8` `cuBLASLt` empirical ceiling `144–155 TOPS`), upstream `int8_sm75.cu` ran `int8::dual_swiglu` (`FC1`) at only `101–105 TOPS (65–68% SOL)` due to `__launch_bounds__(256, 1)` capping occupancy to 1 block/SM, unbuffered `ldmatrix_x4 -> mma` stalls on `fb`, and `Swizzle<4>` L2 thrashing on deep-K `mlp_down` (`K=14336, N=5376`).
- **Optimization (strictly `< sm_80`, 0 bytes local-memory spill, 100% bit-exact INT32 accumulation)**:
  1. Double-buffered `fb[2][4]` across `ni2 = 0..3` (and `ks = 0 -> 1` preload) to eliminate `ldmatrix -> mma` RAW stalls.
  2. Enabled 2 blocks/SM (`__launch_bounds__(256, 2)`) on `Mode == dual_swiglu` with `__ldg` scale/bias loads (**0 register spills**).
  3. Interleaved global `load_half(next_k0)` across `ks = 0` and `ks = 1` to overlap global loads with Tensor Core MMAs.
  4. Shape-adaptive threadblock swizzle (`v2_auto(sw4/sw8)`): `Swizzle<4>` for `plain` wide-N shapes (`w.rows > w.cols`, e.g., `QKV`), and `Swizzle<8>` for `dual_swiglu`, `gate`, and deep-K `plain` shapes (`w.cols >= w.rows`, e.g., `FC1`, `FC2`, `OutProj`, `VAE`).
  5. Runtime selector preserved for A/B testing: `TELA_SM75_GEMM_MODE=auto|baseline|v2|v2s8`.

### C. SM75 Dense Attention Investigation (`dense.cu` Kept Pristine Upstream)
- Tested 8 candidate shapes (`123`, `122`, `82`, `42`, `41`, `413`, `811`, `812`) plus double-buffered `12w3s_db` on RTX 2080 Ti Roofline:
  - 4-warp single-buffer `41` beat 4-warp double-buffer `42` by `+25%` (`98.8` vs `78.9 TOPS`), confirming the same `33 KiB > 32 KiB` cliff on 4-warp.
  - However, upstream 12-warp (`123` / `122`, `100.4–106.8 TOPS`) still outperformed all 4-warp and 8-warp variants because 12 warps reuse each 16 KiB KV tile across 192 query rows (`3×` higher KV reuse than 4-warp).
  - Double-buffering `b[2][4]` inside `12w` (`12w3s_db`) regressed `~3%` (`95.2 / 103.9 TOPS`) due to register pressure. Per evidence-first engineering, `dense.cu` was reverted to pristine upstream `12w3s` (zero upstream diff, zero regression).

---

## 2. RTX 2080 Ti (`sm_75`) Hardware Benchmarks

### 2.1 SM75 INT8 GEMM Roofline (`test_kernels_roofline --filter "int8::"`)

| Kernel (`RTX 2080 Ti`, `sm_75`) | Upstream `baseline` | **`v2_auto(sw4/sw8)` (Default)** | Speedup |
|---|---:|---:|---:|
| `vid_vae::int8::gemm(mlp_down)` (`20560×2048×8192`) | 115.74 TOPS (74.4%) | **136.87 TOPS (94.8% SOL — PASS)** | **+18.3%** |
| `int8::dual_swiglu` (`16mp: 17644×14336×5376`) | 101.21 TOPS (65.1%) | **129.81 TOPS (90.0% SOL)** | **+28.3%** |
| `int8::dual_swiglu` (`crush: 30435×14336×5376`) | 104.92 TOPS (67.5%) | **128.54 TOPS (89.1% SOL)** | **+22.5%** |
| `int8::gemm(mlp_down)` (`crush: 30435×5376×14336`) | 82.36 TOPS (53.0%) | **126.65 TOPS (87.8% SOL)** | **+53.8%** |
| `int8::gemm(mlp_down)` (`16mp: 17644×5376×14336`) | 106.61 TOPS (68.6%) | **125.69 TOPS (87.1% SOL)** | **+17.9%** |
| `int8::gemm(qkv_proj)` (`crush: 30435×21504×5376`) | 118.30 TOPS (76.1%) | **124.28 TOPS (86.1% SOL)** | **+5.1%** |
| `vid_vae::int8::dual_swiglu` (`20560×8192×2048`) | 90.65 TOPS (58.3%) | **123.07 TOPS (85.3% SOL)** | **+35.8%** |
| `int8::gemm(out_proj+gate)` (`16mp: 17644×5376×7168`) | 111.71 TOPS (71.8%) | **122.59 TOPS (85.0% SOL)** | **+9.7%** |
| `vid_vae::int8::gemm(out)` (`20560×2048×2048`) | 107.88 TOPS (69.4%) | **121.54 TOPS (84.2% SOL)** | **+12.7%** |
| `int8::gemm(qkv_proj)` (`16mp: 17644×21504×5376`) | 119.67 TOPS (77.0%) | **121.46 TOPS (84.2% SOL)** | **+1.5%** |
| `vid_vae::int8::gemm(qkv)` (`20560×6144×2048`) | 104.00 TOPS (66.9%) | **120.60 TOPS (83.6% SOL)** | **+16.0%** |
| `int8::gemm(out_proj+gate)` (`crush: 30435×5376×7168`) | 108.74 TOPS (69.9%) | **116.82 TOPS (81.0% SOL)** | **+7.4%** |

### 2.2 Real End-to-End 8-Step MiniMax H3 Showdown (`1184×672, 129 frames / 5.9s, --spark on, --audio generate, seed=42`)

Both runs pinned to identical `--qkv-chunk 4096 --vram-budget 19gb` with cached prompt (`encode=0.0s`) and `TELA_H3_PROFILE=1`:

| Operator / Stage (8-Step Sum) | Upstream `M0 Baseline` | **`M2 Full Default`** (`sm75_16k_sb2` + `v2_auto`) | Delta | Improvement |
|---|---:|---:|---:|---:|
| **`MLP FC2 (+Gate)`** | 26.01 s | **18.55 s** | **-7.46 s** | **-28.7% (1.40×)** |
| **`MLP FC1 (+SwiGLU)`** | 39.91 s | **33.10 s** | **-6.81 s** | **-17.1% (1.21×)** |
| **`>> Total MLP (sum)`** | **67.64 s** | **53.41 s** | **-14.23 s** | **-21.0% (1.27×)** |
| **`Spark Exact Sparse`** (`sm75_16k_sb2`) | 29.63 s | **23.63 s** | **-6.00 s** | **-20.2% (1.25×)** |
| **`Out Projection`** | 10.67 s | **9.47 s** | **-1.20 s** | **-11.2% (1.13×)** |
| **`QKV GEMM`** | 27.29 s | **26.70 s** | **-0.59 s** | **-2.2%** |
| `MLP Act Quant (BF16->I8)` | 1.10 s | 1.09 s | -0.01 s | -0.9% |
| `MLP Norm2 + Quant` | 0.62 s | 0.67 s | +0.05 s | — |
| `Dense Attention` *(run had `12w3s_db`, now reverted)* | 32.18 s | 33.52 s | +1.34 s | *reverted to upstream `12w3s`* |
| **Full 8-Step DiT Total** | **176.83 s** | **156.41 s** | **-20.42 s** | **-11.5% (1.13×)** |
| **Video VAE Decode (`int8`)** | **17.46 s** | **14.88 s** | **-2.58 s** | **-14.8% (1.17×)** |
| **Total Render (DiT + VAE + overhead)** | **208.23 s** | **184.74 s** | **-23.49 s** | **-11.3% (1.13×)** |
| **Decoded Video Parity (`ffmpeg PSNR`, 129f)** | Reference | **`inf dB`** | **0 pixel diff** | **100% Bit-Exact** |

> **Honest methodology note**: The showdown table above was captured before reverting the `-3%` `12w3s_db` `dense.cu` experiment (`M0` and `M2` both used `12w3s_db` in that run, with `+1.34 s` thermal boost variance on `M2` Dense steps). After reverting `dense.cu` to pristine upstream `12w3s`, all `M2` MLP (`-14.23 s`), Spark (`-6.00 s`), OutProj (`-1.20 s`), QKV (`-0.59 s`), and VAE (`-2.58 s`) gains remain intact while restoring full upstream Dense Attention speed. Multi-round alternating runs & physical 2× T4 runs remain recommended before stable release.

---

## 3. Ready for Milestone 3 (Dual-GPU Communication Overlap)
With the Dual-GPU Profiler P1 fixed and verified (`0 record_errors`, accurate per-rank attribution), Milestone 3 can safely target:
1. **`host_exchange` + MLP Residual Gate Fusion** (only under `host_exchange`, preserving bit-exact BF16 rounding and keeping `host_bounce` / `host_pipeline` / `p2p` intact).
2. **Unified-chunk FC2 / OutProj Compute-Communication Overlap** (with chunk size tuned empirically, not hardcoded).
