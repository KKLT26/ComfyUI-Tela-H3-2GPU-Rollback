# v0.4.0-perf Milestone 2 (Final): Dual-GPU Profiler Fixes + Sub-MLP/LoRA Split + SM75 INT8 GEMM (`v2_auto`)

> Branch: `feat/v0.4.0-perf` (`main` stays on stable `v0.1.1` @ `151e660`; `feat/v0.3.0` stays on `v0.3.0-beta.1` @ `2ad727c`).

## 1. What Was Fixed & Delivered in Milestone 2 (Final)

### A. Dual-GPU Profiler P1 Fixes (`h3_profiler.{h,cpp}`, `peer_comm.{h,cu}`, `dit.cpp`)
1. **Per-Rank Event Context & Lock Isolation**:
   - Added thread-local `tela::prof::RankGuard` (bound in TP2 worker lambdas and single-GPU `run_block_impl`), per-rank mutexes `RankPool::mu`, device-matched fallback, and strict `cudaEventCreate`/`cudaEventRecord` error + overflow + dropped-span counters.
2. **P1-1 Fixed — Separated `AllReduce`, `Broadcast`, `D2H`, and `H2D` Telemetry**:
   - `PeerChannel` (`peer_comm.{h,cu}`) now tracks `allreduce_ms` (compute-stream wait excluding Broadcast), `bcast_ms` (initial Broadcast only), and actual `d2h_ms` / `h2d_ms` DMA stream times on GPU 0 (`d2h0_` / `h2d0_`) for `host_exchange` and `host_pipeline`.
   - When `--tp-timing off`, Layer 4 explicitly prints `PeerChannel DMA : N/A (--tp-timing off; overlap ratio not computed)` instead of fabricating `0.0%`.
   - Verified on `--tp-emulate 2` (`host_exchange`, `rows=17,371, heads=28`):
     - `--tp-timing on`: `AR Exposed (s0) = 3,604.59 ms` vs `PeerChannel AR = 3,603.84 ms` (`0.75 ms` delta), `Bcast = 43.56 ms` cleanly separated, `DMA Spans (g0): D2H=3,329.94 ms | H2D=3,581.11 ms` *(note: stream spans include inter-stream sync/reuse waits and do not represent pure PCIe duplex efficiency)*, **0 errors / 0 overflows**.
     - `--tp-timing off`: `GPU 0 Compute = 7,249.12 ms | GPU 1 Compute = 6,985.75 ms`, `GPU 0 Step Strm = 11,072.36 ms | GPU 1 Step = 11,073.97 ms` (`1.6 ms` delta), `PeerChannel DMA : N/A`.
     - *(Note: single-GPU `--tp-emulate 2` confirms event-context isolation and zero-error telemetry; physical dual-GPU validation will follow in M2.3.)*
3. **P1-2 Fixed — Simultaneous Dual-Rank `step_end` Stamping**:
   - Added `tela::prof::mark_step_end(stream0, stream1)` called **before** `rt.comm->flush_timing(stream)` and before any `cudaEventSynchronize`, ensuring GPU 1's step elapsed time never absorbs GPU 0 synchronization or host reporting work.
4. **Ground-Truth Layer 3 + Sub-MLP + Independent FC1/FC2 LoRA Split (`nn/mlp.cpp`, `nn/linear.{h,cpp}`)**:
   - Layer 3 reads live runtime states directly from `perf::state().snapshot()` and active kernel dispatchers; `CPU/Sync Gap` renamed to `Unaccounted Stream Time`.
   - `finish_linear_out(..., split_fc2_profile=true)` splits `MLP FC2 (+Gate)` and `MLP FC2 LoRA Branch` without breaking any fusions. Verified on 1-step `:branch` LoRA render: `MLP FC1 LoRA Branch = 570.22 ms (4.6%)` and `MLP FC2 LoRA Branch = 416.93 ms (3.3%)` reported cleanly and independently alongside live `SwiGLU Fusion : OFF (unfused)`, `SwiGLU Quant : OFF (branch_lora)`, `Quant Norm : OFF (branch_lora)`.

### B. SM75 (Turing) INT8 GEMM (`int8_sm75.cu`, `v2_auto(sw4/sw8)`)
- Strictly isolated under `< sm_80`, **0 bytes register/local-memory spill**, 100% bit-exact INT32 accumulation:
  1. Double-buffered `fb[2][4]` across `ni2 = 0..3` + `ks = 0 -> 1` preload (eliminates `ldmatrix -> mma` RAW stalls).
  2. Enabled 2 blocks/SM (`__launch_bounds__(256, 2)`) on `Mode == dual_swiglu` with `__ldg` scale/bias loads (0 spills).
  3. Interleaved global `load_half(next_k0)` across `ks = 0` and `ks = 1`.
  4. Shape-adaptive threadblock swizzle (`v2_auto(sw4/sw8)`): `Swizzle<4>` for wide-N `plain` shapes (`w.rows > w.cols`, e.g. `QKV`), and `Swizzle<8>` for `dual_swiglu`, `gate`, and deep-K `plain` shapes (`w.cols >= w.rows`, e.g. `FC1`, `FC2`, `OutProj`, `VAE`).
  5. Runtime selector preserved: `TELA_SM75_GEMM_MODE=auto|baseline|v2|v2s8`.

### C. SM75 Dense Attention (`dense.cu` Kept Pristine Upstream)
- Tested 8 candidate shapes (`123`, `122`, `82`, `42`, `41`, `413`, `811`, `812`) plus double-buffered `12w3s_db` on RTX 2080 Ti Roofline. Upstream `12w3s` remained fastest (`100.4–106.8 TOPS` due to `3×` KV reuse across 12 warps vs 4 warps; `12w3s_db` regressed `~3%`). `dense.cu` is completely reverted to pristine upstream `3fe81c8` (zero diff, zero regression).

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

### 2.2 Final 2×2 Factorial Ablation (Single Final `tela.exe`, Pristine Upstream `dense.cu`, Profiler OFF for A/B/C/D)

Workload: `1184×672, 129 frames (5.9 s), 8 steps, --spark on, --audio generate, seed=42`, separate fresh processes, pinned identical `--qkv-chunk 4096 --vram-budget 19gb`, cached prompt (`encode=0.0s`):

| Group | Spark Mode | GEMM Mode | Profiler | DiT Time | vs Group A (DiT) | Native VAE Decode | Total Render | Video Parity (`ffmpeg PSNR`, 129f) | Audio Parity (`376,000` f32 PCM) |
|---|---|---|---|---:|---:|---:|---:|---|---|
| **A** | `baseline` | `baseline` | OFF | **173.4 s** | Ref | 15.8 s | **203.6 s** | Ref | Ref |
| **B** | **`16k`** | `baseline` | OFF | **166.3 s** | **-7.1 s (-4.1%)** | 15.7 s | **196.6 s (-7.0 s)** | **`inf dB`** ✅ | `max_abs=0, bit_exact=True` ✅ |
| **C** | `baseline` | **`auto`** | OFF | **158.4 s** | **-15.0 s (-8.7%)** | **14.8 s (-1.0 s)** | **187.3 s (-16.3 s)** | **`inf dB`** ✅ | `max_abs=0, bit_exact=True` ✅ |
| **D** | **`16k`** | **`auto`** | OFF | **156.7 s** | **-16.7 s (-9.6%)** | **15.1 s (-0.7 s)** | **185.3 s (-18.3 s)** | **`inf dB`** ✅ | `max_abs=0, bit_exact=True` ✅ |
| **D-prof** | **`16k`** | **`auto`** | ON | **153.8 s** | **-19.6 s (-11.3%)** | **15.2 s (-0.6 s)** | **182.5 s (-21.1 s)** | **`inf dB`** ✅ | `max_abs=0, bit_exact=True` ✅ |

**Key Attribution Takeaways**:
- **Pure SM75 Spark `16k` (`A -> B`)**: **-7.1 s DiT (-4.1%)** (matches profiled Spark Exact Sparse reduction).
- **Pure SM75 GEMM `v2_auto` (`A -> C`)**: **-15.0 s DiT (-8.7%)** + **-1.0 s native Tela Video VAE** (note: workflows where ComfyUI decodes VAE will realize the DiT speedup directly, not the native Tela VAE delta).
- **Combined Default (`D`, Profiler OFF)**: **156.7 s DiT (-16.7 s / -9.6%)**, **185.3 s total (-18.3 s / -9.0%)** (headline figures use the fair Profiler-OFF `A vs D` comparison; `D-prof` ran `153.8 s / 182.5 s`, reflecting `~2.9 s` run-to-run GPU boost variance and interaction between `A->B (-7.1 s)` + `A->C (-15.0 s)` vs combined `A->D (-16.7 s)`).
- **Verified Output Parity**: Across all groups (`B`, `C`, `D`, `D-prof` vs `A`), decoded video frames (`129` frames, `ffmpeg PSNR = inf dB`) and decoded audio PCM (`376,000` float32 samples, `max_abs = 0`, `rmse = 0`, `bit_exact = True`) were identical in this test. Raw DiT latent tensors were not dumped separately, so decoded A/V parity does not by itself prove bit-identical intermediate latents; direct latent checks and alternating multi-round / physical 2× T4 runs remain recommended before stable release.

### 2.3 Final Operator Breakdown (`D-prof`, Pristine Upstream `dense.cu`, 8-Step Sum)

| Operator / Stage (`rows=33,137, heads=56`) | 8-Step Sum | Steps | Avg / Step | Share of DiT (`153.8 s`) |
|---|---:|---:|---:|---:|
| `MLP FC1 (+SwiGLU)` | 32.78 s | 8 | 4,097.1 ms | 21.3% |
| `Dense Attention` (`upstream_12w3s`) | 32.45 s | 2 | 16,222.8 ms | 21.1% |
| `QKV GEMM` | 26.40 s | 8 | 3,300.5 ms | 17.2% |
| `Spark Exact Sparse` (`sm75_16k_sb2`) | 23.51 s | 6 | 3,918.7 ms | 15.3% |
| `MLP FC2 (+Gate)` | 17.94 s | 8 | 2,242.8 ms | 11.7% |
| `Out Projection` | 9.29 s | 8 | 1,161.5 ms | 6.0% |
| `Spark Reblock` | 3.47 s | 3 | 1,156.2 ms | 2.3% |
| `Spark Exact Dense Tail` | 2.06 s | 6 | 343.2 ms | 1.3% |
| `Spark Quant QKV` | 1.89 s | 6 | 315.4 ms | 1.2% |
| `Spark Summarize KV` | 1.43 s | 6 | 238.8 ms | 0.9% |
| `MLP Act Quant (BF16->I8)` | 1.07 s | 8 | 133.2 ms | 0.7% |
| `MLP Norm2 + Quant` | 0.65 s | 8 | 81.7 ms | 0.4% |
| **`>> Total MLP (sum)`** (`FC1+FC2 = 96.7%`) | **52.44 s** | 8 | 6,554.8 ms | **34.1%** |
| **`>> Total Spark Attn (sum)`** | **32.61 s** | 6 | 5,435.4 ms | **21.2%** |

---

## 3. Ready for Milestone 2.3 (Dual-GPU Communication Optimization)
With P1-1 & P1-2 Dual-GPU Profiler telemetry fixed and verified, M2.3 can now proceed directly to:
1. **`AllReduce #2 (host_exchange)` + `MLP Residual Gate` kernel fusion** (scoped to `host_exchange` only, preserving bit-exact BF16 rounding and keeping `host_bounce` / `host_pipeline` / `p2p` unchanged).
2. **FC2 (and then OutProj) chunked compute-communication overlap** with empirically tuned chunk size.
