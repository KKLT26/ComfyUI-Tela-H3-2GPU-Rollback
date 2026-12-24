# v0.4.1 Milestone 2.4: Full 4-Linear LoRA Profiler Split + SM75 `:branch` LoRA Turbo + Opt-In SwiGLU Fusions

> Branch: `feat/v0.4.1-m24-lora` (branched from `feat/v0.4.0-perf` @ `11c62a0`; `main` stays on stable `v0.1.1` @ `151e660`; `feat/v0.3.0` stays on `v0.3.0-beta.1` @ `2ad727c`; `feat/v0.4.0-perf` stays on `v0.4.0-beta.1` @ `11c62a0`).

---

## 1. Executive Summary & Architectural Discovery

Profiling the official MiniMax H3 8-step Turbo LoRA (`minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` in `:branch` BF16 mode) with the new 4-linear LoRA profiler revealed why `:branch` LoRA was heavier than previously estimated:

| Projection | LoRA Rank (`R`) | Weight Shapes (`A` / `B`) | Baseline Cost (`73f`, Spark Step) | Share of Spark Step (`10.75 s`) |
|---|---:|---|---:|---:|
| **`QKV LoRA Branch`** | **384** | `[384, 5376]` / `[21504, 384]` | **1,011.2 ms** | **9.4%** |
| **`MLP FC1 LoRA Branch`** | **128** | `[128, 5376]` / `[28672, 128]` | **643.0 ms** | **6.0%** |
| **`MLP FC2 LoRA Branch`** | **128** | `[128, 14336]` / `[5376, 128]` | **465.9 ms** | **4.3%** |
| **`OutProj LoRA Branch`** | **128** | `[128, 7168]` / `[5376, 128]` | **237.7 ms** | **2.2%** |
| **`>> Total LoRA (sum)`** | — | 208 factor pairs | **2,357.8 ms** | **21.9%** |

Previously, `QKV LoRA` and `OutProj LoRA` were hidden inside `QKV GEMM` and `Out Projection` spans (`MLP FC1/FC2` only exposed half of the total `:branch` LoRA cost).

### Default Policy (Locked for v0.4.1 M2.4)

| Feature | Env Variable | Default | Rationale |
|---|---|---|---|
| **SM75 `:branch` LoRA Turbo** (`branch.cu`) | `TELA_SM75_LORA_OPT=auto\|on\|off` | **`auto` (ON on `< sm_80`)** | Cuts total `:branch` LoRA time by **-24.0% to -24.4%** (`QKV -32%..-33%`, `OutProj -25%..-27%`, `FC1 -23%..-25%`), cuts full DiT by **-3.4% to -3.6%**, **0 MiB extra VRAM**, and **100% bit-exact A/V parity (`PSNR = inf dB`, Audio `max_abs = 0`)**. |
| **INT8 Branch SwiGLU Fusion** (`mlp.cpp` / `branch.cu` / `int8_sm75.cu`) | `TELA_INT8_BRANCH_SWIGLU_FUSE=off\|up_swiglu\|fc1_swiglu` | **`off`** | `up_swiglu` adds another `~-0.9%` DiT (`Act Quant -53.6%`, `FC2 LoRA -40.5%`), but materializing BF16 `act_buf` introduces rounding drift over 8 Spark steps (`PSNR 22.73 dB`) and can add `+112 MiB` scratch when MLP is the arena peak. Kept opt-in so default mode stays 100% bit-exact with zero VRAM regression. |

---

## 2. What Was Implemented in M2.4

### M2.4-P0: Full 4-Linear `:branch` LoRA Profiler Split (`h3_profiler.{h,cpp}`, `nn/linear.{h,cpp}`, `models/h3/{qkv.h,dit.cpp}`, `nn/mlp.cpp`)
- Added dedicated `Op::qkv_lora` (`QKV LoRA Branch`) and `Op::out_proj_lora` (`OutProj LoRA Branch`) spans plus Layer 2 summary row `>> Total LoRA (sum)`.
- Raised `k_max_events_per_rank` from `16,384` to `32,768` so `129f` (`450` chunked calls/step × 4 LoRA linears) never overflows the event pool (`0` warnings, `0` dropped spans, `Accounted Ops = 99.9%–100.0%`).
- Introduced `LinearProfKind::{none, qkv, out_proj, fc2}` with an RAII `MainSpanGuard` so main GEMM timing stops cleanly before `:branch` LoRA runs — **zero double-counting** across single-GPU and `--tp-emulate 2`.

### M2.4-P1: SM75 `int8_sm75::multiply_swiglu` Multi-Branch Fusion (`int8_sm75.{h,cu}`, `int8.cu`, `linear.h`, `mlp.cpp`) — Opt-In (`fc1_swiglu`)
- Implemented fused `SwiGLUBranch*` (`1..4` branches) epilogue directly inside SM75 `int8_sm75::multiply_swiglu`, keeping pure `int32_t acc[2][8][4]` with zero-cost bit-casts (`__float_as_int`/`__int_as_float`) to achieve **0 bytes `ptxas` local stack spill**.
- Unit-tested via `p2p-bench --test-int8-swiglu-branch`: **7/7 numerical cases PASS** (`M=1001/300`, `R=8..128`, `1..4` branches, bias/no-bias, `rel_l2 <= 3.3e-5`, `0` NaNs).
- Microbenchmark (`4096×28672×5376, R=64`): `plain = 11.62 ms | dual_swiglu(0br) = 9.25 ms | dual_swiglu(1br) = 12.00 ms`. On full H3 `R=128`, lowering occupancy to `DualMinBlks=1` added `+692 ms/step` to the 84-iter INT8 mainloop, cancelling external savings; preserved as opt-in `TELA_INT8_BRANCH_SWIGLU_FUSE=fc1_swiglu` (reduces peak MLP scratch by `-112 MiB`).

### M2.4-P2: SM75 `lora/branch.cu` Turbo Overhaul (Default ON, Bit-Exact) + Fused `lora_up_swiglu_kernel` (Opt-In `up_swiglu`)
1. **`lora_down_multi_kernel` (`TELA_SM75_LORA_OPT=auto|on`, SM75 only, 0 spills)**:
   - Forces `MaxN = 64` even when `R_tot > 64` (`R=128/384`), doubling CTA parallelism (`2×` grid tiles).
   - Single-buffered `16 KiB` SMEM + register prefetch (`px[2]`, `pa[kAIters]`) overlapping global loads & inline SwiGLU/GELU activation behind HMMA math, paired with `kernels::configure_smem<fn, true>(0)` (`64 KiB` Turing SMEM carveout → **3 blocks/SM** instead of 1 block/SM at default 32 KiB carveout).
   - Writes `mid` as **BF16-rounded clamped FP16** (`OutputF16=true`): preserves exact BF16 value quantization (`PSNR = inf dB`, Audio `max_abs = 0`) while eliminating `168×–224×` redundant software BF16→FP16 ALU conversions per element inside `lora_up`.
2. **`lora_up_epilogue_kernel` (`TELA_SM75_LORA_OPT=auto|on`, SM75 only, 0 spills)**:
   - Pure-CUDA 8-way L2 CTA swizzle (`SwizzleN=8`, zero CUTLASS header dependency) eliminating `lora_B` L2 thrashing across `M`-tiles.
   - Reads pre-converted FP16 `mid` via `__ldg` + register-prefetched double-buffered SMEM (`pm[2]`, `pu[2]` overlapped across `ks=0,1` HMMA) + `64 KiB` Turing SMEM carveout (**2 blocks/SM**).
   - When `TELA_SM75_LORA_OPT=off` (or on `sm_80+`), template parameters `<..., Sm75Opt=false>` / `<..., Sm75Pipe=false, SwizzleN=0>` dispatch the exact upstream kernels unchanged.
3. **`lora_up_swiglu_kernel` (`TELA_INT8_BRANCH_SWIGLU_FUSE=up_swiglu`, opt-in, SM75 + SM80+, 0 spills)**:
   - Dual `128×64` gate+up LoRA Up fused with `fc1_out` read and SwiGLU activation, writing compact `act_buf [M, H]`. Eliminates full `fc1_out` write-back, cuts `MLP Act Quant` by **-53.6%** and `MLP FC2 LoRA` by **-40.5%**.

---

## 3. RTX 2080 Ti (`sm_75`) Verification & Benchmarks

All benchmarks ran on **NVIDIA GeForce RTX 2080 Ti (`sm_75`, 21.8 GiB, Windows WDDM)** against the untouched released **`v0.4.0-beta.1` `tela.exe` binary**, using official 8-step Turbo LoRA (`minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:0.75:branch`), `1184×672`, `--spark on`, `--audio generate`, `--qkv-chunk 4096 --vram-budget 19gb`, `--seed 42`, cached prompt (`encode = 0.0 s`).

### 3.1 Final Post-Default-Lock Verification (`73f`, 2-Step Profiled, Untouched `v0.4.0-beta.1` vs Final `tela.exe` Default vs `lora_opt=off`)

| Metric (`rows=17,371, heads=56`) | `F0`: Untouched `v0.4.0-beta.1` | `F2`: Final `tela.exe` (`TELA_SM75_LORA_OPT=off`) | **`F1`: Final `tela.exe` Default (0 env vars)** | `F1` vs `F2` / `F0` |
|---|---:|---:|---:|---:|
| **Step 1 (Dense) GPU Stream** | 13,757.9 ms | 13,729.4 ms | **13,332.8 ms** | **-425.1 ms (-3.1%)** |
| **Step 2 (Spark) GPU Stream** | 10,747.1 ms | 10,756.6 ms | **10,349.0 ms** | **-398.1 ms (-3.7%)** |
| `QKV LoRA Branch` (Step 1 / 2) | *(inside QKV)* | 1,014.9 / 1,011.2 ms | **677.7 / 685.8 ms** | **-33.2% / -32.2%** |
| `OutProj LoRA Branch` (Step 1 / 2) | *(inside OutProj)* | 238.8 / 237.7 ms | **174.4 / 179.3 ms** | **-27.0% / -24.6%** |
| `MLP FC1 LoRA Branch` (Step 1 / 2) | 632.7 / 633.7 ms | 652.3 / 643.0 ms | **489.4 / 496.3 ms** | **-25.0% / -22.8%** |
| `MLP FC2 LoRA Branch` (Step 1 / 2) | 455.3 / 467.7 ms | 447.7 / 465.9 ms | **438.9 / 431.0 ms** | **-2.0% / -7.5%** |
| **`>> Total LoRA (sum)` (Step 1 / 2)** | *(unsplit)* | **2,353.6 / 2,357.8 ms** | **1,780.4 / 1,792.5 ms** | **-24.4% / -24.0%** |
| Unchanged Anchor `MLP FC1` (Step 1 / 2) | 2,231.4 / 2,251.1 ms | 2,230.6 / 2,252.6 ms | 2,258.4 / 2,267.4 ms | *(+1.0% hotter clock)* |
| **Video Parity vs `F0`** (`ffmpeg PSNR`) | Ref | **`inf dB` (Y/U/V all `inf`)** ✅ | **`inf dB` (Y/U/V all `inf`)** ✅ | **Bit-exact** |
| **Audio Parity vs `F0`** (`194,666` f32 PCM) | Ref | **`max_abs=0, bit_exact=True`** ✅ | **`max_abs=0, bit_exact=True`** ✅ | **Bit-exact** |

- `F2` (`TELA_SM75_LORA_OPT=off`) matches untouched `v0.4.0-beta.1` (`F0`) within `< 0.2%`, confirming the kill-switch cleanly reverts to upstream kernels.
- `F1` (default, zero env vars) achieved **-24.0% to -24.4% total LoRA latency** and **-3.1% / -3.7% whole-step latency** even while running slightly warmer (`MLP FC1` anchor `+1.0%`).

### 3.2 Full 8-Step `73f` Render (Profiler OFF, Identical `40/50` Residency & `branch_mib=1512 MiB`)

| Configuration (`1184×672, 73f, 8 steps, Audio ON`) | DiT Time | vs `v0.4.0-beta.1` | Total Render | Video PSNR (`73f`) | Audio PCM |
|---|---:|---:|---:|---|---|
| **Untouched `v0.4.0-beta.1`** | 92.8 s | Ref | 116.7 s | Ref | Ref |
| **M2.4 Default (`B_bitexact`: `lora_opt=on, fuse=off`)** | **89.5 s** | **-3.3 s (-3.56%)** | **113.5 s (-3.2 s)** | **`inf dB`** ✅ | **`max_abs=0, bit_exact=True`** ✅ |

*(Note: the `-3.3 s` full 8-step DiT saving matches the 2-step profiled extrapolation `2 × (-0.425 s) + 6 × (-0.398 s) = -3.24 s` within `0.06 s`.)*

### 3.3 Hot-Equilibrium `129f` (`rows=33,137`, `~65°C` Back-to-Back, `37/50` Residency)

> **Thermal & VRAM-Plan Caveat (Important)**: On RTX 2080 Ti (air-cooled WDDM), a cold start (~54°C after an idle or long disk-load pause) boosts clocks ~4% higher than hot steady-state (~65°C), and WDDM free-VRAM jitter can flip `branch_stream` between `on` (`branch_mib=1404 MiB`) and `off` (`branch_mib=1872 MiB`). The table below compares **back-to-back hot runs** anchored by identical unchanged `MLP FC1` timing (~4,400 ms).

| Run (`1184×672, 129f, 2 steps, Profiled`) | `branch_mib` | Step 1 (Dense) | Step 2 (Spark) | 2-Step DiT | `QKV + LoRA` (S1/S2) | `MLP FC1 LoRA` (S1/S2) | `Act Quant` (S1/S2) | `MLP FC2 LoRA` (S1/S2) | Unchanged `MLP FC1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W_old2` (`v0.4.0-beta.1`, hot)** | 1404 MiB | 35,285 ms | 23,181 ms | 58.7 s | 5,502 / 5,498 ms | 1,257 / 1,254 ms | 327 / 323 ms | 885 / 872 ms | 4,395 / 4,393 ms |
| **`W_B1` (M2.4 Default, hot)** | 1404 MiB | **33,846 ms (-4.1%)** | **22,565 ms (-2.7%)** | **56.7 s (-3.4%)** | **4,884 / 5,038 ms (-11.2% / -8.4%)** | **981 / 993 ms (-22.0% / -20.8%)** | 325 / 321 ms | **831 / 848 ms (-6.2% / -2.8%)** | 4,421 / 4,465 ms |
| **`W_C1` (Opt-In `up_swiglu`, hot)** | 1872 MiB | **33,530 ms (-5.0%)** | **22,392 ms (-3.4%)** | **56.2 s (-4.3%)** | **4,836 / 5,017 ms** | 1,207 / 1,239 ms *(fused SwiGLU)* | **151 / 150 ms (-53.6%)** | **516 / 529 ms (-40.5%)** | 4,390 / 4,517 ms |

### 3.4 Full 8-Step `129f` A/V Parity & Determinism (`376,000` Audio Samples, 129 Video Frames)

| Comparison | Video Parity (`ffmpeg PSNR`, 129f) | Audio Parity (`376,000` f32 PCM) |
|---|---|---|
| `v0.4.0-beta.1` vs **M2.4 Default (`B_bitexact`)** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs = 0, rmse = 0, bit_exact = True`** ✅ |
| `v0.4.0-beta.1` vs **Opt-In `up_swiglu` (`C_m24`)** | `PSNR = 22.73 dB` *(8-step Spark Top-K micro-drift from BF16 `act_buf` quantization)* | `max_abs = 0.0518, rmse = 0.00468` |
| `C_m24` vs `C_m24_rep` (self-determinism) | **`PSNR = inf dB`** ✅ | **`max_abs = 0, bit_exact = True`** ✅ |

### 3.5 Unit Tests, Regression Stress & Dual-GPU `--tp-emulate 2` Telemetry

- **`p2p-bench --test-int8-swiglu-branch`**: **7/7 PASS** (`M=1001 & 300`, `R=8..128`, `1..4` branches, `rel_l2 <= 3.3e-5`, `0` NaNs).
- **`p2p-bench --test-fc2-overlap --emulate --rows 1001 --chunk-mb 1 --iters 20`**: **4/4 PASS** (`seq/thr × row_mod/ranges_gap`, `bit_mismatch=0`, `peer_mismatch=0`, `stress_fail=(0,0)/20`, `abort_recover=PASS`).
- **Dual-GPU `--tp-emulate 2` (`73f`, 2 steps, `host_exchange`, `:branch`, Profiler ON)**:
  - All 4 LoRA branches (`QKV`, `OutProj`, `FC1`, `FC2`) + `>> Total LoRA (sum)` reported cleanly per step with **0 CUDA errors, 0 event overflows, 0 warnings** (`GPU 0 Step = 16,715.8 ms | GPU 1 Step = 16,717.9 ms`).
- **Patch & Binary Hygiene**:
  - `tela.exe` (`186.75 MB`), `tela.dll` (`185.58 MB`), `p2p-bench.exe` (`33.87 MB`), and `tela-patch/tela_2gpu_tp_eval.patch` (**48 files changed**, `8,054 insertions, 356 deletions`): **0 privacy leaks**, clean PE imports, `git apply --check` & `git apply` pass cleanly on pristine upstream `3fe81c80`, all 5 ComfyUI Bridge `.py` files pass `py_compile`.

---

## 4. Runtime Configuration Reference

```powershell
# Default (recommended): SM75 :branch LoRA Turbo ON (bit-exact, 0 extra VRAM), SwiGLU fusion OFF
# No environment variables needed.

# Revert SM75 :branch LoRA kernels to exact upstream behavior (for A/B debugging):
$env:TELA_SM75_LORA_OPT = "off"

# Opt-in experimental FC1 LoRA-Up + SwiGLU fusion (extra ~-0.9% DiT; non-bit-exact over 8 Spark steps):
$env:TELA_INT8_BRANCH_SWIGLU_FUSE = "up_swiglu"

# Opt-in experimental SM75 INT8 dual_swiglu + multi-branch epilogue (saves ~112 MiB MLP scratch; slower at R=128):
$env:TELA_INT8_BRANCH_SWIGLU_FUSE = "fc1_swiglu"

# Enable 4-layer H3 Profiler with independent 4-linear LoRA breakdown:
$env:TELA_H3_PROFILE = "1"
```
