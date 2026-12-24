# v0.5.0 M2.6 — Opt-in H3 INT8 FP32 LoRA Fold Precision Fix (`TELA_H3_INT8_FOLD_FP32=1`)

> **Status**: Implemented and verified locally on RTX 2080 Ti (SM75, CUDA unit tests + end-to-end persistent `tela serve` video/audio parity).
> **Default Policy**: **`TELA_H3_INT8_FOLD_FP32` remains OFF by default**, and the ComfyUI dual-GPU Bridge keeps `:branch` as the default LoRA mode until physical 2× T4 8-step multi-seed (`42 / 43 / 44`) quality and speed acceptance finishes.

---

## 1. Root Cause: BF16 Rounding Annihilation in Upstream `lora::fold`

In upstream Tela (`native/src/lora/fold.cu`), `apply_delta_kernel` accumulated LoRA updates into the already-FP32 dequantized weight buffer using triple BF16 rounding:

```cpp
w[i] = round_bf16(round_bf16(w[i]) + round_bf16(scale * delta[i]));
```

For MiniMax-H3 official 8-step Turbo LoRA (`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`, `QKV: rank=384, alpha=24.0`; `OutProj/FC1/FC2: rank=128, alpha=8.0`; `strength=0.75`):

- All four linear projections share `alpha / rank = 1/16`, giving effective scale `scale = 0.75 * (1 / 16) = 0.046875`.
- Typical elementwise LoRA update magnitude is `|scale * (B @ A)| ~ 2.6e-5`.
- Typical INT8-dequantized base weight magnitude is `|W| ~ 7.2e-2`, where one BF16 ULP is `~4.9e-4` (half-ULP `~2.4e-4`).
- Because `|scale * delta| << 0.5 * ULP_bf16(W)`, **~95%–98.8% of Turbo LoRA updates rounded deterministically to exact `0.0`** before `linear::quantize_weight(Format::int8, ...)` even ran (even though `quantize_weight` already uses deterministic unbiased stochastic rounding for INT8!).
- As a result, `:fold` on INT8 ConvRot checkpoints behaved nearly identically to no-LoRA on 2-step smoke tests (collapsed silhouette, `PSNR = 14.31 dB` vs `:branch`).

---

## 2. Opt-in Fix Design (Scoped & Backward-Compatible)

Upstream unit tests (`native/tests/lora_oracle.h`, `native/tests/l0/lora_fold_universal.cu`, `native/tests/l1/model_lora_fold.cu`) explicitly verify the legacy BF16-rounded behavior of `lora::fold()`. Therefore, the fix is strictly **opt-in and narrowly scoped**:

1. **New API (`native/src/lora/lora.h`, `native/src/lora/fold.cu`)**:
   - `lora::fold(...)` is **100% unchanged** (calls `fold_impl(..., /*fp32=*/false)`).
   - `lora::fold_int8_fp32(...)` enables `fmaf(scale, delta, w)` FP32 accumulation **only when every factor in the stack is a plain LoRA without DoRA** (`f.kind == AdapterKind::lora && f.dora_scale == nullptr`). Any DoRA, LoKr, LoHa, diff, or mixed stack falls back bit-for-bit to legacy BF16 folding.
2. **Scoped Gate & Observability (`native/src/models/h3/dit_weights.cpp`)**:
   - Controlled by process-level environment variable `TELA_H3_INT8_FOLD_FP32=1` (default OFF).
   - Active **only** in H3 DiT weight loading when `stored == Format::int8 && target == Format::int8`. BF16 Token Refiner, non-INT8 formats, and `:branch` are untouched.
   - Emits a single rank-0 observability log per load when active:
     ```text
     lora_fold h3_int8_fp32=ON (TELA_H3_INT8_FOLD_FP32=1; 200 INT8 block matrices eligible for FP32 LoRA accumulation)
     ```
3. **Regression Coverage**:
   - `native/tests/l0/lora_fold_universal.cu`: preserves all 24 upstream BF16 oracle cases untouched and adds 4 new FP32 cases (28 total): low-alpha Turbo-scale survival, odd unaligned `row_offset` slice isolation, DoRA bit-exact fallback, and mixed LoRA+LoHa bit-exact fallback.
   - `native/apps/bench/p2p_bench.cu`: adds `--test-fold-fp32` (also runnable on `-DTELA_TESTS=OFF` Windows/Kaggle builds), including real `quantize_weight(int8, seed)` / `dequantize_weight(int8)` post-quantization stochastic projection-gain validation across 8 deterministic layer keys.

---

## 3. Local RTX 2080 Ti (SM75) Verification Results

### 3.1 CUDA Kernel & Unit Regression Suite

| Suite | Command / Target | Result | Key Metrics |
|---|---|---|---|
| `p2p-bench` Fold FP32 | `p2p-bench.exe --test-fold-fp32` | **4/4 PASS** | `low_alpha_int8`: legacy `chg=0.00%`, `pre_gain=0.0037`, `post_gain=-0.0834`, `bit_err=0`; FP32 `chg=99.93%`, `pre_gain=1.0000`, `post_gain=1.0152`, `max_abs=2.24e-08`; `row_offset_odd`: `untouched_err=0`, `max_abs=0`; `dora_fallback` & `mixed_loha_fallback`: `bit_exact=yes` |
| Upstream L0 Fold Suite | `test_lora_fold_universal` (24 legacy + 4 FP32) | **28/28 PASS** | All 24 legacy BF16 oracle cases + 4 new FP32 cases pass with clean VRAM scope |
| M2.4 SwiGLU Regression | `p2p-bench.exe --test-int8-swiglu-branch` | **7/7 PASS** | Zero regression on fused INT8 SwiGLU + branch LoRA |
| Patch Apply & Privacy | `git apply --check` onto pristine upstream `3fe81c8` | **PASS** | 59 files changed, 0 privacy leaks in binaries/patch/scripts |

### 3.2 End-to-End Persistent `tela serve` Video + Audio Parity (RTX 2080 Ti, Emulated TP2/SP2)

Fixed settings: unfused INT8 ConvRot base checkpoint + official Turbo 8-step LoRA (`0.75:fold`), `1184×672`, `73 frames`, `2 steps`, `euler`, `cfg=1.0`, `Spark ON`, `--spark-reblock-reuse off`, `--audio generate`, `--qkv-chunk 4096`, `seed=42`, `--vram-budget 17gb` (single) / `9gb` per rank (emulated 2-rank).

| Group | Mode | `TELA_H3_INT8_FOLD_FP32` | Ready (s) | First DiT / VAE (s) | Warm DiT (s) | `/free` Restore (s) | MP4 SHA-256 (12) | Determinism (`first==warm==after_free`) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`S_off`** | Single | `0` (default) | `17.67` | `20.63` / `8.00` | — | — | `8fc76154381a` | Bit-exact match with unmodified `fa43374` |
| **`S_fp32`** | Single | `1` | `17.39` | `20.57` / `8.05` | — | — | `e46e2335b241` | Log confirmed `200 INT8 block matrices eligible` |
| **`D_fp32`** | SP2 Emulate | `1` | `108.22`* | `31.64` / `8.08` | `27.20` | `4.52` | `e46e2335b241` | **PASS** (`first==warm==after_free`) |
| **`B_fp32`** | TP2 Emulate | `1` | `52.27` | `28.42` / `7.82` | `27.21` | `2.78` | `dc7965a9c00d` | **PASS** (`first==warm==after_free`) |

*\*`D_fp32` encountered Windows WDDM `cudaHostRegister_fallback` / `weight_spill` under single-GPU 2-rank emulation.*

#### Video (73-frame FFmpeg PSNR) & Audio (PCM f32) Parity Matrix

> Note: `Audio Cos` below is uncentered waveform cosine similarity (`dot(x, y) / (||x|| * ||y||)`).

| Comparison | Video PSNR (avg dB) | Audio RMS (ref, cand) | Audio RMSE | Audio Cos | Audio Bit-Exact |
|---|---:|---|---:|---:|---|
| **`S_fp32` (Single) vs `D_fp32` (SP2)** | **`inf`** | `(0.0135, 0.0135)` | **`0.00000`** | **`1.0000`** | **`True`** |
| `Branch` vs `S_off` (Legacy Fold) | `14.31` | `(0.0136, 0.0131)` | `0.01610` | `0.2744` | `False` |
| `Branch` vs `S_fp32` (Single FP32) | **`19.49`** (`+5.17 dB`) | `(0.0136, 0.0135)` | `0.01258` | **`0.5686`** | `False` |
| `Branch` vs `D_fp32` (SP2 FP32) | **`19.49`** (`+5.17 dB`) | `(0.0136, 0.0135)` | `0.01258` | **`0.5686`** | `False` |
| `SP2 Branch` vs `B_fp32` (TP2 FP32) | **`20.12`** | `(0.0136, 0.0127)` | `0.01173` | **`0.6053`** | `False` |
| `TP2 Branch` vs `B_fp32` (TP2 FP32) | **`20.80`** | `(0.0136, 0.0127)` | `0.01112` | **`0.6435`** | `False` |

Visual frame inspection (`frames 0 / 36 / 72`) confirmed that `S_fp32`, `B_fp32`, and `D_fp32` all restore the sharp front-facing silver robot and neon Tokyo alley geometry matching the `:branch` reference, while `S_off` remains on the collapsed legacy silhouette. Note that pixel PSNR and audio waveform correlation reflect proximity to `:branch` on a 2-step unfused local smoke checkpoint and are **not** a substitute for 8-step multi-seed perceptual quality evaluation on the standard checkpoint.

### 3.3 Interleaved Cold-Start Diagnostic (`OFF_1 -> ON_1 -> OFF_2 -> ON_2`)

Single-GPU `tela render` (`512×512`, 17f, 1 step, `--audio none`, folds all 200 INT8 block matrices):

| Run | `TELA_H3_INT8_FOLD_FP32` | Wall (s) | Load/Restore (s) | DiT (s) | VAE (s) | GPU Clock | `cudaHostRegister` FB / Spill |
|---|---:|---:|---:|---:|---:|---:|---|
| `OFF_1` | `0` | `32.08` | `1.05` | `1.50` | `1.28` | `2040 MHz` | `False / False` |
| `ON_1` | `1` | **`21.93`** | `1.06` | `1.49` | `1.27` | `2040 MHz` | `False / False` |
| `OFF_2` | `0` | **`21.82`** | `1.03` | `1.52` | `1.24` | `2040 MHz` | `False / False` |
| `ON_2` | `1` | `120.98`* | `1.21` | `1.54` | `1.27` | `2040 MHz` | `False / False` |

- In the normal-sample runs (`ON_1 = 21.93s` vs `OFF_2 = 21.82s`; `S_fp32 = 17.39s` vs `S_off = 17.67s`), FP32 FMA folding did not show obvious extra compute overhead over legacy BF16 folding.
- However, two `ON` / two `OFF` samples are insufficient to claim zero overhead across all conditions, and the `ON_2 = 120.98s` (`ready in 115.4s`) outlier does not yet have a conclusively proven root cause (single-GPU 2-rank emulation also observed `cudaHostRegister_fallback` / `weight_spill` on `D_fp32`). Single-run timing anomalies are preserved here for transparency, and physical 2× T4 8-step multi-seed runs serve as the primary screening pass before any default-policy decision.

---

## 4. Next Step: Physical 2× T4 Multi-Seed 8-Step Verification Protocol

Run [`scripts/kaggle_fold_vs_branch_serve.py`](../scripts/kaggle_fold_vs_branch_serve.py) on Kaggle physical 2× Tesla T4 using the standard `minimax_h3_ref2va_pruned_int8_convrot.safetensors` checkpoint and locked `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` LoRA (`0.75`):

- **Stage 0**: Clean `3fe81c8` + verified unified `tela_2gpu_tp_eval.patch` (SHA-256 pinned), SM75 build of `tela-cli` + `p2p-bench`, and live T4 `p2p-bench --test-fold-fp32` self-test.
- **Stage 3**: 4-group persistent `tela serve` lifecycle (`A: TP2 :branch`, `B: TP2 :fold + FP32`, `C: SP2 :branch`, `D: SP2 :fold + FP32`), 8 steps, `--audio generate`, `--spark-reblock-reuse off`, `first` (seed 42) + `warm1/2/3` (seeds 42/43/44) + `POST /free` + `after_free` (seed 42), with 0.25s job polling and `[lora_fold]` assertion.
- **Stage 4**: Multi-seed (`42 / 43 / 44`) video PSNR + audio RMS/RMSE/correlation parity + three 4×3 visual contact sheets (`seed42`, `seed43`, `seed44`).
- **Stage 5**: Separate Profiler-ON diagnostic pass for Step 1 (Dense) & Step 3 (Spark Sparse) operator breakdown.

Only after physical 2× T4 8-step multi-seed visual/audio quality and steady-state speed are validated will we proceed to:
1. Fixing dual-GPU Branch VRAM budget overestimation (`dit_weights.cpp:909`) and single-pass dual-GPU Fold sharing + pre-folded INT8 cache.
2. Resuming dual-GPU Video VAE parallelism (`feat/v0.5.0-vae-parallel`).
