# v0.5.0 Milestone 2.5: Tela-Native Zero-NCCL 2-GPU Ulysses Sequence Parallelism (`SP2`)

> Branch: `feat/v0.5.0-sp2` (branched from `feat/v0.4.1-m24-lora` @ `2ffd850`; `main` stays on `v0.1.1` @ `151e660`; `feat/v0.3.0` stays on `2ad727c`; `feat/v0.4.0-perf` stays on `11c62a0`; `feat/v0.4.1-m24-lora` stays on `2ffd850`).

---

## 1. Architecture Overview: Adaptive `TP2` + `SP2` Dual-Mode Engine

M2.5 adds **native C++/CUDA Zero-NCCL Ulysses Sequence Parallelism (`SP2`)** directly beside existing **Megatron Tensor Parallelism (`TP2`)** inside Tela, reusing the same Windows/Linux P2P & `host_exchange` double-buffered DMA transport (`PeerChannel`) without NCCL, WSL, or `torchrun`:

| Parallel Mode | CLI / Env Flag | Weight Layout (per GPU) | Comm / Layer (`N=20k, BF16`) | Best Hardware Fit |
|---|---|---|---|---|
| **`TP2` (Existing, Untouched)** | `--tp-devices 0,1` / `TELA_TP_DEVICES=0,1` | QKV/Out/FC1/FC2 all halved (`~10.5 GiB/GPU`) | `2 × AllReduce` = **`410.16 MiB`** per GPU send | Small-VRAM dual GPUs (`2× 12 GB / 2× 16 GB`) needing `50/50` DiT residency |
| **`SP2` (New in M2.5)** | `--sp-devices 0,1` / `TELA_SP_DEVICES=0,1` | QKV halved (**`2.692 GiB`** bare INT8 QKV weight saved per GPU vs full 50 layers: `50 × 5376 × 3 × 28 × 128 B`); Out/FC1/FC2 full | `AllGather h` (`102.5 MiB`) + `AllToAll attn` (`68.4 MiB`) = **`170.90 MiB`** per GPU send (**`-58.3%`**) | Large-VRAM dual GPUs (`2× 22 GB / 2× 24 GB / 2× 32 GB`), non-P2P PCIe Windows rigs, long videos (`OutProj`/`MLP` activation scratch halved!) |

### Per-Block SP2 Dataflow (`N0 = floor(N / 2)`, `N1 = N - N0`)

```text
GPU 0 (owns rows [0, N0))                          GPU 1 (owns rows [N0, N))
         │                                                   │
         ├── Comm #1: sp_all_gather_rows (102.5 MiB/GPU) ────┤  (skipped on Block 0; zero add kernel)
         ▼                                                   ▼
   Full h [N, 5376]                                    Full h [N, 5376]
   AdaNorm1 + 28-head QKV (+QKV LoRA)                  AdaNorm1 + 28-head QKV (+QKV LoRA)
   RoPE + Attention (Dense or Spark, all N tokens)     RoPE + Attention (Dense or Spark, all N tokens)
         │  attn [N, 3584] (heads 0..27)                     │  attn [N, 3584] (heads 28..55)
         ├── Comm #2: sp_all_to_all_heads (68.4 MiB/GPU) ────┤  (exchanges peer rows + local concat_halves)
         ▼                                                   ▼
   sp_attn_out [N0, 7168] (canonical heads 0..55)      sp_attn_out [N1, 7168] (canonical heads 0..55)
   OutProj (+AttnGate) + Norm2 + MLP (+MlpGate)        OutProj (+AttnGate) + Norm2 + MLP (+MlpGate)
   (local N0 rows only, zero comm, full K-dim!)        (local N1 rows only, zero comm, full K-dim!)
```

After Block 49, a one-way `gather_1_to_0` copies GPU 1's `[N0, N)` tail to GPU 0 so GPU 0 runs the output head on the canonical `[N, 5376]` hidden tensor.

### Key Implementation Highlights
1. **Zero-Add SP2 Collectives (`peer_comm.{h,cu}`)**:
   - Added `sp_all_gather_rows`, `sp_all_to_all_heads` (with vectorized `concat_halves_bf16` + odd-column scalar fallback), and `gather_1_to_0` built on a unified full-duplex `exchange_bytes_impl` supporting `emulate`, `p2p`, `host_bounce`, `host_pipeline`, and `host_exchange`.
   - Zero GPU intermediate staging or BF16 add kernels required for `AllGather`; supports arbitrary odd/unequal `n0` & `n1` splits (ready for future SP-N and heterogeneous load balancing).
2. **Global-Head + Reference-SM Spark Dense-Tail Split-KV Parity Fix (`exact.cu`, `buffers.h`, `spark.cu`, `chunked.{h,cu}`, `attn.{h,cu}`, `phases.h`, `dit.cpp`, `dit_weights.cpp`)**:
   - **Root Cause**: In `exact_dense_int8_kernel` / `exact_dense_fp8_kernel`, `ptx::wave_split(ctas8, dims.tiles, sms, 1, max_splits, 64)` originally used local `dims.heads` (`56` on 1-GPU -> `sp8 = 2`, vs `28` on SP2 -> `sp8 = 4`). Because the dense tail walks backwards from the sink tile (`kb = tiles - 1`) and prunes far video tiles via `pv_tau = -12.0f`, non-sink KV splits see different running maxima, creating a systematic `sp=2` vs `sp=4` output shift (`PSNR = 29.74–33.24 dB`) even without LoRA.
   - **Fix**: Threaded unsharded global head count `split_heads` (`56` on multi-GPU, `0` -> `dims.heads` on 1-GPU) AND Rank-0 reference SM count `split_sms` (`tp_ref_sms`) through both chunked (`--qkv-chunk 4096`) and non-chunked (`--qkv-chunk off`) Spark paths for INT8 and FP8, while launching grids with local `dims.heads`.
   - **Result**: **Zero 1-GPU bit change** AND **100% bit-exact 1-GPU vs SP2 parity on tested single-Spark-step renders** (`PSNR = inf dB`, Audio `bit_exact = True` across Dense, Dense+LoRA, Spark, and Spark+LoRA with zero env vars; optional `TELA_SPARK_DENSE_SPLIT=auto|off|1..4` override retained for diagnostics). *(Note: `sm_89/120` FP8, low-VRAM `head_groups > 1`, and physical heterogeneous GPUs still require dedicated hardware validation.)*
3. **Coordinated Dual-GPU Spark `ReblockCache` (TP2 + SP2) & Null-Safety (`plan/cache.{h,cu}`, `plan/{plan.h,make.cpp}`, `dit.cpp`, `dit_sampler.cpp`)**:
   - **Root Cause**: Previously, each rank independently checked `host_pin_budget_bytes()` inside `ReblockCache::prepare()`. Under tight host pinned memory, Rank 0 could enable caching (reusing Step `t-1` block permutations on heads `0..27`) while Rank 1 disabled it (recomputing fresh permutations on heads `28..55`), causing silent asymmetric half-head divergence on consecutive Spark steps (Step 3+ `video_out RMSE ≈ 0.18–0.21`). Additionally, a `nullptr` return from `try_pin()` was unguarded.
   - **Fix**: Added `plan::coordinate_reblock_caches(...)` across all 4 dual-GPU `plan::begin` sites (`render`, layout `rebind_layout`, `evaluate_step` init, and `evaluate_step` step reset) for both TP2 and SP2:
     - All-or-nothing coordination: reuse is enabled **only** if both ranks allocate valid pinned caches (`coord=enabled`); if either rank fails, the surviving rank is immediately disabled (`coord=disabled_asymmetric ... -> unified_off`) so both ranks deterministically recompute.
     - Added null-safety guard on `try_pin()` failure (`reason=try_pin_failed`), per-rank disabled logs (`rank=0|1`), per-rank hit/store telemetry (`rb=on(r0=...,r1=...)` or `rb=off(r0=...,r1=...)`) in `[tela:sp]`/`[tela:tp]` summaries, and optional `TELA_REBLOCK_CACHE_FORCE_DISABLE_RANK=0|1` test hook for deterministic fault injection.
4. **Exact Token / Audio-Video Alignment & Local Gate Fusion (`dit.cpp`, `dit_sampler.cpp`)**:
   - Clips `mod.ranges` to `[0, n0)` and `[n0, N)` (shifted by `-n0`, preserving original `mod` indices) and offsets `row_mod` by `+n0` on Rank 1 — preserving exact mixed video + audio + ref token conditioning and Drift-Control per-row timesteps.
   - Because `OutProj` and `MLP` run locally with full weights and zero post-AllReduce, **`attn_gate` and `mlp_gate` kernel fusion stays `ON`** (just like single GPU), and `OutProj`/`MLP` activation scratch is halved.
   - Arena lifetimes for `sp_attn_out` and `sp_peer_tmp` (`attention_out .. attention_out`) automatically recycle into `mlp_scratch` during MLP.
5. **Full `:branch` LoRA, Weight Streaming, Bridge & Production Hardening (`dit_weights.cpp`, `dit_branch.cpp`, `options.cpp`, `pipeline.{h,cpp}`, `routes.cpp`, `dit_sampler.cpp`, `tela_bridge.py`)**:
   - Shards `qkv_proj` weights and `qkv_proj` `:branch` LoRA factors 50/50 across ranks; keeps `out_proj`, `fc1`, `fc2` full per rank. Works seamlessly with block-level and `linear_2slot` weight streaming rings.
   - **Fail-closed conflict checks**: rejects conflicting CLI flags (`--tp-*` + `--sp-*`) AND conflicting active env vars (`TELA_SP_DEVICES`/`TELA_SP_EMULATE` + `TELA_TP_DEVICES`/`TELA_TP_EMULATE`) with non-zero exit code.
   - **Explicit server, bridge & log telemetry**: exposes `"parallel_mode": "single" | "tp2" | "sp2"` in `/health` JSON and `/v1/h3/eval` `__metadata__` (preserving `tp_world` and `tp_mode`); `tela_bridge.py` parses `parallel_mode`, displays `SP=2(...)`, and sets `device_plan["mode"] = "sp2"` + `device_plan["parallel_mode"] = "sp2"` (preserving `split_device.py` passthrough); `[tela:sp]`/`[tela:tp]` reports `branch_heap` explicitly (`rank0_mib=...(br=...)`) and separates bidirectional `bidir_bw` from logical max-direction+bcast/gather `per_gpu_bw` (note: `per_gpu_bw` is a logical payload rate, not a physical single-GPU PCIe hardware counter).

---

## 2. RTX 2080 Ti (`sm_75`) Verification & Benchmarks

### 2.1 `p2p-bench --test-sp2-comm`: Strengthened 6-Case Bit-Exact Suite & Comm Speedup

| Test Case | Mode | Shape / Rounds | `ag_err` | `a2a_err` | `g10_err` | Result |
|---|---|---|---:|---:|---:|---|
| `host_exchange_odd_400` | `host_exchange` | `1001 (501+500) × 5376`, `1 MiB` chunk, **400 rounds** (continuous stress) | 0 | 0 | 0 | **PASS** ✅ |
| `host_exchange_checked_400` | `host_exchange` | `1001 (500+501) × 5376`, `1 MiB` chunk, **400 rounds** (per-round fresh data + full-index hash check) | 0 | 0 | 0 | **PASS** ✅ |
| `host_pipeline_odd` | `host_pipeline` | `1001 (500+501) × 5376`, `1 MiB` chunk, 8 rounds | 0 | 0 | 0 | **PASS** ✅ |
| `host_exchange_scalar_odd_cols` | `host_exchange` | `333 (200+133) × 127`, `half_in=13` (scalar fallback) | 0 | 0 | 0 | **PASS** ✅ |
| `host_bounce_odd` | `host_bounce` | `1001 (501+500) × 5376`, `1 MiB` chunk | 0 | 0 | 0 | **PASS** ✅ |
| `emulate_odd` | `emulate` | `1001 (501+500) × 5376` | 0 | 0 | 0 | **PASS** ✅ |

**Per-Layer PCIe Host-Bounce Communication (RTX 2080 Ti PCIe Gen3 ×16, single-GPU simulated host transfer)**:

| Transport & Shape | TP2 (`2 × AllReduce`) | SP2 (`AllGather + AllToAll`) | SP2 Breakdown | SP2 vs TP2 Delta |
|---|---:|---:|---|---:|
| **`host_exchange`**, `20,000 × 5,376`, `16 MiB`, `15 iters` | 83.065 ms/layer | **35.236 ms/layer** | `AG 20.466 ms + A2A 14.771 ms` | **-57.6% (`2.36×` faster comm)** |
| **`host_pipeline`**, `17,371 × 5,376`, `16 MiB`, `5 iters` | 83.098 ms/layer | **30.758 ms/layer** | `AG 17.937 ms + A2A 12.821 ms` | **-63.0% (`2.70×` faster comm)** |

*(Measured `-57.6%` on `host_exchange` matches theoretical `-58.3%` byte reduction within `0.7%`. Note: this microbenchmark measures steady-state per-layer PCIe host-exchange communication only, excluding initial step Broadcast, final gather, and weight streaming; end-to-end physical dual-GPU video speedup requires physical 2-GPU validation.)*

### 2.2 End-to-End Video + Audio Parity vs Single GPU (`1184×672, 73f, rows=17,371 [8685+8686], Audio ON, seed=42`, ZERO Spark Env Vars)

| Workload (`--vram-budget 9gb` emulate -> exercises weight streaming!) | Comparison | Video Parity (`ffmpeg PSNR`) | Audio Parity (`194,666` f32 PCM) | Errors / Overflows |
|---|---|---|---|---|
| **Dense + Audio** (2 steps, fused INT8) | `1-GPU` vs **`SP2 (emulate)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **Dense + Audio** (2 steps, fused INT8) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **Dense + `:branch` Turbo LoRA + Audio** (1 step) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **Spark + Audio** (2 steps, `--qkv-chunk 4096`, no LoRA) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **Spark + Audio** (2 steps, `--qkv-chunk off`, no LoRA) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **Spark + `:branch` Turbo LoRA + Audio** (2 steps, `--qkv-chunk 4096`) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **4-Step Multi-Spark Render** (1 Dense + 3 Spark, `--spark-reblock-reuse off`) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **1-GPU Regression Check** (Spark 2 steps, pre-fix vs post-fix) | `pre-fix 1-GPU` vs `post-fix 1-GPU` | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |

Representative `[tela:sp]` end-of-render summary from the 4-step render (`rows=17371`, `1 Dense + 3 Spark`, `--spark-reblock-reuse off`):
```text
[tela:sp] world=2 mode=host_exchange devs=0,0 p2p=no steps=4 dit_ms=71545.4 compute_ms=61392.7 comm_ms=10152.7 (14.2%) ag_ms=3602.8 a2a_ms=6476.5 bcast_ms=73.5 allgathers=200 alltoalls=200 bcasts=4 bidir_bw=6.17GB/s per_gpu_bw=3.14GB/s rb=off(r0=disabled_by_user,r1=disabled_by_user) rank0_mib=7994.7(br=0.0) rank1_mib=7992.7(br=0.0)
```
And from the 2-step Spark + `:branch` Turbo LoRA run (`branch_stream=on`, confirming explicit `branch_heap` accounting):
```text
[tela:sp] world=2 mode=host_exchange devs=0,0 p2p=no steps=2 dit_ms=40583.9 compute_ms=36976.0 comm_ms=3608.0 (8.9%) ag_ms=1850.0 a2a_ms=1719.6 bcast_ms=38.3 allgathers=100 alltoalls=100 bcasts=2 bidir_bw=8.68GB/s per_gpu_bw=4.42GB/s rank0_mib=8067.7(br=604.0) rank1_mib=7993.7(br=532.0)
```

### 2.3 `/v1/h3/eval` Server Edge-Case Parity & `17,371`-Row Consecutive Spark Coordination (`1-GPU` vs `SP2`)

Tested live against `tela.exe serve` (`GET /health` -> `"parallel_mode": "single"` vs `"sp2"`, and `POST /v1/h3/eval` `__metadata__` -> `"parallel_mode": "single"` vs `"sp2"`). Note that `<12,288`-row eval cases exercise Dense attention (`<1,088` sparse rows and `<12,288` Spark min-rows threshold) with `force_row_mod=true`; the **`17,371`-row** consecutive Step 3 + Step 4 cases genuinely execute **50 blocks of Spark Exact Sparse + Dense Tail** per step (confirmed via `TELA_H3_PROFILE=1`):

| Eval Case | Odd Rows (`n0+n1`) & Coordination / Modulation Stress | `video_out` (F32) | `audio_out` (F32) |
|---|---|---|---|
| `dense_le16` | `913 (456+457)`, non-uniform `video_rows_t` crossing `n0`, 1-row final audio tail | `max_abs=0`, **`bit_exact=True`** ✅ | `max_abs=0`, **`bit_exact=True`** ✅ |
| `dense_gt16` | `913 (456+457)`, `31` ranges, `video_rows_t` crossing `n0`, 1-row final segment | `max_abs=0`, **`bit_exact=True`** ✅ | `max_abs=0`, **`bit_exact=True`** ✅ |
| `audio_cross_n0_gt16` | `551 (275+276)`, `>16` ranges, `audio_rows_t` straddling `n0`, video/audio boundary, 1-row tail | `max_abs=0`, **`bit_exact=True`** ✅ | `max_abs=0`, **`bit_exact=True`** ✅ |
| **`17371` Spark Step 3+4 (`coord=off`)** | `17,371 (8685+8686)`, `--spark-reblock-reuse off` vs `single_off` (2 consecutive real Spark steps) | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ |
| **`17371` Spark Step 3+4 (`fail_r1`)** | `17,371`, injected Rank 1 pin failure -> `coord=disabled_asymmetric ... -> unified_off` vs `single_off` | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ |
| **`17371` Spark Step 3+4 (`fail_r0`)** | `17,371`, injected Rank 0 pin failure -> `coord=disabled_asymmetric ... -> unified_off` vs `single_off` | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ |
| **`17371` Spark Step 3+4 (`natural asym`)** | `17,371`, natural Windows pin budget (`r0=on, r1=off need=0.09 cap=0.03`) -> `coord=disabled_asymmetric -> unified_off` vs `single_off` | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ |
| **`17371` Spark Step 3+4 (`disabled_both`)** | `17,371`, tight `--ram-budget 10gb` (`r0=off, r1=off`) -> `coord=disabled_both` vs `single_off` | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ | Step 3 & 4 **`max_abs=0, bit_exact=True`** ✅ |

*(Note: when host RAM allows both ranks to pin `0.09 GiB` simultaneously (`coord=enabled`), both ranks reuse identical per-head permutations; verifying `coord=enabled` in physical 2-GPU runs with `>30 GB` host RAM is included in the physical 2× T4 A/B/C/D matrix below.)*

### 2.4 Full Regression, Conflict Guards, Binary & Patch Hygiene
- **`p2p-bench` full regression**: `--test-sp2-comm` (`host_exchange` & `host_pipeline`, **6/6 PASS**), `--test-fc2-overlap --emulate --rows 1001 --chunk-mb 1 --iters 20` (**4/4 PASS**), `--test-int8-swiglu-branch` (**7/7 PASS**).
- **CLI & Env mutual-exclusion**: `--tp-devices 0,1 --sp-devices 0,1` AND all 4 active env-var conflict pairs (`TELA_SP_DEVICES`/`TELA_SP_EMULATE` × `TELA_TP_DEVICES`/`TELA_TP_EMULATE`) fail closed with exit code `1`.
- **ComfyUI Bridge**: `split_device._resolve_aux_device` dual-GPU passthrough verified for `mode="sp2"`; all 5 bridge `.py` files pass `py_compile`.
- **Binaries & Patch**: `tela.exe` (`186.85 MB`), `tela.dll` (`185.68 MB`), `p2p-bench.exe` (`33.94 MB`), and `tela-patch/tela_2gpu_tp_eval.patch` (**57 files changed**, `9,471 insertions, 395 deletions`): **0 privacy leaks**, clean PE imports, `git apply --check` & `git apply` pass on pristine upstream `3fe81c80`.

---

## 3. Usage & Next Steps

```powershell
# Run 2-GPU SP2 (Ulysses Sequence Parallelism) on physical dual GPUs (best for 2x 22GB/24GB/32GB):
.\tela.exe render --sp-devices 0,1 --tp-transport host_exchange --tp-chunk-mb 16 ...

# Or via environment variables (works across CLI, tela serve, and ComfyUI Bridge):
$env:TELA_SP_DEVICES = "0,1"
$env:TELA_TP_TRANSPORT = "host_exchange"
$env:TELA_TP_CHUNK_MB = "16"

# Single-GPU emulation / validation:
.\tela.exe render --sp-emulate 2 --tp-transport host_exchange ...

# Microbenchmark TP2 vs SP2 communication on your topology:
.\p2p-bench.exe --test-sp2-comm --iters 15
```

### Recommended Next Milestones
1. **Physical Dual-GPU 4-Group Head-to-Head (`TP2` vs `SP2` × `ReblockCache off/default`)**:
   - Group A: `TP2 + --spark-reblock-reuse off`
   - Group B: `SP2 + --spark-reblock-reuse off`
   - Group C: `TP2 + default ReblockCache` (verify `coord=enabled` per-rank hit counts!)
   - Group D: `SP2 + default ReblockCache` (verify `coord=enabled` per-rank hit counts!)
   - Fixed `1184×672, 73f, 8 steps`, identical LoRA & seed, warmed up, Profiler OFF alternating 3-run medians (plus Profiler ON telemetry) on physical `2× T4` first, then large-VRAM dual GPUs (`2× 2080 Ti 22 GB` / `2× 3090 24 GB` / `2× 4090 24 GB`).
2. **Auto-Selector (`--parallel auto`)**: Defer until physical dual-GPU measurements establish exact VRAM/PCIe crossover thresholds.
3. **SP-N (`world = 2..8` GPUs & heterogeneous split ratios)**: Defer until physical 2-GPU SP2 vs TP2 validation completes.
