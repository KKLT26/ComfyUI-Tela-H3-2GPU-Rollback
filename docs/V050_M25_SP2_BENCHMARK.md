# v0.5.0 Milestone 2.5: Tela-Native Zero-NCCL 2-GPU Ulysses Sequence Parallelism (`SP2`)

> Branch: `feat/v0.5.0-sp2` (branched from `feat/v0.4.1-m24-lora` @ `2ffd850`; `main` stays on `v0.1.1` @ `151e660`; `feat/v0.3.0` stays on `2ad727c`; `feat/v0.4.0-perf` stays on `11c62a0`; `feat/v0.4.1-m24-lora` stays on `2ffd850`).

---

## 1. Architecture Overview: Adaptive `TP2` + `SP2` Dual-Mode Engine

M2.5 adds **native C++/CUDA Zero-NCCL Ulysses Sequence Parallelism (`SP2`)** directly beside existing **Megatron Tensor Parallelism (`TP2`)** inside Tela, reusing the same Windows/Linux P2P & `host_exchange` double-buffered DMA transport (`PeerChannel`) without NCCL, WSL, or `torchrun`:

| Parallel Mode | CLI / Env Flag | Weight Layout (per GPU) | Comm / Layer (`N=20k, BF16`) | Best Hardware Fit |
|---|---|---|---|---|
| **`TP2` (Existing, Untouched)** | `--tp-devices 0,1` / `TELA_TP_DEVICES=0,1` | QKV/Out/FC1/FC2 all halved (`~10.5 GiB/GPU`) | `2 × AllReduce` = **`410.16 MiB`** | Small-VRAM dual GPUs (`2× 12 GB / 2× 16 GB`) needing `50/50` DiT residency |
| **`SP2` (New in M2.5)** | `--sp-devices 0,1` / `TELA_SP_DEVICES=0,1` | QKV halved (`~1.4 GiB` saved); Out/FC1/FC2 full (`~18.5 GiB/GPU`) | `AllGather h` (`102.5 MiB`) + `AllToAll attn` (`68.4 MiB`) = **`170.90 MiB` (`-58.3%`)** | Large-VRAM dual GPUs (`2× 22 GB / 2× 24 GB / 2× 32 GB`), non-P2P PCIe Windows rigs, long videos (`OutProj`/`MLP` activation scratch halved!) |

### Per-Block SP2 Dataflow (`N0 = N / 2`, `N1 = N - N0`)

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
2. **Exact Token / Audio-Video Alignment & Local Gate Fusion (`dit.cpp`, `dit_sampler.cpp`)**:
   - Clips `mod.ranges` to `[0, n0)` and `[n0, N)` (shifted by `-n0`) and offsets `row_mod` by `+n0` on Rank 1 — preserving exact mixed video + audio + ref token conditioning and Drift-Control per-row timesteps.
   - Because `OutProj` and `MLP` run locally with full weights and zero post-AllReduce, **`attn_gate` and `mlp_gate` kernel fusion stays `ON`** (just like single GPU), and `OutProj`/`MLP` activation scratch is halved.
   - Arena lifetimes for `sp_attn_out` and `sp_peer_tmp` (`attention_out .. attention_out`) automatically recycle into `mlp_scratch` during MLP.
3. **Full `:branch` LoRA & Weight Streaming Support (`dit_weights.cpp`, `dit_branch.cpp`)**:
   - Shards `qkv_proj` weights and `qkv_proj` `:branch` LoRA factors 50/50 across ranks; keeps `out_proj`, `fc1`, `fc2` full per rank. Works seamlessly with block-level and `linear_2slot` weight streaming rings.
4. **4-Layer Profiler SP2 Telemetry (`h3_profiler.{h,cpp}`) & CLI Guard (`options.{h,cpp}`)**:
   - Added `Op::sp_allgather`, `Op::sp_alltoall`, Layer 4 `PeerChannel SP : AG=... | A2A=... | Bcast=...`, and `[tela:sp]` summary logging.
   - Enforces mutual exclusion between `--tp-devices`/`--tp-emulate` and `--sp-devices`/`--sp-emulate` (fails closed with non-zero exit code).

---

## 2. RTX 2080 Ti (`sm_75`) Verification & Benchmarks

### 2.1 `p2p-bench --test-sp2-comm`: Bit-Exact Correctness & Head-to-Head Comm Speedup

| Test Case | Mode | Shape / Rounds | `ag_err` | `a2a_err` | `g10_err` | Result |
|---|---|---|---:|---:|---:|---|
| `host_exchange_odd_400` | `host_exchange` | `1001 (501+500) × 5376`, `1 MiB` chunk, **400 rounds** | 0 | 0 | 0 | **PASS** ✅ |
| `host_exchange_scalar_odd_cols` | `host_exchange` | `333 (200+133) × 127`, `half_in=13` (scalar fallback) | 0 | 0 | 0 | **PASS** ✅ |
| `host_bounce_odd` | `host_bounce` | `1001 (501+500) × 5376`, `1 MiB` chunk | 0 | 0 | 0 | **PASS** ✅ |
| `emulate_odd` | `emulate` | `1001 (501+500) × 5376` | 0 | 0 | 0 | **PASS** ✅ |

**Per-Layer PCIe Host-Bounce Communication (`host_exchange`, `rows=20,000, cols=5,376, chunk=16 MiB, iters=15`, RTX 2080 Ti PCIe Gen3 ×16)**:

| Parallel Mode | Per-Layer Comm | Breakdown | 50 Layers / Step | 8 Steps (400 Layers) | vs TP2 |
|---|---:|---|---:|---:|---:|
| **TP2** (`2 × AllReduce`) | 82.618 ms | 2 × 41.31 ms | 4.13 s | 33.05 s | Ref |
| **SP2** (`AllGather + AllToAll`) | **35.065 ms** | `AG 20.391 ms + A2A 14.674 ms` | **1.75 s** | **14.03 s** | **-57.6% (`2.36×` faster comm)** |

*(Measured `-57.6%` matches theoretical `-58.3%` byte reduction within `0.7%`. Note: this is single-GPU simulated PCIe host-exchange communication microbenchmark; end-to-end physical dual-GPU video speedup requires physical 2-GPU validation.)*

### 2.2 End-to-End Video + Audio Parity vs Single GPU (`1184×672, 73f, rows=17,371 [8686+8685], Audio ON, seed=42`)

| Workload (`--vram-budget 9gb` emulate -> exercises weight streaming!) | Comparison | Video Parity (`ffmpeg PSNR`) | Audio Parity (`194,666` f32 PCM) | Errors / Overflows |
|---|---|---|---|---|
| **Dense + Audio** (2 steps, fused INT8) | `1-GPU` vs **`SP2 (emulate)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **Dense + Audio** (2 steps, fused INT8) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **Dense + `:branch` Turbo LoRA + Audio** (1 step) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = inf dB` (Y/U/V all `inf`)** ✅ | **`max_abs=0, rmse=0, bit_exact=True`** ✅ | `0 / 0` |
| **Spark + `:branch` Turbo LoRA + Audio** (2 steps) | `1-GPU` vs **`SP2 (host_exchange)`** | **`PSNR = 29.74 dB`** *(+3.56 dB closer to 1-GPU than TP2!)* | `max_abs=0.07997, rmse=0.00912` | `0 / 0` |
| **Spark + `:branch` Turbo LoRA + Audio** (2 steps) | `1-GPU` vs `TP2 (host_exchange)` *(regression check)* | `PSNR = 26.18 dB` | `max_abs=0.08334, rmse=0.00935` | `0 / 0` |

> **Why Dense (with or without `:branch` LoRA) is `PSNR = inf dB` while Spark is `29.74 dB`**:
> In Dense mode, every attention head runs identically and every token's `OutProj` and `MLP` computes the exact same full-K dot products as single-GPU — yielding **bit-identical video and audio output**. Under Spark sparse attention, block routing (`Spark Reblock` / `Top-K`) operates over `28` local heads per GPU instead of all `56` heads jointly (shared with TP2), producing slight Top-K mask differences vs 1-GPU; SP2 remains `+3.56 dB` closer to 1-GPU than TP2 because it eliminates BF16 AllReduce K-dim reduction rounding.

### 2.3 Full Regression, Binary & Patch Hygiene
- **`p2p-bench` full regression**: `--test-sp2-comm` (4/4 PASS), `--test-fc2-overlap --emulate --rows 1001 --chunk-mb 1 --iters 20` (4/4 PASS), `--test-int8-swiglu-branch` (7/7 PASS).
- **CLI mutual-exclusion**: `--tp-devices 0,1 --sp-devices 0,1` cleanly rejected with exit code `1`.
- **Binaries & Patch**: `tela.exe` (`186.84 MB`), `tela.dll` (`185.67 MB`), `p2p-bench.exe` (`33.94 MB`), and `tela-patch/tela_2gpu_tp_eval.patch` (**48 files changed**, `9,202 insertions, 362 deletions`): **0 privacy leaks**, clean PE imports, `git apply --check` & `git apply` pass on pristine upstream `3fe81c80`, all 5 bridge `.py` files pass `py_compile`.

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
1. **Physical Dual-GPU Head-to-Head (`TP2` vs `SP2`)**: Benchmark on physical `2× T4` (16 GB — expect TP2 to win residency), plus large-VRAM dual GPUs (`2× 2080 Ti 22 GB` / `2× 3090 24 GB` / `2× 4090 24 GB` — where SP2's `-57.6%` comm reduction shines!).
2. **Auto-Selector (`--parallel auto`)**: Automatically pick `TP2` when per-GPU VRAM is below full-weight residency (`< 20 GiB`) and `SP2` when per-GPU VRAM supports full/near-full residency on non-NVLink topologies.
3. **SP-N (`world = 2..8` GPUs & heterogeneous split ratios)**: Generalize `PeerChannel` collective loop from 2 ranks to N ranks (`4` GPUs = 14 heads/GPU, `8` GPUs = 7 heads/GPU) reusing the exact `ParallelMode::sp` DiT execution engine built here.
