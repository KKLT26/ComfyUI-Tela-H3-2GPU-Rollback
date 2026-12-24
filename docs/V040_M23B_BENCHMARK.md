# v0.4.0 M2.3-B: FC2 Chunked Compute-Communication Overlap (`host_exchange` + Fused Residual Gate)

**Branch**: `feat/v0.4.0-perf`  
**Upstream Tela Baseline**: `3fe81c80`  
**Scope**: Overlap chunked MLP (`Norm2 -> FC1 -> SwiGLU -> FC2 [+ LoRA]`) execution with `host_exchange` AllReduce #2 + fused MLP Residual Gate on dedicated CUDA streams, without modifying any MLP fusion policy or introducing deadlocks under either physical 2-GPU threads or sequential `--tp-emulate 2`.

> **Default-OFF Safety Gate**: `TELA_TP_FC2_OVERLAP` defaults to **`off`** until validated on physical `2× Tesla T4` and physical Windows dual-GPU hardware. Unset environment variables preserve the M2.3-A default (`Gate Fusion: ON (AR#2 host_exchange)`).

---

## 1. Architecture & Engineering Safeguards

M2.3-B addresses four structural constraints in H3 dual-GPU Tensor Parallelism:

1. **Non-Intrusive FC2 Chunk Hook (`nn/mlp.h`, `nn/mlp.cpp`)**
   - Added `MlpHooks::on_fc2_chunk_ready(void* ctx, int row_begin, int row_count, cudaStream_t stream)` fired immediately after `detail::finish_linear_out()` (after both `FC2` and `FC2 LoRA Branch` have enqueued on `c.stream`).
   - Completely decoupled from `hooks.post_fc2`, leaving `use_fused_sq`, `use_fused_swiglu`, `fuse_qnorm`, `fuse_fc2_add_h`, and `next_chunk_rows` untouched, and keeping `nn::Mlp` trivially copyable.
2. **Unified Safe Chunk Geometry Across Ranks (`models/h3/dit.cpp`)**
   - Before Phase B (MLP), computes one shared chunk row size across both ranks:
     `max_safe = min(mlp_rows, model.swiglu_chunk, peer.swiglu_chunk, comm_chunk_rows)` (ignoring zero `swiglu_chunk`), optionally capped by `TELA_TP_OVERLAP_ROWS`, and aligned down to a `128`-row INT8 MMA M-tile boundary (`1536` rows = `15.75 MiB` at `chunk_mb=16`).
   - Overrides both `mlp.chunk_rows` and `mlp.fused_chunk_rows` identically on rank 0 and rank 1 so both GPUs produce matching chunk boundaries regardless of L2 size, architecture, or LoRA branch mode, while guaranteeing `mlp_scratch` and `PeerChannel` chunk buffers never overflow.
   - Automatically falls back to M2.3-A (`allreduce_bf16_gate`) whenever `mode != host_exchange`, `desired < 256`, `desired >= rows`, or `n_chunks > k_max_overlap_chunks (64)`.
3. **Dedicated `gate0_` / `gate1_` Streams + Row-Disjoint In-Place Safety (`kernels/common/peer_comm.{h,cu}`)**
   - Pre-allocates dedicated non-blocking `gate0_` / `gate1_` streams and `ev_fc2_ready_[2][64]` events inside `ensure_pipe_resources()`.
   - Because chunk `c` operates strictly on rows `[c * chunk_rows, min((c+1)*chunk_rows, rows))` of `h` and `y`, while `d2h`/`gate` read `y[c]` read-only and update `h[c]` in-place, compute streams `s0 / s1` continue immediately into chunk `c+1` without waiting for communication or gate kernels.
   - `gate_r_` waits on both `ev{r}_h2d_p1_[slot]` and `ev_fc2_ready_[r][c]` so fast peer arrival can never outrun local FC2 completion.
   - `finish_overlapped_ar_gate(s0, s1)` places a single exit fence waiting on the final `min(n_chunks, k_pipe_slots)` slots of `ev{r}_add_`, `ev{r}_d2h_p1_`, and `ev{1-r}_h2d_p1_`, timing only the **exposed compute-stream tail wait** on `s0`.
4. **Zero-Deadlock Single-Mutex Dispatcher + Exception & Timer Safety**
   - `notify_fc2_chunk_ready(rank, row_begin, row_count, stream)` never blocks on CPU waiting for the peer rank. Under `ov_.mu`, `dispatch_overlap_locked()` advances D2H only while `d < h2d_dispatched + k_pipe_slots` (guaranteeing double-buffer slot safety and CPU event re-record ordering) and dispatches H2D + Gate once both ranks have dispatched D2H for chunk `h`.
   - Supports both sequential `--tp-emulate 2` (rank 0 notifies all chunks, then rank 1 notifies all chunks) and concurrent 2-thread `run_with_peer`.
   - Protected by `OverlapAbortGuard` (`abort_overlapped_ar_gate()`), `reserve_timer_slots(3, s0)`, and `cudaStreamSynchronize(gate0_)` in `flush_timing(s0)`.

### Environment Controls (Full 3-Way Ablation)

| Group | `TELA_TP_AR_GATE_FUSE` | `TELA_TP_FC2_OVERLAP` | Behavior |
| :--- | :--- | :--- | :--- |
| **A (Baseline)** | `off` | `off` | Unfused `allreduce_bf16` + separate `run_block_tp_mlp_gate` |
| **B (M2.3-A, Default)** | `auto` / unset / `on` | `off` / unset / `auto` | Post-MLP fused `allreduce_bf16_gate` (`host_exchange`) |
| **C (M2.3-B, Opt-in)** | `auto` / unset / `on` | `on` / `1` / `true` | Chunked FC2 + `host_exchange` AR#2 + fused Gate overlap |

Optional tuning override: `TELA_TP_OVERLAP_ROWS=<int>` (clamped to `<= max_safe`, aligned down to multiple of `128`, requires `>= 256`).

---

## 2. Microbenchmark & Stress Verification (`p2p-bench --test-fc2-overlap --emulate`)

Tested on Windows 11, single RTX 2080 Ti 22GB (`sm_75`, WDDM, PCIe Gen3 x16, `--emulate`).  
Before launching chunk kernels, device `y0` and `y1` are poisoned with `0x5A` / `0xA5` so any premature D2H or Gate read immediately causes a bit mismatch; `thr_*` cases intentionally inject `150 us` odd-chunk host skew between rank threads.

| Test Case | Shape | `ov_rows` | `chunk_mb` | Iters | Bit Mismatch | Peer Mismatch | Max Err | Exposed Tail | Exit |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `seq_row_mod` / `seq_ranges_gap` | `1001×5376` | `97` | `1` | `20` | `0` / `0` | `0` / `0` | `0` | `4.343` / `4.261 ms` | `0` |
| `thr_row_mod` / `thr_ranges_gap` | `1001×5376` | `97` | `1` | `20` | `0` / `0` | `0` / `0` | `0` | `4.025` / `4.245 ms` | `0` |
| `seq_row_mod` / `seq_ranges_gap` | `20000×5376` | `1536` | `16` | `20` | `0` / `0` | `0` / `0` | `0` | `66.512` / `66.357 ms` | `0` |
| `thr_row_mod` / `thr_ranges_gap` | `20000×5376` | `1536` | `16` | `20` | `0` / `0` | `0` / `0` | `0` | `66.386` / `66.464 ms` | `0` |
| **400-iter Timer Rollover** (`seq` & `thr`) | `1001×5376` | `64` | `1` | `400` | `0` (all 4) | `0` (all 4) | `0` | `4.536–5.437 ms` | `0` |
| M2.3-A Regression (`--test-gate-fuse`) | `20000×5376` | — | `16` | `10` | `0` / `0` | `0` / `0` | `0` | `40.670` / `40.643 ms` | `0` |
| 343-iter Regression (`host_exchange`) | `17×128` | — | `1` | `343` | — | `0` | `0` | `0.114 ms` | `0` |
| Invalid `--overlap-rows` (`missing/0/-5/abc/16x`) | — | — | — | — | — | — | — | — | `1` (all 5) |

---

## 3. Real H3 `--tp-emulate 2` 3-Way A/B/C Ablation

Test configuration: `1184×672`, `73` frames, `--qkv-chunk off`, `--spark on`, `--audio generate`, `--tp-emulate 2 --tp-transport host_exchange --tp-timing on`, `TELA_H3_PROFILE=1`, `rows=17371` (`12` chunks of `1536` rows with `475`-row tail chunk), single RTX 2080 Ti 22GB (`sm_75`).

### 3.1 Fused Checkpoint (`2` steps: 1 Dense + 1 Spark)

Two independent runs were executed to check reproducibility and residency sensitivity:

| Group | Residency (r0/r1) | Step 1 AR#2 | Step 2 AR#2 | Residual Gate (S1/S2) | Run 1 DiT | Run 2 DiT | Run 2 `comm_ms` | Gate Fusion Layer 3 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A**: Unfused (`fuse=off, ov=off`) | `46/40` | `1830.4 ms` | `1820.6 ms` | `112.9` / `118.5 ms` | `26.64 s` | `26.60 s` | `7,597.2 ms (28.6%)` | `OFF (TP)` |
| **B**: M2.3-A Default (`unset / unset`) | `47/40` | `1829.1 ms` | `1823.8 ms` | `0` / `0 ms` | `26.30 s` | `25.03 s` | `7,566.9 ms (30.2%)` | `ON (AR#2 host_exchange)` |
| **C**: **M2.3-B Overlap** (`fuse=on, ov=on`) | `43/42` | **`450.8 ms`** | **`412.4 ms`** | `0` / `0 ms` | **`24.30 s`** | **`23.19 s`** | **`5,224.5 ms (22.5%)`** | `ON (AR#2+FC2 overlap, rows=1536)` |

- **AR#2 Exposed Wait Reduction (C vs B)**: **`-75.4%`** on Step 1 (`1829.1 -> 450.8 ms`) and **`-77.4%`** on Step 2 (`1823.8 -> 412.4 ms`).
- **DiT Wall-Clock Reduction (C vs B)**: **`-2.00 s` (`-7.60%`)** in Run 1 (`26.30 -> 24.30 s`) and **`-1.83 s` (`-7.32%`)** in Run 2 (`25.03 -> 23.19 s`), even though Run 2 Group C had slightly lower rank-0 residency (`43/50` vs `47/50`).
- **Profiler Health**: `0` warnings, `0` CUDA event errors/overflows (`events=5414/5216` on Step 1, `6014/5816` on Step 2); `AR Exposed (s0) = 2576.00 ms` matches `PeerChannel AR = 2573.12 ms` within `2.9 ms` (`0.11%`).

### 3.2 `:branch` LoRA Equal-Residency Comparison (`1` Dense step, `37/50 + 38/50` streamed blocks)

Both groups ran with identical block residency (`resident=37/50` on rank 0, `38/50` on rank 1) and active `FC1 LoRA Branch` + `FC2 LoRA Branch` (`0.75:branch`):

| Group | Residency (r0/r1) | Total MLP | AllReduce #1 | AllReduce #2 | AR Exposed (`s0`) | Step Wall / DiT | Delta vs B |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B (`BR_B_m23a`)** | `37/38` | `4698.68 ms` | `1896.74 ms` | `1810.71 ms` | `3707.45 ms` | `16.77 s` | baseline |
| **C (`BR_C_m23b`)** | `37/38` | `4987.31 ms` | `1959.25 ms` | **`397.20 ms`** (**-78.1%**) | **`2356.46 ms`** | **`15.70 s`** | **`-1.07 s (-6.36%)`** |

*Note*: Under `:branch` LoRA, smaller `1536`-row chunks increase MLP LoRA launch count (`250 -> 600` calls/step, adding `+288.6 ms` to `Total MLP`), while hiding `1413.5 ms` of `AllReduce #2`, delivering a net **`-1.07 s/step`** wall-clock improvement on identical residency.

### 3.3 Decoded Audio/Video Parity

| Comparison | Decoded Video (`ffmpeg psnr`) | Decoded Audio (`f32le` PCM, `194,666` samples) |
| :--- | :--- | :--- |
| Fused ckpt **A vs B** (M2.3-A) | `PSNR y:inf u:inf v:inf average:inf min:inf max:inf` | `max_abs=0, bit_exact=True` |
| Fused ckpt **A vs C** (M2.3-B) | `PSNR y:inf u:inf v:inf average:inf min:inf max:inf` | `max_abs=0, bit_exact=True` |
| Fused ckpt **B vs C** (M2.3-B) | `PSNR y:inf u:inf v:inf average:inf min:inf max:inf` | `max_abs=0, bit_exact=True` |
| `:branch` LoRA **B vs C** (M2.3-B) | `PSNR y:inf u:inf v:inf average:inf min:inf max:inf` | `max_abs=0, bit_exact=True` |

*Scope note*: `PSNR = inf` and `f32le max_abs = 0` verify decoded video/audio output identity for these runs; BF16 element-wise bit-exactness of the overlapped AR#2+Gate pipeline itself is verified directly by `p2p-bench --test-fc2-overlap` (`bit_mismatch=0, peer_mismatch=0`).

---

## 4. Post-Review Hardening (P1/P2 Fixes & Per-Iteration Stress Suite)

Following independent code audit and stress review, three hardening fixes were landed on `feat/v0.4.0-perf`:

1. **P1 — Full Stream Drain & Fail-Closed Poisoning on Mid-Flight Abort (`peer_comm.{h,cu}`)**:
   - `abort_overlapped_ar_gate()` and the incomplete-chunk path in `finish_overlapped_ar_gate()` now drain all six transfer/gate streams (`d2h0_/h2d0_/gate0_` on `dev0_`, `d2h1_/h2d1_/gate1_` on `dev1_`) via `cudaStreamSynchronize`.
   - If any stream drain returns a CUDA error, the channel sets `poisoned_ = true` and every subsequent `PeerChannel` entry point (`allreduce_bf16`, `allreduce_bf16_gate`, `begin_overlapped_ar_gate`, `notify_fc2_chunk_ready`, `finish_overlapped_ar_gate`, `broadcast_0_to_1`) fails closed with `std::runtime_error`.
2. **P2 — Exposed-Wait Bandwidth Telemetry Separation (`dit_sampler.cpp`, `peer_comm.h`)**:
   - Added `PeerStats::overlapped_ar_count`. When overlapped AR#2 ran, `[tela:tp]` reports `exposed_comm_ms=...`, `dma_span_g0=(d2h=...,h2d=...)`, `overlapped_ar=...`, and `eff_exposed_bw=...GB/s` instead of bare `comm_ms` / `eff_bw`, preventing exposed tail bandwidth from being misread as raw PCIe hardware throughput.
3. **P2 — `TELA_TP_OVERLAP_ROWS` Clamp Notice (`dit.cpp`)**:
   - When `TELA_TP_OVERLAP_ROWS` exceeds `max_safe` (for example requesting `3072` rows under default `--tp-chunk-mb 16`, where `comm_cap=1560`), logs a one-time `[tela:tp]` notice reporting the clamped row count and exact `--tp-chunk-mb` needed (e.g. `--tp-chunk-mb 32` for `3072` rows).
4. **Upgraded Per-Iteration Bit-Exact Stress & Abort-Recovery Suite (`p2p_bench.cu`)**:
   - Merged alternating-sign (`+y` / `-y`), per-iteration buffer reset + `0x5A`/`0xA5` poisoning + GPU bit-exactness verification (`check_fc2_bits_kernel`) plus mid-flight `abort_overlapped_ar_gate()` and incomplete-`finish` stream-drain recovery checks directly into `p2p-bench --test-fc2-overlap`:
     - `1001×5376`, `ov_rows=64`, `chunk_mb=1`, `iters=400` (`seq/thr × row_mod/ranges_gap`): **`stress_fail=(0,0)/400` (3,200/3,200 rank checks PASS)**, **`abort_recover=PASS` (4/4)**, `rc=0`.
     - `17371×5376`, `ov_rows=3072`, `chunk_mb=32`, `iters=10` (4 cases): **`stress_fail=(0,0)/10`**, **`abort_recover=PASS` (4/4)**, `rc=0`.
     - `20000×5376`, `ov_rows=1536`, `chunk_mb=16`, `iters=10` (4 cases): **`stress_fail=(0,0)/10`**, **`abort_recover=PASS` (4/4)**, `rc=0`.

---

## 5. Physical Dual Tesla T4 Evaluation of M2.3-B (`bab71d7`)

Evaluated on Kaggle physical `2× Tesla T4` (`sm_75`, 15 GiB × 2, `50/50` blocks resident on both GPUs), `1184 × 672`, `73` frames, `8` steps, `:branch` Turbo LoRA (`0.75`), `--qkv-chunk off`, `--spark on`, `--audio generate`, `host_exchange`, `seed=42`.

- **Physical `0,1` `p2p-bench --test-fc2-overlap` preflight (`17371 × 5376`)**:
  - `16 MiB` (`ov_rows=1536`, `iters=5`, 4 cases): `bit_mismatch=0`, `peer_mismatch=0`, `stress_fail=(0,0)/5`, `abort_recover=PASS`, `exposed_tail=35.02–35.30 ms`, `rc=0`.
  - `32 MiB` (`ov_rows=3072`, `iters=5`, 4 cases): `bit_mismatch=0`, `peer_mismatch=0`, `stress_fail=(0,0)/5`, `abort_recover=PASS`, `exposed_tail=37.55–37.89 ms`, `rc=0`.
- **7-Group Render Matrix**: Each configuration ran once with profiling disabled (`wall-*`, Profiler OFF, `--tp-timing off`) and once with profiling enabled (`prof-*`, Profiler ON, `--tp-timing on`). `DiT off` measures sampling (`dit_ms`); `CLI off` includes process startup, decoding, and (for `wall-01-A` only) initial prompt encoding; instrumented runs are used for diagnostics only.

| Group | Gate | Overlap rows | Chunk MiB | DiT off (s) | CLI off (s) | DiT profiled (s) | AR2 mean (ms/step) | MLP mean (ms/step) |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | `off` | `0` | `16` | `172.819` | `347.3` | `173.401` | `2484.82` | `7647.82` |
| **B** | `on` | `0` | `16` | `173.662` | `283.7` | `172.229` | `2489.62` | `7640.60` |
| **C** | `on` | `1536` | `16` | `173.982` | `284.0` | `173.278` | `1039.82` | `7941.44` |
| **D** | `on` | `0` | `32` | `172.920` | `282.5` | `172.338` | `2468.01` | `7668.39` |
| **E** | `on` | `1024` | `32` | `172.543` | `281.6` | `172.964` | `975.26` | `7966.28` |
| **F** | `on` | `1536` | `32` | `174.345` | `283.2` | `174.169` | `1048.67` | `7942.28` |
| **G** | `on` | `3072` | `32` | `173.009` | `281.9` | `173.003` | `1180.64` | `7746.24` |

### Interpretation & Scientific Caveats

- **Matched-chunk wall-clock deltas (Profiler OFF)**: At `16 MiB`, **C vs B** was `+0.320 s` (`+0.18%`). At `32 MiB`, **E vs D** was `-0.377 s` (`-0.22%`), **F vs D** was `+1.425 s` (`+0.82%`), and **G vs D** was `+0.089 s` (`+0.05%`). With one profiler-off observation per configuration, these runs do **not** establish a repeatable DiT speedup on `2× Tesla T4`. **`TELA_TP_FC2_OVERLAP` therefore remains `off` by default** as an experimental opt-in flag.
- **What `AR2` measures under overlap**: The rank-0 `AllReduce #2` interval covers only the exposed final compute-stream wait when overlap is enabled. Its mean fell by **`-58.2%`** (`C vs B`, `2489.62 -> 1039.82 ms/step`) and **`-60.5%`** (`E vs D`, `2468.01 -> 975.26 ms/step`). This confirms chunked overlap moved the majority of AR#2 wait off the final barrier, while total transfer time and exact PCIe hidden fraction remain separate metrics.
- **Profiled Step 2 decomposition (`prof-03-C` vs `prof-02-B`, `+131.36 ms` step wall)**: `AR#2` `-1512.76 ms`, `QKV GEMM` scope `+811.08 ms`, `AR#1` `+676.60 ms`, `Total MLP` `+368.88 ms`, `Dense + OutProj` `-230.01 ms`, and `Unaccounted Strm` `+12.65 ms` (these six intervals sum to `+126.44 ms`, leaving `+4.92 ms` outside them). Note that the `QKV GEMM` scope covers the full `forward_slice()` call (including input prep and any LoRA), and `Unaccounted Strm` cannot isolate host launch overhead alone.
- **Unconfirmed hypotheses for why overlap broke even on `2× T4`**: Power limiting (70W T4 TDP), thermal throttling, GPU 0 vs GPU 1 clock/thermal imbalance (`GPU 1` compute trailed `GPU 0` by `1.46 s/step` in `B` and `2.14 s/step` in `C`), HBM/L2 contention, and smaller-chunk `:branch` LoRA overhead (`250 -> 600` calls/step, directly observed in `Total MLP` and partially recovered by `3072` rows in `G`) remain candidate factors. Follow-up investigation should run warm interleaved `B-C-C-B` trials recording per-GPU clocks, power, temperatures, and NVIDIA `Clock Event Reasons` counters, reverse GPU assignment, and add a `1536`-row overlap-OFF control group (`Group H`) to separate chunk-size impact from scheduling. Desktop dual-GPU behavior (e.g., 3090/4090/5090) should not be assumed without direct testing.
- **Historical cross-version context**: Compared descriptively to the earlier `v0.3.0-beta.1` `host_exchange` result (`187.42 s` DiT), Group B's `173.662 s` represents a **`-7.34%`** reduction (and `197.63 s -> 173.662 s`, `-12.13%` vs `v0.1.1 host_bounce`). Because those runs occurred in separate Kaggle sessions, treat this as historical context rather than a same-session cross-version A/B. (`wall-01-A`'s `347.3 s` CLI time is an expected cold-cache outlier due to initial Qwen3-VL text encoding; `prof-02-B` `[tela:perf]` internal `total=274.89 s` excludes outer Python wrapper overhead captured in `cli_s=281.4 s`.)

### Decoded Output Parity (Physical `2× Tesla T4`)

All **14/14** renders (`wall-01-A`..`wall-07-G` and `prof-01-A`..`prof-07-G`) matched identical decoded video and float32 PCM digests (`video_equal=True`, `pcm_equal=True`, `0` profiler warnings, `overlapped_ar=400` on all overlapped diagnostic runs). Raw latents, other seeds/lengths, and physical Windows dual GPUs were outside this comparison.

- Decoded video SHA-256: `0d5b65b14df2bddb4ddb4f186edef2cb5fd2ccb359078d1eed22cf70fbac49c8`
- Decoded PCM (`f32le`) SHA-256: `47e95b3ab51e8d3cbebd7b8096b554d4a648236f27ea6e329612d0f0f8973e2e`

