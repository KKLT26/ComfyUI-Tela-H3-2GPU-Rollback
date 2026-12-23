# v0.4.0-perf Milestone 2.3-A: P1 Nested Timer Crash Fix + `host_exchange` AllReduce #2 / MLP Gate Fusion

> Branch: `feat/v0.4.0-perf` (`main` stays on `v0.1.1` @ `151e660`; `feat/v0.3.0` stays on `v0.3.0-beta.1` @ `2ad727c`).

## 1. P1 Bug Fix & Telemetry Corrections

### A. Fixed `PeerChannel` Nested Timer Overflow Crash (`peer_comm.{h,cu}`)
- **Root Cause**: Each `host_exchange` / `host_pipeline` AllReduce allocated 3 timer slots (`allreduce`, `d2h`, `h2d`). On iteration 342 (`341 × 3 = 1023`, `342 × 3 = 1026 > 1024`), the outer `allreduce` timer took slot 1023, and the inner `d2h` timer triggered `flush_timing()` while slot 1023 had not yet recorded `t_end_`, crashing in `cudaEventElapsedTime` with `cudaErrorNotReady` (exit code `-1073740791`).
- **Fix**:
  - Added `reserve_timer_slots(int needed, cudaStream_t s0)` invoked strictly at top-level entry of `allreduce_bf16`, `allreduce_bf16_gate`, and `broadcast_0_to_1` before opening any timer.
  - Added `active_timers_` and per-slot `t_closed_` guards: `begin_timer` never flushes while `active_timers_ > 0`, and `flush_timing` skips any unclosed slot.
- **Verified on RTX 2080 Ti (`p2p-bench.exe --emulate --rows 17 --cols 128 --chunk-mb 1`)**:
  - `host_exchange --iters 341`: `rc=0`, `max_err=0`, `peer_mismatch=0`, `avg=0.234 ms`
  - `host_exchange --iters 342`: `rc=0`, `max_err=0`, `peer_mismatch=0`, `avg=0.236 ms`
  - `host_exchange --iters 343`: `rc=0`, `max_err=0`, `peer_mismatch=0`, `avg=0.249 ms`
  - `host_exchange --iters 1000`: `rc=0`, `max_err=0`, `peer_mismatch=0`, `avg=0.089 ms`
  - `host_pipeline --iters 345`: `rc=0`, `max_err=0`, `peer_mismatch=0`, `avg=0.182 ms`

### B. Telemetry & Doc Corrections (`h3_profiler.cpp`, `V040_M2_BENCHMARK.md`)
- Replaced misleading `Duplex Overlap` calculation in Layer 4 with honest `DMA Spans (g0): D2H=... ms | H2D=... ms (stream spans incl. sync waits)`.
- Corrected `V040_M2_BENCHMARK.md` to state that video/audio parity verifies decoded outputs (129f video + 376,000 audio PCM samples) and does not by itself claim separate raw latent verification, and anchored the M2 headline to the fair Profiler-OFF `A vs D` comparison (**DiT -9.6%, Total -9.0%**).

---

## 2. M2.3-A: `host_exchange` AllReduce #2 + MLP Residual Gate Fusion

### Architecture (`peer_comm.{h,cu}`, `dit.cpp`)
- **Scoped strictly to `PeerMode::host_exchange`** (`host_bounce`, `host_pipeline`, `p2p`, `emulate` remain untouched and fall back cleanly).
- **Independent runtime toggle**: `TELA_TP_AR_GATE_FUSE=auto|on|off` (default `auto` -> ON when `mode == host_exchange`).
- **Exact bit-for-bit BF16 rounding**:
  ```cpp
  const __nv_bfloat162 ysum = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
  const float2 fys = __bfloat1622float2(ysum);
  const float2 fh  = __bfloat1622float2(hp[i]);
  hp[i] = __floats2bfloat162_rn(fmaf(fys.x, gv[2 * i], fh.x), fmaf(fys.y, gv[2 * i + 1], fh.y));
  ```
- **Why it helps**:
  1. Eliminates writing and re-reading the full `y_sum` tensor (`2 × 205 MiB = 410 MiB/layer`, `~20.5 GiB/GPU/step` across 50 layers) in HBM.
  2. Eliminates one `run_with_peer()` dual-GPU thread dispatch per block (50 handshakes/step).
  3. Because `y0`/`y1` are read-only during fused gate, each rank's compute stream only waits on peer H2D (`ev{0,1}_h2d_p1_[slot]`), not its own D2H; the exit fence ensures both own D2H and peer H2D complete before the next block overwrites `y0`/`y1`.
  4. Handles both `row_mod != nullptr` (`gate_rows` semantics) and `ranges` with uncovered gap rows (`gate` semantics), and executes only after `run_block_tp_mlp` (including any FC2 `:branch` LoRA) completes.

### Verification Results (RTX 2080 Ti)

#### 2.1 Bit-Exact Microbenchmark (`p2p-bench.exe --test-gate-fuse --emulate`)

| Test Case | Shape | Chunk | `bit_mismatch` | `peer_mismatch` | `max_err` | Avg Latency |
|---|---|---:|---:|---:|---:|---:|
| `row_mod` (non-divisible) | `1001 × 5376` | 1 MiB | **0** | **0** | **0** | 2.513 ms |
| `ranges_with_gap` (non-divisible) | `1001 × 5376` | 1 MiB | **0** | **0** | **0** | 2.559 ms |
| `row_mod` (H3 scale) | `20000 × 5376` | 16 MiB | **0** | **0** | **0** | **40.926 ms** |
| `ranges_with_gap` (H3 scale) | `20000 × 5376` | 16 MiB | **0** | **0** | **0** | **40.977 ms** |
| Reference plain `host_exchange` (no Gate) | `20000 × 5376` | 16 MiB | — | **0** | **0** | 41.033 ms |

All 107,520,000 BF16 elements matched the unfused CPU/GPU reference bit-for-bit (`0` mismatches) while absorbing the entire MLP Residual Gate kernel inside the `host_exchange` pipeline.

#### 2.2 Real H3 `--tp-emulate 2` A/B (`TELA_TP_AR_GATE_FUSE=off` vs `on`, `1184×672, 73f`)

| Workload | `AllReduce #2 + Gate` (OFF) | `AllReduce #2 + Gate` (ON) | Delta / Step | Video Parity (`ffmpeg PSNR`) | Audio Parity (`194,666` f32 PCM) |
|---|---:|---:|---:|---|---|
| Fused ckpt (`--qkv-chunk off`, Step 1 / Step 2) | `1832.6 + 88.3 = 1920.9 ms`<br>`1822.4 + 93.2 = 1915.7 ms` | **`1840.0 + 0 = 1840.0 ms`**<br>**`1822.9 + 0 = 1822.9 ms`** | **-80.9 ms**<br>**-92.8 ms** | **`inf dB`** ✅ | `max_abs=0, bit_exact=True` ✅ |
| `:branch` LoRA (1 step, `FC2 LoRA = 438–457 ms`) | `1811.9 + 95.5 = 1907.4 ms` | **`1814.2 + 0 = 1814.2 ms`** | **-93.2 ms** | **`inf dB`** ✅ | *(audio=none)* |

> **Honest scope note**: The above end-to-end runs used single-GPU `--tp-emulate 2` with `host_exchange`. True physical dual-GPU (`2× Tesla T4` / Windows dual-GPU) wall-clock savings (including elimination of 50 dual-thread `run_with_peer` dispatches per step) will be measured together with M2.3-B (FC2 chunked compute-communication overlap).
