# ComfyUI-Tela-H3-2GPU-Rollback

[中文文档](./README_CN.md) · [Usage Guide (ZH)](./docs/USAGE_CN.md) · [Infinite Canvas Integration](./integrations/infinite-canvas/README.md) · [Kaggle 2× T4 Evaluation](./kaggle/README.md)

Zero-NCCL 2-GPU **TP2 (Megatron Tensor Parallelism) + SP2 (Ulysses Sequence Parallelism) + Native Dual-GPU Parallel INT8 Video VAE** patch and prebuilt binaries for [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (`v0.5.24`, `sm_75 / 86 / 89 / 120`), paired with a standalone ComfyUI bridge (`ComfyUI-Tela-H3-Bridge`) for unmodified [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector) featuring pure-latent DiT RPC (`POST /v1/h3/eval`), remote dual-GPU Video VAE decode (`POST /v1/h3/vae_decode`), and an **all-in-one pure-latent Continue / 17-Frame Rollback / Bidirectional A→B Shot Bridge node** (zero VAE re-encoding).

---

## Overview

| Workflow Graph (Backend Switch & Rollback Branch) | Rollback Node (Inline Preview & Trimmed MP4 Export) |
| :---: | :---: |
| ![Workflow](./docs/images/workflow_overview.png) | ![Rollback Node](./docs/images/rollback_inline_export.png) |

| 3-Shot Continuation (`107f + 102f + 102f = 311f`, `12.96 s`) | Boundary Continuity (Shot 1 `f104–f106` / Shot 2 `f107–f109`) |
| :---: | :---: |
| ![3-Shot Overview](./docs/images/demo_3shots_13s_overview.png) | ![Boundary Frames](./docs/images/rollback_seam_6frames.png) |

---

## Architecture (v0.5.1)

```text
ComfyUI (Stock Songssx/ComfyUI-MiniMaxH3-TimelineDirector)
├── [UNETLoader -> LoRA -> Attention] ──(lazy)──> [TelaH3RemoteModelLoader] (TP2 / SP2 / Split / Native)
├── [Video VAELoader] ──────────────────────────> [TelaH3RemoteVAEProxy]    (1-GPU / 2-GPU Parallel INT8 VAE)
├── [MiniMaxH3TimelinePlanner] ──> [MiniMaxH3LatentContinueBridge] (Fresh OFF / Continue·17f Rollback / A→B Bridge)
│                                         │
│                                         v
│                          MiniMaxH3FiniteSegmentVideoSampler
│                                         │
│                                         v
│                                [MiniMaxH3Archive17F] ──> SaveVideo
│
│  HTTP 127.0.0.1:8765  (POST /v1/h3/eval + POST /v1/h3/vae_decode + POST /free)
v
tela serve (--tp-devices 0,1 or --sp-devices 0,1, --preload-codecs off, --video-vae-decode ...)
├── TP2 (<20 GiB pairs default): 56->28 heads + 14336->7168 FFN (~10.5 GB/GPU, 50/50 resident)
├── SP2 (>=20 GiB pairs heuristic): half-sequence split + AllGather/AllToAll (-58.3% theoretical activation volume, bit-exact vs 1-GPU)
├── PeerChannel: auto CUDA P2P probe -> non-P2P defaults to host_exchange (16 MiB full-duplex) + Gate fusion
└── ViT3DDecoder: contiguous 2-GPU temporal parallel decode (5f FP16 seam blend, max_abs=0 vs 1-GPU)
```

---

## v0.5.1 Default Policies & Practical Tips

### 1. Hardware-Adaptive Defaults (Out of the Box)

| Hardware Topology | Parallel Mode (`auto`) | Non-P2P Comm (`auto`) | LoRA Mode (`auto`) | Spark & SM75 Kernels | Video VAE (`TelaH3RemoteVAEProxy`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Single GPU** (e.g. 2080 Ti 22G / 3090 / 4090 / 5090) | Single GPU 0 | — | **`fold` (FP32 exact fold + `.telafold` cache)** | ON (SM75 auto enables 16 KiB Spark + optimized INT8 GEMM) | Tela native C++ INT8/FP16 VAE |
| **Dual GPU ≥ 20 GiB** (2× 2080 Ti 22G / 3090 / 4090 / 5090) | **SP2 Sequence Parallel** (ComfyUI managed auto policy; `-58.3%` theoretical volume, physical 2× T4 micro-bench `host_exchange -53.7%` / `p2p -58.2%`; standalone PS1 launcher uses TP2) | **`host_exchange` + Gate fusion** | **`branch`** (BF16 bypass, bit-exact baseline) | ON | **Tela 2-GPU temporal parallel decode** (`max_abs=0`) |
| **Dual GPU 15–16 GiB** (2× T4 / 4060 Ti 16G / 4080 16G) | **TP2 Tensor Parallel** (`50/50` weight residency under tested 2× T4 workload) | **`host_exchange` + Gate fusion** | **`branch`** (BF16 bypass, bit-exact baseline) | ON | **Tela 2-GPU temporal parallel decode** (`max_abs=0`) |
| **Heterogeneous Pair** (e.g. 4090+3060 / 5090+3090) | **Split Mode** (Main GPU DiT, Aux GPU CLIP+VAE) | — | **`fold` (FP32 + cache)** | ON | Bypassed by default when isolated (keeps DiT hot) |

> **Operational Notes**:
> 1. **Dual-GPU Fixed Turbo LoRA Batch Speedup (`lora_mode = fold`)**: Dual-GPU `auto` intentionally defaults to `branch` (zero re-quantization drift, fast cold start, no ~19.5 GiB disk cache). For repeated batch runs on a fixed base + Turbo 8-step LoRA, switch `lora_mode` to **`fold`** for an extra **~12%–13%** E2E speedup (first run builds `.telafold` disk cache; subsequent restarts hit cache in ~25 s). Pre-fused checkpoints (with `LoraLoaderModelOnly` bypassed) run at full speed under `auto`.
> 2. **Tiered Host `--ram-budget` & Windows WDDM Single-GPU Tip**: When the spill disk has **≥ 24 GiB free**, managed `tela serve` automatically tiers `--ram-budget` by host RAM — `> 72 GiB`: unlimited, `48–72 GiB` (64 GB hosts): **`12gb`** (prevents high-res streaming NVMe thrashing), `< 48 GiB` (32 GB hosts): **`4gb`** (auto-budget is skipped if `< 24 GiB` free), overridable via `TELA_RAM_BUDGET` (`off` / `16gb` / etc.). On a Windows display-driving single GPU running 10 s 2-pass SelfLift, avoid keeping multiple HD preview players open in the browser; if WDDM shared-memory paging occurs, set `TELA_VRAM_BUDGET` (e.g. `20gb` / `20480mb`) to reserve display headroom.
> 3. **Step Count Pairing**: Use **`12` steps** (`8` low-res + `4` high-res) with TimelineDirector 2-pass SelfLift enabled; switch to **`8` steps** for single-pass Turbo LoRA generation.
> 4. **v0.5.1 Maintenance Refinements**: Eliminates redundant single-batch `torch.cat` in `TelaH3RemoteVAEProxy` (`~3.01 GB` / `~4.48 GB` FP32 allocation avoided at 243f / 362f 768p) and reduces HTTP/safetensors copies via `readinto` + `torch.frombuffer` while keeping **100% bit-exact U8/F32 parity** (`div_(255.0)`); fixes `p2p-bench` Linux `WDDM` label; adds VRAM hook diagnostics, per-step `attn=dense|spark` logging, and an opt-in experimental `TELA_SPARK_PASS2_SKIP_DENSE=1` flag (default OFF). [Details & 2× 4090 D Report](./docs/V051_4090D_BENCHMARK.md)

### 2. Unified Pure-Latent Controller (`MiniMaxH3LatentContinueBridge`)

Pre-wired in [`examples/director_2pass_tela_continue_bridge_workflow.json`](./examples/director_2pass_tela_continue_bridge_workflow.json) (all legacy `MiniMaxH3Rollback17F`, `MiniMaxH3RollbackContinuePlan`, and standalone `Prepare`/`Splice` nodes remain registered for backward compatibility):
- **`off`**: Normal fresh shot (zero-overhead passthrough, skips rollback preview `SaveVideo`).
- **`continue_17f`**: Direct continuation (`trim_a_steps_17f = 0`) or `N × 17`-frame lossless rollback (`≥ 1`), with inline preview, cut-frame seek, and one-click `✂ Export Cut` (`cut_stream_` H.264 packet-hash matching).
- **`bidirectional_bridge` (A→B)**: Dual side-by-side preview of Shot A (tail anchor) & Shot B (head anchor), directly reusing raw AV latents on both ends without VAE re-encoding. Default `full_spliced` outputs `A_prefix + bridge + B_suffix` in one decode pass (in our 175-frame test sample, the inspected A/B preserved intervals matched independently decoded Shot A/B at `PSNR = ∞ dB`; immediate transition seam frames still warrant visual evaluation), compatible with both 1-pass and 2-pass SelfLift and 2-GPU parallel VAE. `bridge_trimmed` is an export-only middle transition mode for external NLEs.
- **Anchor & Guard Rules**: Default **`22f (7 tok)`** anchor (~0.92 s context; `≥ 56f` bridge, best `73f/90f`); **`39f (12 tok)`** long-context requires `≥ 90f` bridge (best `107f/124f` or 10 s); **`5f (2 tok)`** compact. Shot A and Shot B must share identical spatial resolution and have `MiniMaxH3Archive17F` archives, with TimelineDirector set to `1` segment.

---

## Quality Impact Matrix (Bit-Exact Lossless vs. Approximate)

| Optimization | Visual / Audio Impact | Verified Parity Metric | Notes & Override |
| :--- | :---: | :--- | :--- |
| **`host_exchange` + Gate Fusion (M2.3-A) + Opt-In FC2 Overlap (M2.3-B)** | **None (Bit-Exact)** | Video `PSNR = ∞ dB`, Audio `max_abs = 0` | Pure transport & lossless epilogue fusion; `host_exchange` default on non-P2P. |
| **SM75 Spark `16 KiB` SMEM Kernel (M1)** | **None (Bit-Exact)** | Video `PSNR = ∞ dB`, Audio `max_abs = 0` | Identical block selection & INT8 math; override `TELA_SM75_SPARK_MODE=baseline`. |
| **SM75 INT8 MMA GEMM `v2_auto` (M2)** | **None (Bit-Exact)** | Video `PSNR = ∞ dB`, Audio `max_abs = 0` | Double-buffered pipeline + L2 swizzle; override `TELA_SM75_GEMM_MODE=baseline`. |
| **SM75 `:branch` LoRA Kernel Opt (M2.4)** | **None (Bit-Exact)** | Video & audio bit-identical | Shared-memory & pipeline optimization; override `TELA_SM75_LORA_OPT=off`. |
| **SP2 Dual-GPU Sequence Parallel (M2.5 + Symmetric Reblock Cache)** | **None (Bit-Exact vs 1-GPU)** | **100% identical MP4 SHA-256** vs single GPU | Preserves per-head & MLP reduction order identically to 1-GPU. |
| **Weight Borrowing `/free` & `.telafold` Cache & RAM Tiers (M2.7)** | **None (Bit-Exact)** | **Identical MP4 SHA-256** across cold/warm/`/free` | Pure weight lifecycle & disk cache; override `TELA_FOLD_CACHE=off`. |
| **Native 2-GPU Parallel INT8 Video VAE (M2.8)** | **None (vs 1-GPU Tela VAE)** | U8 & F32 **`max_abs = 0`**, byte-identical MP4 | Exact 5-frame temporal blend order; override `TELA_VAE_PARALLEL=0`. |
| **17f Rollback & Bidirectional A→B Pure-Latent Splice (A/B regions)** | **Preserves Quality** | Inspected A/B intervals in 175f test sample **`PSNR = ∞ dB`** (seam frames evaluated separately) | Directly reuses raw latents; eliminates MP4→RGB→VAE generational loss. |
| **TP2 Tensor Parallel vs 1-GPU** | **Same quality tier, minor numeric drift** | PSNR `34.35 dB` / SSIM `0.950` vs 1-GPU | Cross-GPU AllReduce BF16 rounding / reduction order variance; use `parallel_mode = sp2` for 1-GPU bit-exactness. |
| **`spark = on` Sparse Attention vs `spark = off` Dense** | **Negligible approximation** | 5 s 672p PSNR `40.46 dB` / SSIM `0.9791` vs Dense | Top-K 20% sparse blocks (~1.5×–1.8× faster); set `spark = off` for exact Dense. |
| **`lora_mode = fold` (FP32 Fold) vs `branch` (BF16 Bypass)** | **Visible detail / audio trajectory shift** | PSNR `19.5–21 dB` vs `branch` (legacy BF16 bug was `14.3 dB`); audio cosine varies per seed | Folding into INT8 incurs one re-quantization step. FP32 accumulation fixes legacy blur/artifacts and preserves subject fidelity, while fine background details & audio waveform can shift. Use **`branch`** (2-GPU default) when strict parity matters most. |

---

## Benchmarks

### 1. Physical `2× Tesla T4` Progression (`1184×672, 73f, 8 steps, Turbo LoRA 0.75`, `host_exchange 16 MiB`)

| Milestone / Config | Parallel & LoRA Mode | Residency | DiT | End-to-end | `/free` Time & Spill | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `v0.3.0-beta.1` Baseline | TP2 `:branch` (`host_bounce`) | `50/50` | `197.63 s` | `303.89 s` | — | Initial comm baseline |
| `v0.3.0-beta.1` | TP2 `:branch` (`host_exchange`) | `50/50` | `187.42 s` | `294.04 s` | — | `-41%` comm, `PSNR = ∞` |
| `v0.4.0-beta.1` | TP2 `:branch` (SM75 M1+M2+Gate) | `50/50` | `173.66 s` | `283.7 s` (CLI) | — | Cross-session historical reference |
| `v0.5.0` M2.5/M2.7 | TP2 `:branch` (`tela serve` warm) | `50/50` | `177.26 s` | `211.79 s` | `1.12 s` / `0 MiB` | Strict accuracy baseline |
| `v0.5.0` M2.5/M2.7 | SP2 `:branch` (`tela serve` warm) | `37/50` | `175.55 s` | `211.00 s` | `0.85 s` / `0 MiB` | `-43.2%` comm, bit-exact vs 1-GPU |
| **`v0.5.0` M2.7** | **TP2 FP32 `:fold` + `.telafold`** | **`50/50`** | **`150.80 s`** | **`186.69 s`** | **`1.34 s` / `0 MiB`** | **`-25.1 s` (`-11.9%`) vs TP2 `:branch`** |
| **`v0.5.0` M2.7** | **SP2 FP32 `:fold` + `.telafold`** | **`40/50`** | **`147.26 s`** | **`184.19 s`** | **`0.77 s` / `0 MiB`** | **`-26.8 s` (`-12.7%`) vs SP2 `:branch`** |
| **`v0.5.0` M2.8** | **TP2 FP32 `:fold` + 2-GPU VAE** | — | **`144.49 s`** | **`164.06 s`** | — | **Decode `29.07s -> 15.11s` (`1.92×`), 4/4 byte-identical MP4 SHA-256** |
| **`v0.5.0` M2.8** | **SP2 FP32 `:fold` + 2-GPU VAE** | — | **`141.87 s`** | **`162.57 s`** | — | **Decode `30.28s -> 15.01s` (`2.02×`), 4/4 matching MP4 hashes within SP2** |

- **M2.8 on two Tesla T4s (Linux, 1184×672, 73 frames, 8 steps, FP32 Fold).** Switching from one to two VAE devices reduced render wall time from 180.69 to 164.06 s with TP2 and from 178.63 to 162.57 s with SP2. Each configuration had one warm run after one initial request. These times exclude startup. Earlier milestones used different settings.
- **Standalone VAE, DiT parked.** The 73-frame U8 server time fell from 31.11 to 17.44 s (1.78×, median of three). F32 fell from 31.14 to 16.96 s (1.84×, one run). The first 39-frame U8 call after release was slower on two GPUs (21.80 vs 17.46 s). [Full results](./docs/V050_M28_VAE_PARALLEL.md)

### 2. Physical `2× RTX 4090 D` (SM89 / Linux / CUDA P2P) — Full ComfyUI 768p 2-Pass Workflow

Measured with the official unified workflow (`1344×768` 768p, 2-Pass SelfLift `8+4=12` steps, Spark ON, Audio ON, Turbo 768p LoRA `0.75`, INT8 Video VAE, ComfyUI `v0.50.0` with native `spark-attn` active):

- **`p2p-bench` Interconnect**: Bidirectional CUDA P2P (`205 MiB` AllReduce `11.20 ms` / `19.20 GB/s` uni), `peer_mismatch = 0`; TP2 vs SP2 per-layer comm (`20000×5376, p2p`) drops from `24.28 ms` to **`9.92 ms` (`-59.2%`)**.
- **End-to-End ComfyUI Results**:

| Case / Config | Run (Seed) | Residency | Pass 1 | Pass 2 | 2-GPU VAE (Server / Wall) | Total Wall |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **10s (`243f`)** Native 1× 4090 D | `r0` (`20261202`) | — | `21.0 s` | `50.0 s` | Native | **`148.83 s`** |
| **10s** Tela `TP2 :branch` | `r1` (`20261203`) | `50+50` | `27.33 s` | `60.72 s` | `6.64 s` / `11.14 s` | `154.83 s` |
| **10s** Tela `SP2 :branch` (`auto`) | `r1` (`20261203`) | `50+50` | `27.09 s` | `50.07 s` | `8.72 s` / `13.46 s` | **`139.29 s`** (`-15.54 s` vs TP2) |
| **10s** Tela **`SP2 :fold`** | `r1` (`20261203`) | `50+50` | **`17.29 s`** | **`42.94 s`** | `6.92~10.13 s` / `11.38~14.81 s` | **`123.30 s`** (`-25.53 s / -17.2%` vs Native) |
| **15s (`362f`)** Native 1× 4090 D | `r0` (`20261202`) | — | `35.0 s` | `88.0 s` | Native | **`221.06 s`** |
| **15s (`362f`)** Tela **`SP2 :fold`** | `r0` (`20261202`) | `50+50` | **`25.46 s`** | **`77.03 s`** | **`11.02 s` / `17.54 s`** | **`188.42 s`** (same seed, `-32.64 s / -14.8%` vs Native) |

> Notes: Measured on Linux with hardware P2P (not directly equivalent to non-P2P Windows WDDM). On 10s, `r0` (`20261202`) and `r1` (`20261203`) differ by seed +1, and no single-GPU `1× 4090 D Tela Fold` control was run, so gains vs. ComfyUI Native combine engine/Fold and 2-GPU SP2 effects. Initial `10s SP2 Fold r0` cold run including startup and `.telafold` build took `257.50 s` (`134.20 s` delta vs `r1`). [Full 4090 D Report](./docs/V051_4090D_BENCHMARK.md)

### 3. Single-GPU `RTX 2080 Ti 22 GB` Reference

- **SM75 M1+M2 Ablation (`1184×672, 129f, 8 steps`, Profiler OFF)**: Baseline DiT `173.4 s` / Total `203.6 s` → Combined default **`156.7 s` (`-9.6%`) / `185.3 s` (`-9.0%`)**, video `PSNR = ∞ dB`, audio `max_abs = 0`.
- **ComfyUI TimelineDirector 10 s `1184×672` 2-Pass SelfLift (`243f`, `8+4` steps, 1 Ref Image + Audio, Turbo LoRA `0.75`)**:
  - `.telafold` cache hit startup: **`24.8 s`** (vs `120.0 s` initial fold);
  - With tiered `--ram-budget 12gb` (64 GB default) + `TelaH3RemoteVAEProxy` (`32.1 s` for 243f): Shot 2 lossless continuation E2E **`406.05 s` (`6m 46s`)**.
- **Bidirectional Pure-Latent Bridge E2E (`--sp-emulate 2`, `22f` dual anchors, `73f` bridge -> `175f` spliced decode)**: Inspected preserved intervals (`A_prefix 0..50`, `A_anchor 51..67`, `B_anchor 107..123`, `B_suffix 124..174`) achieved **`PSNR = ∞ dB`** vs independently decoded Shot A/B (immediate seam frames `68..72` and `102..106` are not part of that metric and require visual review).

---

## Hardware Support

> **Dual-GPU Guidance**: Matching GPU pairs run TP2 (`<20 GiB`) or SP2 (`>=20 GiB`) automatically; heterogeneous pairs (`4090 + 3060`, etc.) run Split Mode via `TelaH3SplitDeviceBind`. Run `p2p-bench.exe --diag --markdown` to measure effective PCIe bandwidth on your motherboard.
>
> **Windows Prebuilt Runtime Requirements**: Prebuilt `tela.exe` links dynamically against **CUDA 13 (`cublasLt64_13.dll`)** and **Microsoft Visual C++ 2015–2022 Redistributable (x64)**. Works out of the box with PyTorch `cu130+` or CUDA Toolkit 13.x; on CUDA 12 setups, install `pip install nvidia-cublas` (CUDA 13) or CUDA Toolkit 13.x (`backend = auto` warns and falls back cleanly to native ComfyUI if missing).

| Target | Supported Architectures | Excluded Architectures |
| :--- | :--- | :--- |
| Prebuilt `tela.exe` / `tela.dll` | `sm_75`, `sm_86`, `sm_89`, `sm_120` (RTX 20/30/40/50, T4, A5000, A40, L4, L40S) | `sm_70` (V100), `sm_61` (P40), `sm_80` (A100, upstream gate) |
| `ComfyUI-Tela-H3-Bridge` (`backend = native`) | All ComfyUI-supported CUDA GPUs | None (archival, rollback & A→B bridging do not require `tela.exe`) |

---

## Installation

1. Install upstream [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector) into `ComfyUI/custom_nodes/`.
2. Copy `comfyui-bridge/ComfyUI-Tela-H3-Bridge/` into `ComfyUI/custom_nodes/`.
3. For Tela / dual-GPU acceleration, extract `tela.exe` from [Releases](../../releases) into:
   ```text
   ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe
   ```
4. Restart ComfyUI and load the unified v0.5.0 workflow [`examples/director_2pass_tela_continue_bridge_workflow.json`](./examples/director_2pass_tela_continue_bridge_workflow.json) (legacy [`examples/director_2pass_tela_rollback17f_workflow.json`](./examples/director_2pass_tela_rollback17f_workflow.json) remains fully supported).
5. For open-source infinite-canvas frontends, see [`integrations/infinite-canvas/README.md`](./integrations/infinite-canvas/README.md).

---

## Repository Layout

```text
├── README.md / README_CN.md
├── LICENSE
├── .github/workflows/build-binaries.yml
├── docs/
│   ├── USAGE_CN.md
│   ├── V040_*.md / V041_*.md / V050_*.md
│   └── images/
├── tela-patch/
│   ├── LICENSE-BUSL-1.1
│   ├── NOTICE.md
│   └── tela_2gpu_tp_eval.patch          # 68 files on upstream 3fe81c8
├── comfyui-bridge/ComfyUI-Tela-H3-Bridge/
│   ├── __init__.py
│   ├── tela_bridge.py                   # TP2 / SP2 / Split / Remote VAE Proxy
│   ├── split_device.py                  # Heterogeneous Split Aux GPU binder
│   ├── rollback_17f.py                  # 17f archive, rollback & Director hooks
│   ├── bidirectional_bridge.py          # Unified Continue/Bridge + standalone Prepare/Splice
│   ├── canvas_bridge.py
│   └── js/h3_rollback_picker.js         # Mode tabs, dual A/B preview & visual gallery
├── examples/
│   ├── director_2pass_tela_continue_bridge_workflow.json
│   └── director_2pass_tela_rollback17f_workflow.json
├── integrations/infinite-canvas/
├── scripts/
└── kaggle/
```

---

## License

- `tela-patch/` and precompiled binaries: **BUSL-1.1**, derived from [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (`3fe81c80`). See [`tela-patch/LICENSE-BUSL-1.1`](./tela-patch/LICENSE-BUSL-1.1).
- `comfyui-bridge/`, `examples/`, `scripts/`, `kaggle/`, CI, and documentation: **MIT**. See [`comfyui-bridge/ComfyUI-Tela-H3-Bridge/LICENSE`](./comfyui-bridge/ComfyUI-Tela-H3-Bridge/LICENSE).
