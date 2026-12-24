# ComfyUI-Tela-H3-2GPU-Rollback

[中文文档](./README_CN.md) · [Usage Guide (ZH)](./docs/USAGE_CN.md) · [Infinite Canvas Integration](./integrations/infinite-canvas/README.md) · [Kaggle 2× T4 Evaluation](./kaggle/README.md)

Zero-NCCL 2-GPU Megatron tensor parallelism for [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (`v0.5.24`, `sm_75 / 86 / 89 / 120`) and a standalone ComfyUI bridge (`ComfyUI-Tela-H3-Bridge`) supporting pure-latent DiT execution (`POST /v1/h3/eval`), 17-frame latent rollback (bypassing VAE re-encoding), and multi-segment continuation for [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector).

---

## Overview

| Workflow Graph (Backend Switch & Rollback Branch) | Rollback Node (Inline Preview & Trimmed MP4 Export) |
| :---: | :---: |
| ![Workflow](./docs/images/workflow_overview.png) | ![Rollback Node](./docs/images/rollback_inline_export.png) |

| 3-Shot Continuation (`107f + 102f + 102f = 311f`, `12.96 s`) | Boundary Continuity (Shot 1 `f104–f106` / Shot 2 `f107–f109`) |
| :---: | :---: |
| ![3-Shot Overview](./docs/images/demo_3shots_13s_overview.png) | ![Boundary Frames](./docs/images/rollback_seam_6frames.png) |

---

## Architecture

```text
ComfyUI (Stock Songssx/ComfyUI-MiniMaxH3-TimelineDirector)
├── [UNETLoader -> LoRA -> Attention] ──(lazy)──> [TelaH3RemoteModelLoader]
│                                                        │
│                                                        v
│                                         MiniMaxH3FiniteSegmentVideoSampler
│                                                        │
│                                                        v
│                                               [MiniMaxH3Archive17F] ──> SaveVideo
│                                                        │
│                                                (optional -17f * k)
│                                                        v
│                                               [MiniMaxH3Rollback17F]
│                                                 ├── Trimmed MP4 + Cut Cache
│                                                 └── LATENT ──> [RollbackContinuePlan]
│
│  HTTP 127.0.0.1:8765  (POST /v1/h3/eval, safetensors payload)
v
tela serve --tp-devices 0,1 --preload-codecs off
├── GPU 0: 28 attn heads, 7168 FFN, :branch LoRA (~10.5 GB weights)
├── GPU 1: 28 attn heads, 7168 FFN, :branch LoRA (~10.5 GB weights)
└── PeerChannel AllReduce (CUDA P2P / NVLink -> Pinned Host Bounce fallback)
```

---

## Technical Specifications

### Tensor Parallel Engine (`tela-patch/`)
- **Transport (`PeerChannel`)**: Cross-platform Windows/Linux AllReduce without NCCL (`native/src/kernels/common/peer_comm.{h,cu}`). Automatically probes direct CUDA P2P with a non-throwing 256 B round-trip self-test, and provides three non-P2P pinned host transports selectable via `--tp-transport` / `TELA_TP_TRANSPORT` and `--tp-chunk-mb` / `TELA_TP_CHUNK_MB`: `host_bounce` (classic 4-hop default), `host_pipeline` (chunked RS+AG pipeline), and **`host_exchange` (2-hop full-exchange chunked full-duplex pipeline with dedicated D2H/H2D streams — measured `1.64×` faster than `host_bounce` and `1.07×` faster than PCIe PHB direct `p2p` on physical `2× Tesla T4`, cutting real 672p render communication time by `41.0%` with bit-identical `PSNR = inf dB` video output)**.
- **Dual-GPU Diagnostics (`p2p-bench.exe --diag --markdown`)**: Dynamically loads NVML with zero extra DLL dependencies to report OS/WDDM/driver, per-GPU PCIe link gen × width, P2P matrix, pre- and post-loop double-buffer reuse numerical verification across A/B, chunk-size, and multi-size (`32–205 MiB`) sweeps (exits with code `2` on any numerical failure), and a copy-pasteable Markdown report.
- **Long-Session Stability (`v0.1.1+`)**: Communication timing CUDA Events default to off in production (`--tp-timing off`; bounded & flushed every `evaluate_step()` when enabled), and dual-GPU block execution uses exception-safe `run_with_peer` so peer threads always join cleanly on GPU 0 errors.
- **Model Sharding**: Partitions attention heads (`56 -> 28`) and FFN hidden width (`14336 -> 7168`) across 2 GPUs, reducing per-GPU DiT weight footprint from ~21 GB to ~10.5 GB (`50/50` block residency on `2× 16 GB–24 GB` devices).
- **LoRA Parallelism**: Supports sharded `:branch` BF16 LoRA evaluation (`dit_branch.cpp`) alongside `:fold`.
- **Pure-Latent RPC (`POST /v1/h3/eval`)**: Single-step velocity evaluation over local HTTP (`--preload-codecs off`). Supports 1-GPU CUDA Graph and 2-GPU TP execution, Drift-Control per-row timesteps (`video_rows_t` / `audio_rows_t`), PDD, and HorizonBasis heads, reporting live `tp_world`, `tp_mode`, `tp_devs`, `resident_blocks`, and `peer_resident_blocks` via both `GET /health` and per-step safetensors metadata while keeping Qwen3-VL and VAEs in ComfyUI.
- **Activation**: `--tp-devices 0,1`, `--tp-host-bounce on`, `TELA_TP_DEVICES=0,1`, `TELA_TP_HOST_BOUNCE=1`, and `TELA_TP_EMULATE=2` (CLI, HTTP server, and C API).

### ComfyUI Bridge & Rollback Nodes (`comfyui-bridge/ComfyUI-Tela-H3-Bridge/`)
- **Lazy Backend Dispatch (`TelaH3RemoteModelLoader`)**: Switches among `auto`, `tela`, and `native`. Under `auto` (default), if `tela serve` is online or `bin/tela.exe` is installed (and passes Windows CUDA 13 / VC++ DLL pre-flight check) with `auto_launch=True`, ComfyUI lazy evaluation skips upstream PyTorch UNet allocation (`0 VRAM`), inherits upstream `UNETLoader` / active `LoraLoaderModelOnly` metadata, manages a background `bin/tela.exe` subprocess (`CREATE_NO_WINDOW`), flushes ComfyUI `comfy-aimdo` cast buffers before eval, and calls `/free` between runs; if `tela.exe` or `cublasLt64_13.dll` is missing, it warns clearly and falls back cleanly to the native ComfyUI `spark-attn` chain.
- **Homogeneous TP + Heterogeneous Split Mode & Live Telemetry**: Under `tp_devices = auto`, verifies matching SM architecture, VRAM balance, and SM count ratio—enabling `0,1` 2-GPU TP on homogeneous pairs and automatically engaging **Heterogeneous Split Mode** (Tela DiT on the strongest Tela-compatible GPU; Qwen3-VL + Video/Audio VAEs on the secondary GPU, e.g., `4090 + 3060 12GB`, `5090 + 3090`, `3090 + 2080 Ti`, or `4090 + 1080 Ti`). `TelaH3RemoteModelLoader` emits a per-execution `TELA_DEVICE_PLAN` dict (zero global shared state) wired directly into `TelaH3SplitDeviceBind` in both bundled workflows (built on ComfyUI's `deepclone_multigpu` + `register_load_device` contract; strict no-op pass-through under `tp`, `single`, `native`, or single-GPU setups). Paired with graph-verified device-scoped VRAM isolation hooks, DiT stays 50/50 permanently hot without repeated `/free` parking while CLIP/VAEs stay resident on the aux GPU (lightweight latent/conditioning transfer still occurs per step over local HTTP). Logs live `TP=2(...)` or `SPLIT(dit=GPU0,aux=GPU1,hot)` status and warns on external server mismatch.
- **Latent Archival (`MiniMaxH3Archive17F`)**: Persists full video/audio/SelfLift latents to `ComfyUI/user/h3_full_latents/` for both single-segment and multi-segment TimelineDirector outputs (`h3_multi_seg_v1`).
- **17-Frame Latent Rollback (`MiniMaxH3Rollback17F`, `MiniMaxH3RollbackContinuePlan`)**:
  - Slices archived latents at `17 × k` frame boundaries while bypassing VAE re-encoding; injects directly into `MiniMaxH3TimelinePlanner` (`Segment Plan`).
  - Engine-agnostic: supports continuation across `tela <-> native` and `2-Pass <-> Single-Pass` provided spatial resolution and `lowres_scale` remain fixed.
  - Uses `ExecutionBlocker` to bypass downstream preview `SaveVideo` when `enable = False` or `rollback_steps = 0`.
  - Matches clips by H.264 packet-stream SHA-256 (`cut_stream_`) across renames and remuxing, and exports frame-accurate trimmed MP4 files to `ComfyUI/output/h3_director_cuts/`.

---

## Benchmarks

### 1. Dual-GPU Tensor Parallelism (`2× Tesla T4`, 15 GB × 2, `sm_75`, Pinned Bounce)

| Workload | `1× T4` | `2× T4 TP` | Speedup | Residency |
| :--- | :---: | :---: | :---: | :---: |
| `832×480`, `73f` DiT | `104.8 s` | `62.9 s` | `1.67×` | `31/50 -> 50/50` |
| `1184×672`, `73f` DiT | `221.3 s` | `126.2 s` | `1.75×` | `31/50 -> 50/50` |
| `tela serve` warm E2E (`:branch`, 8-step) | `225.8 s` | `113.2 s` | `2.00×` | `31/50 -> 50/50` |
| `1184×672`, `124f` (`5.17 s`), `:branch` | — | `comm 14.9%` | — | `50/50` |

- TP2 vs. 1-GPU output parity (`1184×672`, `73f`): PSNR `34.35 dB`, SSIM `0.950`.

#### Physical `2× Tesla T4` Transport A/B Benchmark (`v0.3.0-beta.1`, `p2p-bench --diag`, `205.1 MiB`)

| Transport | Avg AllReduce | 100× (1 Step) | Eff BW (uni / bidir) | vs. `host_bounce` | Numerical Check |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `host_bounce` (v0.1.1 default) | `68.708 ms` | `6,870.8 ms` | `3.13 / 6.26 GB/s` | `1.00×` | `PASS` |
| `host_pipeline` (RS+AG pipeline) | `56.882 ms` | `5,688.2 ms` | `3.78 / 7.56 GB/s` | `1.21×` | `PASS` |
| `p2p` (PCIe PHB direct) | `44.797 ms` | `4,479.7 ms` | `4.80 / 9.60 GB/s` | `1.53×` | `PASS` |
| **`host_exchange` (`16 MiB` chunk)** | **`41.783 ms`** | **`4,178.3 ms`** | **`5.15 / 10.29 GB/s`** | **`1.64×`** | **`PASS`** |

- **Physical `2× T4` Real `1184×672, 73f` Render Parity (`seed=42`, `50/50` resident)**:
  - 6-step base (no LoRA): `host_bounce` comm `35.85 s` (`27.7%` of DiT, `3.16 GB/s`, DiT `129.40 s`) → **`host_exchange` comm `21.14 s` (`17.1%` of DiT, `-41.0%` comm time, `5.35 GB/s` / `1.69×`, `-4.5%` DiT at `123.58 s`)**; decoded frames matched pixel-for-pixel (`PSNR = inf dB`).
  - 8-step Turbo `:branch` LoRA (`0.75`): `host_bounce` DiT `197.63 s` (`303.89 s` total) → **`host_exchange` DiT `187.42 s` (`-10.21 s` / `-5.2%`, `294.04 s` total, `12.81 GiB` peak VRAM)**; decoded frames matched pixel-for-pixel (`PSNR = inf dB`).
- **Windows Single-GPU Emulated Reference (`RTX 2080 Ti 22 GB`, PCIe Gen3 ×16 WDDM)**: `host_bounce 59.26 ms` → `host_pipeline 48.00 ms` → `host_exchange 40.85 ms` (`1.44×–1.46×` comm layer speedup; physical Windows dual-GPU community benchmarks welcome).

#### `v0.4.0-beta.1` SM75 Kernel Optimization, Profiler & M2.3 Benchmarks
- **Default Feature Policy**:
  - **SM75 Spark INT8 `16 KiB` (`sm75_16k_sb2`)**: **Default ON** on Turing (`sm_75`), solving the `33 KiB > 32 KiB` shared-memory occupancy cliff (`2 blk/SM`, `0` spills; override via `TELA_SM75_SPARK_MODE=16k|32k|baseline`). See [`docs/V040_M1_BENCHMARK.md`](./docs/V040_M1_BENCHMARK.md).
  - **SM75 INT8 MMA GEMM (`v2_auto(sw4/sw8)`)**: **Default ON** on Turing (`sm_75`), double-buffered fragment pipeline + adaptive swizzle pushing all 12 H3/VAE GEMMs to `81.0%–94.8%` of measured roofline (override via `TELA_SM75_GEMM_MODE=auto|baseline|v2|v2s8`). See [`docs/V040_M2_BENCHMARK.md`](./docs/V040_M2_BENCHMARK.md).
  - **`host_exchange` AR#2 + MLP Gate Fusion (M2.3-A)**: **Default ON** for `host_exchange` (`TELA_TP_AR_GATE_FUSE=auto|on|off`). See [`docs/V040_M23A_BENCHMARK.md`](./docs/V040_M23A_BENCHMARK.md).
  - **Chunked FC2 Compute-Comm Overlap (M2.3-B)**: **Default OFF (experimental)** — opt-in via `TELA_TP_FC2_OVERLAP=on` (optional `TELA_TP_OVERLAP_ROWS=<n>`). See [`docs/V040_M23B_BENCHMARK.md`](./docs/V040_M23B_BENCHMARK.md).
  - **4-Layer H3 DiT + Spark + Dual-GPU Profiler**: **Default OFF** (`TELA_H3_PROFILE=1`).
  - **SM80+ (RTX 30 / 40 / 50)**: The SM75 Spark and INT8 GEMM optimizations do not change SM80+ dispatch. The dual-GPU communication changes also apply to newer cards.
- **Single-GPU RTX 2080 Ti `2×2` Ablation (`1184×672, 129f, 8 steps, --qkv-chunk 4096 --vram-budget 19gb`, Profiler OFF)**:
  - Baseline (`A`): DiT `173.4 s` / Total `203.6 s` → Spark `16k` (`B`): `166.3 s` (`-4.1%`) → GEMM `v2_auto` (`C`): `158.4 s` (`-8.7%`) → **Combined (`D`, default)**: **`156.7 s` (`-9.6%` DiT) / `185.3 s` (`-9.0%` Total)**; decoded video `PSNR = inf dB`, decoded f32 PCM audio (`376,000` samples) `max_abs = 0, bit_exact = True`.
- **Physical `2× Tesla T4` Evaluation (`bab71d7`, `1184×672, 73f, 8 steps, :branch LoRA, 50/50 resident`)**:
  - Group B used explicit `--tp-transport host_exchange --tp-chunk-mb 16` with Gate fusion enabled and Profiler off. Automatic transport probes P2P and falls back to `host_bounce`. Group B results: DiT **`173.662 s`** (`CLI 283.7 s`), a descriptive **`-7.34%`** reduction versus the historical `v0.3.0-beta.1` `host_exchange` run (`187.42 s`, separate Kaggle session).
  - Experimental FC2 overlap (`C/E/F/G`): reduced exposed `AR#2` barrier wait by `52.2%–60.5%` (C vs B and E/F/G vs D) with `14/14` identical decoded video & PCM audio digests, but matched-chunk Profiler-OFF DiT stayed within `-0.22%` to `+0.82%` on `2× T4` (`TELA_TP_FC2_OVERLAP` therefore stays `off` by default).

### 2. Pure-Latent Parity & Continuation (`RTX 2080 Ti 22 GB`)

| Test Case | Video Cosine | Audio Cosine | Notes |
| :--- | :---: | :---: | :--- |
| T2VA 1-step (`--spark off`, `attn-dense=f16`) | `0.9981` | `0.9999` | `1,195 ms` vs. `3,355 ms` native |
| Ref2VA + tags 1-step | `0.9926` | `0.9998` | — |
| Drift-Control dynamic mask 1-step | `0.9881` | `0.9933` | — |
| Pre- vs. post-`/free` determinism | `1.0000` | `1.0000` | `max_abs = 0.00000` |

- **3-Shot Rollback Continuation (`1184×672`, 2-Pass `8+4`)**: Shot 1 (`124f` -> `-17f` -> `107f`) + Shot 2 C1 (`102f`) + Shot 3 C1 (`102f`, `steps = 0`) = `311f` (`12.96 s`), AV drift `< 0.03 ms`.
- **Single-GPU 10 s Cold-Start Reference (`RTX 2080 Ti 22 GB`, `1184×672`, `243f`, 2-Pass `8+4`, Turbo LoRA `0.75`)**:
  - ComfyUI `v0.46.2` native (Dense): `7m 55s` (`475 s`) DiT, `12m 06s` cold E2E
  - ComfyUI `v0.49.0` native (`spark-attn`): `6m 29s` (`389 s`) DiT (`-18%` vs. Dense)
  - Tela bridge (`:fold` + `spark = on` + `auto_free_vram`): `5m 19s` (`319 s`) DiT (`1.49×` faster sampling), `7m 07s` cold E2E (`1.70×` faster E2E)
- **Single-GPU 5 s Reference (`1184×672`, `124f`, 2-Pass `8+4`, Turbo LoRA `0.75`)**: ComfyUI native BF16 `227.4 s` E2E (`166.6 s` DiT) vs. Tela `:fold` Dense `201.7 s` / Spark `179.8 s` (Spark vs. Dense: PSNR `40.46 dB`, SSIM `0.9791`; `:fold` incurs INT8 re-quantization softening relative to native BF16).

---

## Hardware Support

> **Dual-GPU Recommendation**: Two **matching GPU models** (same VRAM and compute speed) are recommended to avoid per-layer tensor-parallel synchronization bottlenecks. Real-world speedup on consumer Windows boards depends on PCIe lane topology (e.g. ×8/×8 vs chipset ×4); run the bundled `p2p-bench.exe` to measure effective AllReduce bandwidth on your board.
>
> **Windows Prebuilt Runtime Requirements**: Prebuilt `tela.exe` links dynamically against **CUDA 13 (`cublasLt64_13.dll`)** and **Microsoft Visual C++ 2015–2022 Redistributable (x64)**. Works out of the box with PyTorch `cu130+` or CUDA Toolkit 13.x; on CUDA 12 ComfyUI setups, install `pip install nvidia-cublas` (CUDA 13) or CUDA Toolkit 13.x (under `backend = auto`, missing DLLs trigger a clear warning and clean fallback to native ComfyUI).

| Target | Supported Architectures | Excluded Architectures |
| :--- | :--- | :--- |
| Prebuilt `tela.exe` / `tela.dll` | `sm_75`, `sm_86`, `sm_89`, `sm_120` (RTX 20/30/40/50, T4, A5000, A40, L4, L40S) | `sm_70` (V100, lacks INT8 Tensor Cores), `sm_61` (P40), `sm_80` (A100, upstream gate) |
| `ComfyUI-Tela-H3-Bridge` (`backend = native`) | All ComfyUI-supported CUDA GPUs | None (rollback and archival do not require `tela.exe`) |

---

## Installation

1. Install upstream [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector) into `ComfyUI/custom_nodes/`.
2. Copy `comfyui-bridge/ComfyUI-Tela-H3-Bridge/` into `ComfyUI/custom_nodes/`.
3. For dual-GPU / Tela execution, extract `tela.exe` from `tela-2gpu-tp-win64-sm75_86_89_120.zip` ([Releases](../../releases)) into:
   ```text
   ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe
   ```
4. Restart ComfyUI and load [`examples/director_2pass_tela_rollback17f_workflow.json`](./examples/director_2pass_tela_rollback17f_workflow.json).
5. For open-source infinite-canvas frontends (standalone API workflow JSON, `v0.26.0` git patch for [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas), or AI-agent wiring for custom canvases), see [`integrations/infinite-canvas/README.md`](./integrations/infinite-canvas/README.md).

Standalone server invocation (optional):
```bash
./tela serve --listen 127.0.0.1:8765 --models /path/to/ComfyUI/models --tp-devices 0,1 --preload-codecs off
```

---

## Repository Layout

```text
├── README.md
├── README_CN.md
├── LICENSE
├── .github/workflows/build-binaries.yml
├── docs/
│   ├── USAGE_CN.md
│   └── images/
├── tela-patch/
│   ├── LICENSE-BUSL-1.1
│   ├── NOTICE.md
│   └── tela_2gpu_tp_eval.patch
├── comfyui-bridge/ComfyUI-Tela-H3-Bridge/
│   ├── __init__.py
│   ├── tela_bridge.py
│   ├── split_device.py
│   ├── rollback_17f.py
│   └── js/h3_rollback_picker.js
├── examples/director_2pass_tela_rollback17f_workflow.json
├── integrations/infinite-canvas/
│   ├── README_CN.md
│   ├── README.md
│   ├── video_minimax_h3_director_2pass_tela_api.json
│   └── infinite_canvas_tela_rollback17f.patch
├── scripts/
└── kaggle/
```

---

## License

- `tela-patch/` and precompiled binaries: **BUSL-1.1**, derived from [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (`3fe81c80`). See [`tela-patch/LICENSE-BUSL-1.1`](./tela-patch/LICENSE-BUSL-1.1).
- `comfyui-bridge/`, `examples/`, `scripts/`, `kaggle/`, CI, and documentation: **MIT**. See [`comfyui-bridge/ComfyUI-Tela-H3-Bridge/LICENSE`](./comfyui-bridge/ComfyUI-Tela-H3-Bridge/LICENSE).
