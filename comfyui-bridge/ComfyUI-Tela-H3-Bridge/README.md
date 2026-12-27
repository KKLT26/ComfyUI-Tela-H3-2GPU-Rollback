# ComfyUI-Tela-H3-Bridge (v0.5.2)

Standalone MIT ComfyUI plugin providing pure-latent MiniMax H3 DiT execution (`POST /v1/h3/eval`) for 1-GPU / 2-GPU Zero-NCCL `tela serve` (**TP2 + SP2 + Split Mode**), remote **1-GPU / 2-GPU parallel INT8 Video VAE decode** (`POST /v1/h3/vae_decode`), and an **all-in-one pure-latent Continue / 17-Frame Rollback / Bidirectional A→B Shot Bridge** for unmodified [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector).

## Nodes

| Node | Role |
| :--- | :--- |
| `TelaH3RemoteModelLoader` | Lazy `auto` / `tela` / `native` backend switch; inherits upstream `UNETLoader` and active `LoraLoaderModelOnly`, skips PyTorch UNet allocation (`0 VRAM`) under `tela`, manages background `bin/tela.exe` with auto `TP2` (`<20 GiB`) / `SP2` (`>=20 GiB`) / `Split Mode`, FP32 `:fold` + `.telafold` cache, tiered `--ram-budget`, and emits `TELA_DEVICE_PLAN`. |
| `TelaH3RemoteVAEProxy` | Drop-in `VAE` wrapper routing 5D H3 video decode to `POST /v1/h3/vae_decode` (native 2-GPU temporal parallel INT8/FP16 decode, `max_abs = 0` vs 1-GPU), with automatic native fallback and Split Mode bypass. |
| `TelaH3SplitDeviceBind` | Heterogeneous Split Mode binder routing CLIP + Video/Audio VAEs to the auxiliary GPU (`deepclone_multigpu`), strict no-op pass-through on single-GPU / TP2 / SP2 / native. |
| `MiniMaxH3LatentContinueBridge` | **All-in-one Director node**: switch seamlessly between `off` (fresh shot), `continue_17f` (direct continuation `trim=0` or `17 × k` lossless rollback with inline preview & MP4 cut export), and `bidirectional_bridge` (dual-end A→B pure-latent bridge with `full_spliced` one-shot decode, `22f / 39f / 5f` anchors, dual A/B preview & gallery). |
| `MiniMaxH3Archive17F` | Persists full AV and SelfLift latents (`user/h3_full_latents/`) for single-segment and multi-segment TimelineDirector outputs (`h3_multi_seg_v1`). |
| `MiniMaxH3Rollback17F` / `MiniMaxH3RollbackContinuePlan` | Legacy standalone 17-frame rollback & Director injection nodes (kept for full backward compatibility). |
| `MiniMaxH3BidirectionalBridgePrepare` / `MiniMaxH3BidirectionalBridgeSplice` | Standalone low-level A→B pure-latent bridge nodes for custom `KSampler` / non-Director workflows. |
| `TelaBridgeFreeVRAM` | Invokes `POST /free` on `tela serve` to release engine-side VRAM (zero-spill weight borrowing). |
| `MiniMaxH3CanvasBridge` / `MiniMaxH3TailLatentCache` | External infinite-canvas adapters with automatic 22f tail & 17f cut cache matching. |

## Installation

1. Install unmodified [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector) into `ComfyUI/custom_nodes/`.
2. Copy `ComfyUI-Tela-H3-Bridge/` into `ComfyUI/custom_nodes/` and restart ComfyUI (**Windows dual-GPU users on ComfyUI v0.49+**: add `--cuda-device all` to your ComfyUI startup command unless you already expose multiple GPUs via `CUDA_VISIBLE_DEVICES` or other flags).
3. For Tela execution, place `tela.exe` (or Linux `tela`) into `ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/` or set `TELA_EXE`.
4. Load `examples/director_2pass_tela_continue_bridge_workflow.json` (or legacy `examples/director_2pass_tela_rollback17f_workflow.json`).

## Cache Layout & HTTP Endpoints

- Full latent archives: `ComfyUI/user/h3_full_latents/<stream_sha256>.pt`
- Cut caches: `cut_<file_sha256>.pt`, `cut_stream_<stream_sha256>.pt` (`h3-cut-v1:` MP4 tag)
- Persistent FP32 fold cache: `~/.cache/tela/h3_fold_cache/*.telafold` (`TELA_FOLD_CACHE_DIR` / `TELA_FOLD_CACHE=off`)
- Trimmed MP4 exports: `ComfyUI/output/h3_director_cuts/`
- Localhost-only endpoints: `GET /h3-rollback/clips`, `GET /h3-rollback/media`, `POST /h3-rollback/export`, `POST /h3-canvas/rollback`
