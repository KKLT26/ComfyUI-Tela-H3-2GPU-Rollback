# ComfyUI-Tela-H3-Bridge

Standalone MIT ComfyUI plugin providing pure-latent MiniMax H3 DiT execution (`POST /v1/h3/eval`) for 1-GPU / 2-GPU Zero-NCCL `tela serve`, along with 17-frame latent rollback (bypassing VAE re-encoding) and multi-segment continuation for unmodified [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector).

## Nodes

| Node | Role |
| :--- | :--- |
| `TelaH3RemoteModelLoader` | Lazy `auto` / `tela` / `native` backend switch; inherits upstream `UNETLoader` and active `LoraLoaderModelOnly`, skips PyTorch UNet allocation (`0 VRAM`) under `tela`, and manages background `bin/tela.exe` execution. |
| `TelaBridgeFreeVRAM` | Invokes `POST /free` on `tela serve` to release engine-side VRAM. |
| `MiniMaxH3Archive17F` | Persists full AV and SelfLift latents (`user/h3_full_latents/`) for single-segment and multi-segment TimelineDirector outputs (`h3_multi_seg_v1`). |
| `MiniMaxH3Rollback17F` | Slices archived latents at `17 × k` frame boundaries (`ExecutionBlocker` bypass when `enable = False` or `rollback_steps = 0`), with inline preview, gallery selection, trimmed MP4 export, and `cut_stream_` H.264 packet-hash matching. |
| `MiniMaxH3RollbackContinuePlan` | Injects rolled-back latents into `MiniMaxH3TimelinePlanner` (`Segment Plan`) with an independent `enable` switch. |
| `MiniMaxH3CanvasBridge` | Maps flat external-canvas slots (`prompt`, `width`, `height`, `seconds`, `image_1..9`, `audio_1..3`, `prev_video`) into `MiniMaxH3TimelinePlanner` JSON with automatic 22f tail & 17f cut cache matching. |
| `MiniMaxH3TailLatentCache` | Persists 22f tail continuation cache (LRU) and full 17f rollback archive for external canvas frontends. |

## Installation

1. Install unmodified [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector) into `ComfyUI/custom_nodes/`.
2. Copy `ComfyUI-Tela-H3-Bridge/` into `ComfyUI/custom_nodes/` and restart ComfyUI.
3. For Tela execution, place `tela.exe` (or Linux `tela`) into `ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/` or set `TELA_EXE`.
4. Load `examples/director_2pass_tela_rollback17f_workflow.json`.

## Cache Layout & HTTP Endpoints

- Full latent archives: `ComfyUI/user/h3_full_latents/<stream_sha256>.pt`
- Cut caches: `cut_<file_sha256>.pt`, `cut_stream_<stream_sha256>.pt` (`h3-cut-v1:` MP4 tag)
- Trimmed MP4 exports: `ComfyUI/output/h3_director_cuts/`
- Localhost-only endpoints: `GET /h3-rollback/clips`, `GET /h3-rollback/media`, `POST /h3-rollback/export`, `POST /h3-canvas/rollback`
