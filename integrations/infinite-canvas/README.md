# Infinite Canvas Integration (Tela Dual-GPU + 17-Frame Latent Rollback)

[中文文档](./README_CN.md) · [Main README](../../README.md)

This directory provides ready-to-use files for integrating `ComfyUI-Tela-H3-2GPU-Rollback` (**Tela 1-GPU/2-GPU acceleration** + **17-frame latent rollback**) into open-source ComfyUI infinite-canvas frontends.

> **Upstream Credit**: The demo integration targets the open-source MIT project [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas) (forked from [basketikun/infinite-canvas](https://github.com/basketikun/infinite-canvas)). You can also wire the same API workflow and `POST /h3-canvas/rollback` endpoint into any other open-source ComfyUI canvas frontend.

---

## Files Included

| File | Description |
| :--- | :--- |
| `video_minimax_h3_director_2pass_tela_api.json` | ComfyUI API workflow JSON ready to upload in the canvas UI (`TelaH3RemoteModelLoader` with `backend=auto`, `spark=on`, `auto_free_vram=true`, plus `MiniMaxH3CanvasBridge` and `MiniMaxH3TailLatentCache`; defaults to official `minimax_h3_int8_convrot.safetensors` in node `127`, swappable to any H3 INT8 ConvRot checkpoint) |
| `infinite_canvas_tela_rollback17f.patch` | Clean, minimal git patch against [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas) **`v0.26.0`** (`e5fcdf4`) adding the built-in Tela 1-GPU/2-GPU 2-Pass profile, video-bar **Scissors (17f rollback)** button, and **`+` quick-connect menu** rollback entry |

---

## Prerequisites (ComfyUI Side)

1. Install upstream [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector).
2. Install [`comfyui-bridge/ComfyUI-Tela-H3-Bridge/`](../../comfyui-bridge/ComfyUI-Tela-H3-Bridge/) (now bundles `MiniMaxH3CanvasBridge`, `MiniMaxH3TailLatentCache`, and `POST /h3-canvas/rollback` out of the box).
3. Optional Tela binary: place `tela.exe` in `ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe` (falls back cleanly to native `spark-attn` if omitted).
4. Launch ComfyUI with `--enable-cors-header *` when accessing the canvas from `http://localhost:3000`.

---

## Three Integration Paths

### Option 1: Tela Acceleration Only (30 Seconds, Zero Code)
In [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas), open **Channel / Workflow Settings** -> **Omni Video (`omniVideo`)** and upload `video_minimax_h3_director_2pass_tela_api.json`.

### Option 2: Full Tela + In-Canvas 17-Frame Rollback Button (Single Command, No AI Agent)
Inside a checkout of [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas) (`v0.26.0`):
```bash
git apply /path/to/ComfyUI-Tela-H3-2GPU-Rollback/integrations/infinite-canvas/infinite_canvas_tela_rollback17f.patch
cd web && npm install && npm run dev
```
Open `http://localhost:3000`, pick **`H3 导演台 2-Pass (Tela 单/双卡 · Spark · 8+4)`** (works automatically on both 1-GPU and 2-GPU), and click **`+`** on any generated H3 video node to either continue directly (`Video`) or slice by `17 × k` frames (`H3 潜空间回退`, or click the Scissors icon on the player bar) into a linked continuation node bypassing VAE re-encoding.

### Option 3: Any Other Open-Source Canvas (AI Coding Agent)
Point Cursor / Claude Code / Codex / Antigravity at this repository (`integrations/infinite-canvas/`) and ask it to:
1. Import `video_minimax_h3_director_2pass_tela_api.json` as an omni-video workflow profile.
2. Add a rollback button on video nodes that calls localhost `POST /h3-canvas/rollback` (`{"sha": "<sha256>", "size": <bytes>, "steps": 0}` to probe `{frames, maxSteps}`, then `steps >= 1` to retrieve the trimmed `video/mp4` and create a new canvas video node).
