# 无限画布接入指南（Tela 双卡加速 + 17 帧潜空间回退）

[English Guide](./README.md) · [主仓库 README_CN](../../README_CN.md)

本目录提供将 `ComfyUI-Tela-H3-2GPU-Rollback` 的 **Tela 加速引擎** 与 **17 帧潜空间回退续接** 接入开源无限画布的完整配套文件。

> **上游开源声明与致谢**：本教程演示使用的无限画布基于社区开源项目 [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas)（MIT 协议，fork 自 [basketikun/infinite-canvas](https://github.com/basketikun/infinite-canvas)），并非本仓库从零开发。你也可以将本插件预留的标准接口接入自己使用的任意开源 ComfyUI 画布。

---

## 目录文件

| 文件 | 用途 |
| :--- | :--- |
| `video_minimax_h3_director_2pass_tela_api.json` | 可直接在画布网页端导入的 ComfyUI API 工作流（内置 `TelaH3RemoteModelLoader` 默认 `backend=auto / spark=on`，以及 22 帧续接与 17 帧归档节点；底模默认 `minimax_h3_int8_convrot.safetensors`，可在节点 `127` 按需替换为 Cobijada 等任意 H3 INT8 ConvRot 底模） |
| `infinite_canvas_tela_rollback17f.patch` | 基于上游 `ZhuYichuan/infinite-canvas` **`v0.26.0`**（`e5fcdf4`）制作的精简补丁（仅 11 个文件），一次性添加内置「**H3 导演台 2-Pass (Tela 单/双卡 · Spark · 8+4)**」模型档位、视频节点控制条 **✂ 回退按钮**，以及点击 **`＋`** 弹出的 **「✂ H3 潜空间回退」** 快捷连线菜单 |

---

## 前置准备（ComfyUI 侧）

确保 ComfyUI 已安装：
1. 上游原版 [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector)（H3 导演台，作者：拉拉拉的小黄瓜）
2. 本仓库最新版 [`comfyui-bridge/ComfyUI-Tela-H3-Bridge/`](../../comfyui-bridge/ComfyUI-Tela-H3-Bridge/)（**已内置** `MiniMaxH3CanvasBridge`、`MiniMaxH3TailLatentCache` 节点以及 `POST /h3-canvas/rollback` 本机接口，无需再额外装其他桥接插件）
3. 如需启用 Tela 加速，将 Release 中的 `tela.exe` 放入 `ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe`（未放置时默认 `backend = auto` 会自动回退原生 `spark-attn`）
4. 启动 ComfyUI 时开启本机跨域参数：`--enable-cors-header *`（如使用 `http://localhost:3000` 访问画布）

---

## 三种接入方式（由简到繁任选）

### 方式一：仅接 Tela 加速（30 秒零代码，适合已有原版画布的用户）
1. 打开你的 [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas) 页面，进入右上角 **渠道 / 工作流配置**。
2. 在 **「全能参考视频工作流（omniVideo）」** 栏中，直接上传本目录的 `video_minimax_h3_director_2pass_tela_api.json` 并保存。
3. 在画布里新建视频节点并选中该工作流，即可直接调用 Tela 双卡并行 / 单卡 Spark 加速，并自动支持拖线 22 帧潜空间续接。

### 方式二：完整接入 Tela + 画布内「✂ 17 帧回退」按钮（一条命令，无需 AI 智能体）
在 [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas)（`v0.26.0`）仓库根目录执行：
```bash
git apply /path/to/ComfyUI-Tela-H3-2GPU-Rollback/integrations/infinite-canvas/infinite_canvas_tela_rollback17f.patch
cd web && npm install && npm run dev
```
打开 `http://localhost:3000` 即可：
- 在模型列表中直接选用 **「H3 导演台 2-Pass (Tela 单/双卡 · Spark · 8+4)」**（单卡、双卡自动兼容）；
- 生成任意 H3 视频后，直接点击节点右侧 **`＋`** 快捷按钮选择 **「视频」** 一键续接下一段，或选择 **「✂ H3 潜空间回退」**（也可直接点播放条上的 ✂ 按钮），滑动选择回退步数（`17 × k` 帧）即在右侧弹出带连线的独立截断视频节点（跳过 VAE 二次编码），再点 **`＋`** 就能接着拍。

### 方式三：接入你自己的其他开源画布（交给 AI 编程智能体）
如果你使用的是其他开源 ComfyUI 画布（或自行魔改过的版本），可以直接把下面这段提示词连同本仓库地址发给 Cursor / Claude Code / Codex / Antigravity：

```text
请帮我把 GitHub 仓库 KKLT26/ComfyUI-Tela-H3-2GPU-Rollback 的两项能力接入当前开源 ComfyUI 画布项目：
1. Tela 加速工作流：参考该仓库 integrations/infinite-canvas/video_minimax_h3_director_2pass_tela_api.json，在画布中新增一个 MiniMax H3 2-Pass Tela 视频工作流模型（默认 backend=auto、spark=on、auto_free_vram=True），保留 prompt / width / height / duration / seed / ref_image_01..09 / ref_audio_01..03 / ref_video_01 / output_video 槽位映射。
2. 17 帧潜空间回退：在视频节点播放栏增加「H3 潜空间回退」按钮与预览弹窗，计算原 MP4 的 SHA-256 与字节大小后调用 ComfyUI 本机接口 POST /h3-canvas/rollback：
   - 探测请求：{"sha": "<hex>", "size": <bytes>, "steps": 0} -> 返回 {"frames": <int>, "maxSteps": <int>}
   - 裁剪请求：{"sha": "<hex>", "size": <bytes>, "steps": <k>} -> 返回裁剪后的 video/mp4 二进制流（已在后端写入 17 帧潜空间切点缓存，跳过 VAE 二次编码）
   将返回的 MP4 在画布上保存为新的独立视频节点（保留原节点），方便直接拉线续接下一段。
```

---

## 本机回退 HTTP 接口说明（`POST /h3-canvas/rollback`）

由 `ComfyUI-Tela-H3-Bridge` 自动注册，仅允许本机回环地址（`127.0.0.1` / `localhost` / `::1`）访问：

- **请求头**：`Content-Type: application/json`
- **请求体**：`{"sha": "<64位小写SHA-256>", "size": <文件字节数>, "steps": <整数>}`
  - `steps = 0`：返回 `200 application/json` → `{"frames": 243, "maxSteps": 13}`
  - `steps >= 1`：返回 `200 video/mp4` 裁剪后的独立 MP4 二进制，同时在 `ComfyUI/user/h3_full_latents/` 写入 `cut_<sha>.pt` 与 `cut_stream_<stream_sha>.pt`，供下一次 `MiniMaxH3CanvasBridge` 直接命中 22 帧潜空间续接。
