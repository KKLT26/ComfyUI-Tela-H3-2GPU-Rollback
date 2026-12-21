# ComfyUI-Tela-H3-2GPU-Rollback

[English README](./README.md) · [安装与参数文档](./docs/USAGE_CN.md) · [无限画布接入（API + 补丁）](./integrations/infinite-canvas/README_CN.md) · [Kaggle 2× T4 评测](./kaggle/README.md)

基于 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（`v0.5.24`，`sm_75 / 86 / 89 / 120`）的零 NCCL 双卡 Megatron 张量并行（TP）补丁与预编译包，配合独立 ComfyUI 插件 `ComfyUI-Tela-H3-Bridge`，为原版 [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector)（H3 导演台，作者：拉拉拉的小黄瓜）提供纯潜空间 DiT 推理桥接（`POST /v1/h3/eval`）、17 帧潜空间回退（跳过 VAE 二次编码）与多段连续续接能力。

---

## 界面与输出验证

| 工作流拓扑（后端切换与回退分支） | 回退节点（内嵌预览与裁剪导出） |
| :---: | :---: |
| ![工作流拓扑](./docs/images/workflow_overview.png) | ![回退节点](./docs/images/rollback_inline_export.png) |

| 三镜连续生成（`107f + 102f + 102f = 311f`，`12.96 s`） | 接缝帧连续性（第 1 镜 `f104–f106` / 第 2 镜 `f107–f109`） |
| :---: | :---: |
| ![三镜总览](./docs/images/demo_3shots_13s_overview.png) | ![接缝核验](./docs/images/rollback_seam_6frames.png) |

---

## 系统架构

```text
ComfyUI（原版 Songssx/ComfyUI-MiniMaxH3-TimelineDirector）
├── [UNETLoader -> LoRA -> Attention] ──(lazy)──> [TelaH3RemoteModelLoader]
│                                                        │
│                                                        v
│                                         MiniMaxH3FiniteSegmentVideoSampler
│                                                        │
│                                                        v
│                                               [MiniMaxH3Archive17F] ──> SaveVideo
│                                                        │
│                                                 (可选 -17f * k)
│                                                        v
│                                               [MiniMaxH3Rollback17F]
│                                                 ├── 裁剪 MP4 与回退缓存
│                                                 └── LATENT ──> [RollbackContinuePlan]
│
│  HTTP 127.0.0.1:8765  (POST /v1/h3/eval, safetensors 载荷)
v
tela serve --tp-devices 0,1 --preload-codecs off
├── GPU 0: 28 注意力头, 7168 FFN, :branch LoRA (~10.5 GB 权重)
├── GPU 1: 28 注意力头, 7168 FFN, :branch LoRA (~10.5 GB 权重)
└── PeerChannel AllReduce (CUDA P2P / NVLink -> Pinned Host Bounce 回退)
```

---

## 技术规格

### 张量并行引擎（`tela-patch/`）
- **零 NCCL 通信层（`PeerChannel`）**：支持 Windows / Linux 双平台（`native/src/kernels/common/peer_comm.{h,cu}`），自动探测直连 CUDA P2P（NVLink / PCIe P2P），在非 P2P 拓扑下自动回退至锁页主机内存中转（Pinned Host Bounce）。
- **权重与计算切分**：双卡切分注意力头（`56 -> 28`）与 FFN 隐藏维（`14336 -> 7168`），单卡 DiT 权重占用由约 `21 GB` 降至约 `10.5 GB`，在 `2× 16 GB–24 GB` 设备上实现 `50/50` 全层常驻。
- **双卡 `:branch` LoRA 并行**：支持跨卡 BF16 LoRA 分支计算（`dit_branch.cpp`），同时兼容 `:fold`。
- **纯潜空间单步接口（`POST /v1/h3/eval`）**：配合 `--preload-codecs off`，仅在引擎侧分配 DiT 权重，支持单卡 CUDA Graph 与双卡 TP、Drift-Control 逐行时间步（`video_rows_t` / `audio_rows_t`）、PDD 与 HorizonBasis，Qwen3-VL 与 VAE 仍由 ComfyUI 管理。
- **启用方式**：支持 `--tp-devices 0,1`、`TELA_TP_DEVICES=0,1` 与 `TELA_TP_EMULATE=2`（覆盖 CLI、HTTP 服务及 C API）。

### ComfyUI 桥接与 17 帧潜空间回退插件（`comfyui-bridge/ComfyUI-Tela-H3-Bridge/`）
- **惰性后端调度（`TelaH3RemoteModelLoader`）**：支持 `auto` / `tela` / `native` 切换。在默认 `auto` 模式下，只要本地服务在线或已放置 `bin/tela.exe`（且 `auto_launch=True`），即通过 ComfyUI Lazy Input 跳过上游 PyTorch UNet 分配（`0 VRAM`），自动解析上游 `UNETLoader` 与启用中的 `LoraLoaderModelOnly`，无窗口托管后台 `bin/tela.exe` 子进程，推理前自动清理 ComfyUI `comfy-aimdo` 显存缓冲，并在推理间隔调用 `/free` 释放显存；未放置 `tela.exe` 时零报错自动回退至原生 `spark-attn` 链路。
- **全量潜空间归档（`MiniMaxH3Archive17F`）**：将单段与多段合并输出的视频、音频及 SelfLift 潜空间持久化至 `ComfyUI/user/h3_full_latents/`（`h3_multi_seg_v1`）。
- **17 帧潜空间回退（`MiniMaxH3Rollback17F` / `MiniMaxH3RollbackContinuePlan`）**：
  - 按 `17 × k` 帧边界直接裁切归档潜空间，跳过 VAE 二次编码，直接注入 `MiniMaxH3TimelinePlanner`（`Segment Plan`）。
  - 与推理引擎解耦：在分辨率与 `lowres_scale` 保持一致的条件下，支持 `tela <-> native` 与 `2-Pass <-> 单采` 跨模式续接。
  - 当 `enable = False` 或 `rollback_steps = 0` 时，通过 `ExecutionBlocker` 跳过下游预览保存，避免重复落盘。
  - 基于 H.264 裸流 SHA-256（`cut_stream_`）关联历史缓存，改名或重封装后仍可匹配，并支持将帧精确裁剪后的 MP4 导出至 `ComfyUI/output/h3_director_cuts/`。

---

## 基准测试结果

### 1. 双卡张量并行加速（Kaggle `2× Tesla T4`，15 GB × 2，`sm_75`，Pinned Bounce）

| 测试项 | `1× T4` | `2× T4 TP` | 加速比 | 权重驻留 |
| :--- | :---: | :---: | :---: | :---: |
| `832×480`, `73f` DiT | `104.8 s` | `62.9 s` | `1.67×` | `31/50 -> 50/50` |
| `1184×672`, `73f` DiT | `221.3 s` | `126.2 s` | `1.75×` | `31/50 -> 50/50` |
| `tela serve` 热启动端到端（`:branch` 8 步） | `225.8 s` | `113.2 s` | `2.00×` | `31/50 -> 50/50` |
| `1184×672`, `124f` (`5.17 s`), `:branch` | — | `通信占比 14.9%` | — | `50/50` |

- 双卡与单卡输出一致性（`1184×672`, `73f`）：PSNR `34.35 dB`，SSIM `0.950`。

### 2. 纯潜空间对齐与连续续接（`RTX 2080 Ti 22 GB`）

| 测试项 | Video Cosine | Audio Cosine | 说明 |
| :--- | :---: | :---: | :--- |
| T2VA 单步（`--spark off`, `attn-dense=f16`） | `0.9981` | `0.9999` | `1,195 ms` vs. 原生 `3,355 ms` |
| Ref2VA + 标签单步 | `0.9926` | `0.9998` | — |
| Drift-Control 动态掩码单步 | `0.9881` | `0.9933` | — |
| `/free` 显存释放前后一致性 | `1.0000` | `1.0000` | `max_abs = 0.00000` |

- **三镜连续续接（`1184×672`, 2-Pass `8+4`）**：第 1 镜（`124f` -> `-17f` -> `107f`）+ 第 2 镜 C1（`102f`）+ 第 3 镜 C1（`102f`, `steps = 0`）= `311f`（`12.96 s`），音画偏移 `< 0.03 ms`。
- **单卡 10 s 冷启动参考（`RTX 2080 Ti 22 GB`, `1184×672`, `243f`, 2-Pass `8+4`, Turbo LoRA `0.75`）**：
  - 旧版 ComfyUI `v0.46.2` 原生（Dense）：DiT 采样 `7m 55s`（`475 s`），冷启动总计 `12m 06s`
  - 新版 ComfyUI `v0.49.0` 原生（`spark-attn`）：DiT 采样 `6m 29s`（`389 s`，比 Dense 快 `18%`）
  - 本插件 Tela 节点（`:fold` + `spark = on` + 自动清显存）：DiT 采样 `5m 19s`（`319 s`，采样快 `1.49×`），冷启动总计 `7m 07s`（总计快 `1.70×`）
- **单卡 5 s 参考（`1184×672`, `124f`, 2-Pass `8+4`, Turbo LoRA `0.75`）**：ComfyUI 原生 BF16 端到端 `227.4 s`（DiT `166.6 s`）；Tela `:fold` Dense `201.7 s` / Spark `179.8 s`（Spark 对比 Dense：PSNR `40.46 dB`，SSIM `0.9791`；`:fold` 存在 INT8 重定量化导致的细节软化）。

---

## 硬件支持矩阵

> **双卡搭配建议**：建议使用**两张同型号显卡**（显存与算力一致），避免张量并行在每层同步时出现木桶效应。

| 目标组件 | 支持架构 | 不支持架构 |
| :--- | :--- | :--- |
| 预编译 `tela.exe` / `tela.dll` | `sm_75`, `sm_86`, `sm_89`, `sm_120`（RTX 20/30/40/50、T4、A5000、A40、L4、L40S） | `sm_70`（V100，无 INT8 Tensor Core）、`sm_61`（P40）、`sm_80`（A100，上游限制） |
| `ComfyUI-Tela-H3-Bridge`（`backend = native`） | 所有 ComfyUI 支持的 CUDA 设备 | 无（回退与归档不依赖 `tela.exe`） |

---

## 安装与部署

完整参数与故障排查见 [docs/USAGE_CN.md](./docs/USAGE_CN.md)：

1. 将原版 [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector) 安装至 `ComfyUI/custom_nodes/`。
2. 将 `comfyui-bridge/ComfyUI-Tela-H3-Bridge/` 复制至 `ComfyUI/custom_nodes/`。
3. 如需使用双卡 / Tela 后端，从 [Releases](../../releases) 下载 `tela-2gpu-tp-win64-sm75_86_89_120.zip`，将 `tela.exe` 放置于：
   ```text
   ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe
   ```
4. 重启 ComfyUI 并导入 [`examples/director_2pass_tela_rollback17f_workflow.json`](./examples/director_2pass_tela_rollback17f_workflow.json)。
5. 如需接入开源无限画布（支持网页导入 API JSON、针对 [ZhuYichuan/infinite-canvas](https://github.com/ZhuYichuan/infinite-canvas) 的一键 `.patch` 补丁，或由 AI 编程智能体接入任意画布），见 [`integrations/infinite-canvas/README_CN.md`](./integrations/infinite-canvas/README_CN.md)。

---

## 开源协议

- `tela-patch/` 与预编译二进制：**BUSL-1.1**，基于 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（`3fe81c80`），详见 [`tela-patch/LICENSE-BUSL-1.1`](./tela-patch/LICENSE-BUSL-1.1)。
- `comfyui-bridge/`、`examples/`、`scripts/`、`kaggle/`、CI 与文档：**MIT**，详见 [`comfyui-bridge/ComfyUI-Tela-H3-Bridge/LICENSE`](./comfyui-bridge/ComfyUI-Tela-H3-Bridge/LICENSE)。
