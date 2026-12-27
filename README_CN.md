# ComfyUI-Tela-H3-2GPU-Rollback

[English README](./README.md) · [安装与参数文档](./docs/USAGE_CN.md) · [无限画布接入（API + 补丁）](./integrations/infinite-canvas/README_CN.md) · [Kaggle 2× T4 评测](./kaggle/README.md)

基于 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（`v0.5.24`，`sm_75 / 86 / 89 / 120`）的零 NCCL 双卡 **TP2（张量并行）+ SP2（Ulysses 序列并行）+ 原生双卡并行 INT8 Video VAE** 补丁与预编译包，配合独立 ComfyUI 插件 `ComfyUI-Tela-H3-Bridge`，为原版 [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector)（H3 导演台，作者：拉拉拉的小黄瓜）提供纯潜空间 DiT 推理桥接（`POST /v1/h3/eval`）、远程双卡 Video VAE 解码代理（`POST /v1/h3/vae_decode`），以及**三合一纯潜空间「直接续接 / 17 帧无损回退 / 前后拼接 A→B」单节点**（全流程跳过 VAE 二次编码）。

---

## 界面与输出验证

| 工作流拓扑（后端切换与回退分支） | 回退节点（内嵌预览与裁剪导出） |
| :---: | :---: |
| ![工作流拓扑](./docs/images/workflow_overview.png) | ![回退节点](./docs/images/rollback_inline_export.png) |

| 三镜连续生成（`107f + 102f + 102f = 311f`，`12.96 s`） | 接缝帧连续性（第 1 镜 `f104–f106` / 第 2 镜 `f107–f109`） |
| :---: | :---: |
| ![三镜总览](./docs/images/demo_3shots_13s_overview.png) | ![接缝核验](./docs/images/rollback_seam_6frames.png) |

---

## 系统架构（v0.5.2）

```text
ComfyUI（原版 Songssx/ComfyUI-MiniMaxH3-TimelineDirector）
├── [UNETLoader -> LoRA -> Attention] ──(lazy)──> [TelaH3RemoteModelLoader] (TP2 / SP2 / Split / Native)
├── [Video VAELoader] ──────────────────────────> [TelaH3RemoteVAEProxy]    (1-GPU / 2-GPU 并行 INT8 解码)
├── [MiniMaxH3TimelinePlanner] ──> [MiniMaxH3LatentContinueBridge]（三合一：新镜头 OFF / 直接续接·17f回退 / 前后拼接 A→B）
│                                         │
│                                         v
│                          MiniMaxH3FiniteSegmentVideoSampler
│                                         │
│                                         v
│                                [MiniMaxH3Archive17F] ──> SaveVideo
│
│  HTTP 127.0.0.1:8765  (POST /v1/h3/eval + POST /v1/h3/vae_decode + POST /free)
v
tela serve (--tp-devices 0,1 或 --sp-devices 0,1, --preload-codecs off, --video-vae-decode ...)
├── TP2（<20 GiB 双卡默认）：56→28 头 + 14336→7168 FFN，每卡 ~10.5 GB（50/50 全常驻）
├── SP2（≥20 GiB 双卡经验默认）：序列对半切分 + AllGather/AllToAll，理论每层激活通信量 -58.3%（与单卡逐位一致）
├── PeerChannel：CUDA P2P 自动探测 → 非 P2P 默认 host_exchange（16 MiB 双工流水线）+ Gate 融合
└── ViT3DDecoder：原生双卡时间分块并行解码（5 帧 FP16 接缝融合，与单卡 max_abs=0 逐像素一致）
```

---

## v0.5.2 核心特性与默认策略

### 1. 硬件自适应默认配置（开箱即用）

| 硬件场景 | 并行模式（`auto`） | 非 P2P 双卡通信（`auto`） | LoRA 模式（`auto`） | Spark & SM75 优化 | 视频 VAE（`TelaH3RemoteVAEProxy`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **单卡**（如 2080 Ti 22G / 3090 / 4090 / 5090） | 单卡 GPU 0 | — | **`fold`（FP32 精确折叠 + `.telafold` 缓存）** | ON（SM75 自动启用 16 KiB Spark + 优化 INT8 GEMM） | Tela 原生 C++ INT8/FP16 VAE |
| **双卡 ≥ 20 GiB**（双 2080 Ti 22G / 3090 / 4090 / 5090） | **SP2 序列并行**（ComfyUI 托管自动策略；理论激活通信量 `-58.3%`，物理双 T4 微基准 `host_exchange -53.7%` / `p2p -58.2%`；独立 PS1 启动器仍走 TP2） | **`host_exchange` + Gate 融合** | **`branch`**（BF16 旁路，无损画质基准） | ON | **Tela 双卡时间分块并行解码**（`max_abs=0`） |
| **双卡 15–16 GiB**（双 T4 / 4060 Ti 16G / 4080 16G） | **TP2 张量并行**（双 T4 指定测试配置下实现 `50/50` 权重常驻） | **`host_exchange` + Gate 融合** | **`branch`**（BF16 旁路，无损画质基准） | ON | **Tela 双卡时间分块并行解码**（`max_abs=0`） |
| **异构双卡**（如 4090+3060 / 5090+3090） | **Split Mode**（主卡常驻 DiT，副卡 CLIP+VAE） | — | **`fold`（FP32 + 缓存）** | ON | 隔离模式下默认旁路（保主卡 DiT 热驻留） |

> **⚠️ Windows 双卡启动必读（ComfyUI `v0.49+`）**：
> Windows 下新版 ComfyUI 在未显式指定显卡参数或环境变量时，`main.py` 默认会设置 `CUDA_VISIBLE_DEVICES=0` 从而屏蔽第二张显卡。请在启动脚本中添加：
> ```bat
> --cuda-device all
> ```
> 若您已通过 `CUDA_VISIBLE_DEVICES=0,1` 或其他启动参数正常暴露双卡，则无需重复设置；**如果添加启动参数后仍只识别一张显卡，请检查启动脚本或系统环境变量中是否已手动设置 `CUDA_VISIBLE_DEVICES=0`**。`v0.5.2` 起插件若检测到物理多卡但仅暴露 1 张卡，也会在控制台打印明确提醒。

> **关键调优与注意事项**：
> 1. **v0.5.2 Windows 文件缓存优化（P0，`TELA_WIN_CACHED_READ=auto`）**：修复了旧版 Windows 始终绕过系统文件缓存（`FILE_FLAG_NO_BUFFERING` Direct I/O）导致 `/free` 恢复与单卡流式换入反复读物理盘的瓶颈。文件缓存策略独立参考宿主机真实物理可用内存（与引擎私有内存上限 `--ram-budget` 解耦，64 GB 主机在默认托管 `--ram-budget 12gb` 下同样命中系统缓存，低内存主机自动回退 Direct I/O），物理双 4090 慢速云盘实测 `/free` 恢复 `104.35s → 4.81s`、物理读盘 `16.32 GiB → 0.0 GiB`（本地高速 SSD 收益视磁盘速度而定），5/5 组成片完整 64 位 SHA-256 逐字节一致，支持 `TELA_WIN_CACHED_READ=auto|1|0` 手动切换。[完整 Windows 双 4090 实测报告](./docs/V052_WIN_2X4090_BENCHMARK.md)
> 2. **双卡固定 Turbo LoRA 批量出片提速（`lora_mode = fold`）**：双卡 `auto` 保持默认 **`branch`**（零重定量化差异、无首轮折叠等待、不占 ~19.5 GiB 缓存盘）；固定同一底模 + Turbo LoRA 连续批量出片时，手动将 `lora_mode` 改为 **`fold`** 可进一步提速（Windows 双 4090 热跑由 `128.39s` 降至 `115.31s`，但首次冷启建缓存约需 `306s`）。使用**预融合底模**并旁路 `LoraLoaderModelOnly` 时，`auto` 即为满速。
> 3. **内存分档 `--ram-budget` 与 Windows WDDM 单卡提示**：托管启动在 spill 目录所在磁盘剩余空间 **≥ 24 GiB** 时按宿主机内存自动分档——`> 72 GiB` 不限、`48–72 GiB`（64 GB 内存）默认 **`12gb`**、`< 48 GiB`（32 GB 内存）默认 **`4gb`**（盘空间不足 24 GiB 则跳过自动限额），可用 `TELA_RAM_BUDGET`（如 `off` / `16gb`）覆盖。Windows 亮机单卡跑 10 秒高分二采（SelfLift）时，请避免浏览器挂过多高清预览占用显存触发 WDDM 共享内存降速，必要时可设 `TELA_VRAM_BUDGET`（如 `20gb` / `20480mb`）预留显示余量。
> 4. **步数搭配**：开启导演台二采（`secondPass = true`）推荐 **`12` 步**（8 低分 + 4 高分）；关闭二采单阶段配合 8 步 Turbo LoRA 改 **`8` 步**即可。
> 5. **v0.5.1 维护优化（已包含）**：单批次 Remote VAE 解码移除冗余 `torch.cat` 并优化 HTTP 预分配与零拷贝解析；修复 `p2p-bench` 在 Linux 下误显 `WDDM`；新增显存钩子诊断日志、每步 `attn=dense/spark` 日志以及默认关闭的实验性开关 `TELA_SPARK_PASS2_SKIP_DENSE=1`（[4090 D 实测报告](./docs/V051_4090D_BENCHMARK.md)）。

### 2. 三合一纯潜空间控制器（`MiniMaxH3LatentContinueBridge`）

已集成至新版统一工作流 [`examples/director_2pass_tela_continue_bridge_workflow.json`](./examples/director_2pass_tela_continue_bridge_workflow.json)（原双节点 `MiniMaxH3Rollback17F` / `MiniMaxH3RollbackContinuePlan` 与独立 `Prepare/Splice` 节点全部保留向后兼容）：
- **🟢 新镜头 OFF**：正常从头生成新镜头，零开销透传并自动跳过裁切预览 `SaveVideo`。
- **➡ 直接续接 / 17 帧无损回退**：`trim_a_steps_17f = 0` 直接拿镜头 A 末尾潜变量无损续接；`≥ 1` 往前按 `N × 17` 帧精确回退，内置视频预览、末帧定位与一键 `✂ 导出裁剪`（`cut_stream_` H.264 裸流哈希匹配，改名/重封装不丢失）。
- **🌉 前后纯潜空间拼接 A→B**：双栏预览前段 A（尾锚）+ 后段 B（头锚），直接复用双端原始潜变量，跳过 VAE 二次编码；默认 **`full_spliced` 一步出全片**（纯潜空间拼合 `A前 + 过渡 + B后` 后一次性解码；在已测试的 175 帧桥接样例中，选取的 A/B 保留区间相对独立解码达到 `PSNR = ∞ dB`，靠近过渡区的接缝帧仍需单独主观评估），兼容 1-Pass 与 2-Pass SelfLift 及双卡并行 VAE；`bridge_trimmed` 为仅供外部剪辑软件使用的纯过渡片段导出模式。
- **使用硬条件与锚点建议**：
  - 锚点长度默认 **`22f (7 tok)`**（~0.92s 动作/声音惯性，适配 `≥ 56f` 桥接，推荐 `73f/90f`）；长上下文 **`39f (12 tok)`** 需搭配 **`≥ 90f`** 桥接（推荐 `107f/124f` 或 10 秒）；紧凑 **`5f (2 tok)`** 适配极短过渡。
  - 前后拼接 A→B 要求镜头 A 与镜头 B **分辨率一致**且经 `MiniMaxH3Archive17F` 归档，导演台分段数设为 **`1`**（单段）。

---

## 画质影响透明度清单（哪些零损，哪些有差异）

| 优化项 | 是否影响画质 / 内容 | 实测对齐指标 | 说明与回退方式 |
| :--- | :---: | :--- | :--- |
| **`host_exchange` 通信 + Gate 融合（M2.3-A）+ 实验性 FC2 重叠（M2.3-B）** | **❌ 零影响（逐位无损）** | 视频 `PSNR = ∞ dB`，音频 `max_abs = 0` | 纯通信调度与无损融合；`host_exchange` 已默认用于非 P2P 双卡。 |
| **SM75 Spark `16 KiB` 共享内存内核（M1）** | **❌ 零影响（逐位无损）** | 视频 `PSNR = ∞ dB`，音频 `max_abs = 0` | 保持原版选块与 INT8 数学不变，仅降 SMEM 提占用率；可设 `TELA_SM75_SPARK_MODE=baseline`。 |
| **SM75 INT8 MMA GEMM `v2_auto`（M2）** | **❌ 零影响（逐位无损）** | 视频 `PSNR = ∞ dB`，音频 `max_abs = 0` | 双缓冲与 L2 Swizzle 优化；可设 `TELA_SM75_GEMM_MODE=baseline`。 |
| **SM75 `:branch` LoRA 算子优化（M2.4）** | **❌ 零影响（逐位无损）** | 视频/音频逐位一致 | 纯共享内存与访存流水优化；可设 `TELA_SM75_LORA_OPT=off`。 |
| **Windows P0 文件缓存修复（v0.5.2，`TELA_WIN_CACHED_READ=auto`）** | **❌ 零影响（逐字节一致）** | 修复前后 5/5 组成片 **完整 64 位 SHA-256 逐字节一致** | 纯磁盘/OS 文件缓存路径优化，不触碰任何计算与量化；可设 `TELA_WIN_CACHED_READ=0` 回退 Direct I/O。 |
| **SP2 双卡序列并行（M2.5，含对称 Reblock 缓存协调）** | **⚠️ 同引擎同驻留逐位对齐；跨引擎/流式条件存在数值差异** | 同配置对比单卡实测可逐位对齐；Windows 4090 全 243 帧对照：Tela 单卡 Branch vs SP2 Branch `20.64 dB`，原生单卡 vs SP2 Branch `15.94 dB` | 跨推理后端与不同显存驻留/算子实现会带来实际画面轨迹差异（动作偏移会拉低像素级 PSNR，不代表画质劣变），**不宣传 SP2/Fold 与原生 ComfyUI 完全无损一致**。 |
| **权重借用 `/free` 零落盘 & `.telafold` 缓存 & 内存分档（M2.7）** | **❌ 零影响（音视频流与解码像素一致）** | Fold 冷/热跑编码流与解码像素/PCM **SHA-256 100% 一致**（仅 MP4 容器工作流元数据不同） | 纯权重生命周期与磁盘缓存；可设 `TELA_FOLD_CACHE=off`。 |
| **原生双卡并行 INT8 Video VAE（M2.8）** | **❌ 零影响（相对单卡 Tela VAE）** | U8 & F32 **`max_abs = 0`**，MP4 逐字节一致 | 保留原版 5 帧时序融合顺序；可设 `TELA_VAE_PARALLEL=0` 或关闭代理节点回原生 PyTorch VAE。 |
| **17 帧回退 & 双向纯潜空间拼接 A→B（A/B 保留区）** | **✅ 正向保护画质** | 175f 样例选取的 A/B 保留区间 **`PSNR = ∞ dB`**（接缝帧需单独评估） | 直接复用双端原始潜变量，避免 MP4→RGB→VAE 二次编码衰减。 |
| **TP2 张量并行 vs 单卡** | **⚠️ 同档画质，存在微小数值偏移** | 对比单卡 PSNR `34.35 dB` / SSIM `0.950` | 跨卡 AllReduce 的 BF16 舍入与加法顺序差导致随机轨迹微漂，**非画质下降**；需逐位对齐单卡请选 `parallel_mode = sp2`。 |
| **`spark = on` 稀疏注意力 vs `spark = off` Dense** | **⚠️ 极轻微近似（肉眼极难分辨）** | 5s 672p 对比 Dense PSNR `40.46 dB` / SSIM `0.9791` | 保留 Top-K 20% 关键块换 ~1.5×–1.8× 提速；极致保真可切 `spark = off`。 |
| **`lora_mode = fold`（FP32 精确折叠）vs `branch`（BF16 旁路）** | **⚠️ 会改变画面细节分布与部分音频轨迹** | 对比 `branch` PSNR `19.5–21 dB`（原版 BF16 舍入 bug 仅 `14.3 dB`）；部分种子音频相似度偏低 | 折叠后必须重新做一次 INT8 量化带来重定量化噪声；FP32 累加已彻底修复原版模糊/失真，主体质感与动作接近，但背景细部和音轨会变化。画质基准优先请用 **`branch`**（双卡默认）。 |

---

## 引擎与插件组件明细

### 引擎补丁（`tela-patch/`，`69` 个文件，基于上游 `3fe81c8`）
- **零 NCCL 通信层（`PeerChannel`）**：Windows / Linux 跨平台，自动探测直连 CUDA P2P（256B 探针自检）；无 P2P / PHB 拓扑下 `auto` **默认启用 `host_exchange`（16 MiB 分块双工流水线 + AR#2/MLP Gate 融合）**，同时保留 `host_pipeline` / `host_bounce` 切换（`--tp-transport` / `TELA_TP_TRANSPORT`）。
- **双模式并行（TP2 + SP2）**：`--tp-devices 0,1`（权重对半切分，双 16 GB 全驻留）与 `--sp-devices 0,1`（Ulysses 序列并行，通信量 `-58.3%`，带对称 Reblock 缓存协调与单卡逐位一致）。
- **FP32 精确 INT8 Fold & `.telafold` 持久化缓存（M2.6 / M2.7）**：修复原版 INT8 ConvRot `:fold` 的 BF16 累加吞噬 LoRA 缺陷（`TELA_H3_INT8_FOLD_FP32=1`），并在 `/free` 挂起期间直接借用 `.telafold` / 原底模实现 **0 MiB 磁盘重写**。
- **双卡并行 Video VAE 与独立 HTTP 端点（M2.8）**：`ViT3DDecoder` 连续时间分块双卡并行（`TELA_VAE_PARALLEL=auto|1|0`）+ `POST /v1/h3/vae_decode`（惰性跳过文本编码器检查，缺 INT8 VAE 时自动回退 `minimax_h3_video_vae_fp16.safetensors`）。
- **SM75（Turing）深度优化与四层 Profiler**：16 KiB Spark 内核、双缓冲自适应 Swizzle INT8 GEMM、SM75 `:branch` LoRA 优化、按卡独立 CUDA Event 池的四层 Profiler（`TELA_H3_PROFILE=1`）与 `p2p-bench.exe --diag --markdown` 硬件诊断工具。

### ComfyUI 插件（`comfyui-bridge/ComfyUI-Tela-H3-Bridge/`）
- **`TelaH3RemoteModelLoader`**：惰性 `auto / tela / native` 切换，托管无窗口后台 `bin/tela.exe`，自动识别 `TP2` / `SP2`（`parallel_mode`）/ 异构 `Split Mode`（输出 `TELA_DEVICE_PLAN`），自动发现 `--video-vae-decode`，内置 3 档 `--ram-budget` 与 Windows CUDA 13 / VC++ DLL 预检。
- **`TelaH3RemoteVAEProxy`**：即插即用包装 ComfyUI `VAELoader`，在线时走 Tela 远程（双卡并行）INT8 解码，离线/`native`/Split 隔离模式下自动无感回退原生 VAE。
- **`TelaH3SplitDeviceBind`**：异构双卡副卡绑定节点（`deepclone_multigpu` + `register_load_device`），同构双卡/单卡严格原样透传。
- **`MiniMaxH3LatentContinueBridge`**：三合一纯潜空间控制器（新镜头 OFF / 直接续接·17 帧回退 / 前后拼接 A→B），零侵入挂接原版导演台并保留全部旧版独立节点兼容。
- **`MiniMaxH3Archive17F`**：单段与多段全量音视频 + SelfLift 潜空间持久化归档（`ComfyUI/user/h3_full_latents/`）。

---

## 基准测试结果

### 1. 物理 Windows 原生 `2× RTX 4090`（WDDM / 无 P2P / 无 NVLink）ComfyUI 完整 768p 2-Pass 实测（`v0.5.2`）

Windows Server 2022 64-bit、驱动 `610.47`（CUDA UMD `13.3`）、PCIe Gen4 ×16、**无 CUDA P2P**，ComfyUI `--cuda-device all`，统一工作流 `1344×768` (768p) · `243 帧 (10.125s)` · 2-Pass (`8+4=12` 步) · Spark ON · Audio ON · Turbo LoRA `0.75` · 种子 `20261203`：

| 配置 | 驻留 | Pass 1 单步 | Pass 2 单步 | Video VAE（服务端 / 墙钟） | 整片耗时 | 相对原生单卡 |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: |
| **ComfyUI 原生单卡** *(OS 缓存预热，独立进程)* | — | `3.88 s/it` *(阶段均值)* | `14.00 s/it` *(阶段均值)* | 原生 | **`142.21 s`** | 基准 |
| **Tela 单卡 Branch** *(v0.5.2 服务热跑)* | `48→37/50` | `5.81 s/it` *(稳态)* | `15.75 s/it` *(稳态)* | `9.36 s / 11.31 s` (1gpu) | `173.12 s` | 慢 `21.7%` |
| **Tela 双卡 SP2 Branch** *(v0.5.2 服务热跑)* | `50+50` | **`3.05 s/it`** *(稳态)* | **`10.37 s/it`** *(稳态)* | **`5.61 s / 8.27 s`** (2gpu) | **`128.39 s`** | **省 `9.7%`（`-13.82 s`）** |
| **Tela 双卡 SP2 Fold** *(v0.5.2 服务热跑)* | `50+50` | **`2.60 s/it`** *(稳态)* | **`9.05 s/it`** *(稳态)* | **`5.49 s / 7.60 s`** (2gpu) | **`115.31 s`** | **省 `18.9%`（`-26.90 s`）** |

- **Windows 无 P2P 12 步硬件 CUDA 通信剖析**（`host_exchange`, GPU0 单步流耗时加权）：TP2 通信耗时 `35.91 s (39.33%)` → **SP2 降至 `15.83 s (22.63%)`（`-55.9%`）**，高分 Pass 2 通信占比仅 **`19.99%`**；SP2 相对 TP2 节省的 GPU 流时间中约 **94%** 来自通信下降。
- **P0 Windows 文件缓存修复实证**（受控隔离 TP2 6 步 `/free` 恢复）：强制 Direct I/O 对照组 `prep = 104.35 s` / 物理读盘 `16.32 GiB` → `v0.5.2 auto` **`prep = 4.81 s` / 物理读盘 `0.0 GiB`**（注：该收益受慢速云盘 `~145 MB/s` 影响显著，本地 NVMe 收益视磁盘速度而定）。
- **统计口径与稳定性说明**：原生单卡在连续第 2 轮出现 24 GB 显存 OOM，故 `142.21 s` 为系统文件缓存预热后的独立进程实测（Tela 组为服务热跑），且原生单步为阶段总时长除以步数、Tela 为剔除首步后的稳态值；`v0.5.1` 基线连续 3 轮 SP2 未观察到显存持续增长，`v0.5.2` 已完成 2 轮 SP2 回归验证。[完整 Windows 双 4090 实测报告](./docs/V052_WIN_2X4090_BENCHMARK.md)

### 2. 物理 `2× Tesla T4` 端到端演进（`1184×672, 73f, 8 步, Turbo LoRA 0.75`, `host_exchange 16 MiB`）

| 里程碑 / 配置 | 并行与 LoRA 模式 | 权重驻留 | DiT 耗时 | 整片端到端 | `/free` 耗时 & 落盘 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `v0.3.0-beta.1` 基线 | TP2 `:branch` (`host_bounce`) | `50/50` | `197.63 s` | `303.89 s` | — | 初始通信基线 |
| `v0.3.0-beta.1` | TP2 `:branch` (`host_exchange`) | `50/50` | `187.42 s` | `294.04 s` | — | 通信降 `41%`，PSNR `∞` |
| `v0.4.0-beta.1` | TP2 `:branch` (SM75 M1+M2+Gate) | `50/50` | `173.66 s` | `283.7 s` (CLI) | — | 跨会话历史对照 |
| `v0.5.0` M2.5/M2.7 | TP2 `:branch`（`tela serve` 热跑） | `50/50` | `177.26 s` | `211.79 s` | `1.12 s` / `0 MiB` | 画质逐位基准 |
| `v0.5.0` M2.5/M2.7 | SP2 `:branch`（`tela serve` 热跑） | `37/50` | `175.55 s` | `211.00 s` | `0.85 s` / `0 MiB` | 通信 `-43.2%`，与单卡逐位一致 |
| **`v0.5.0` M2.7** | **TP2 FP32 `:fold` + `.telafold`** | **`50/50`** | **`150.80 s`** | **`186.69 s`** | **`1.34 s` / `0 MiB`** | **比 TP2 `:branch` 快 `25.1 s`（`-11.9%`）** |
| **`v0.5.0` M2.7** | **SP2 FP32 `:fold` + `.telafold`** | **`40/50`** | **`147.26 s`** | **`184.19 s`** | **`0.77 s` / `0 MiB`** | **比 SP2 `:branch` 快 `26.8 s`（`-12.7%`）** |
| **`v0.5.0` M2.8** | **TP2 FP32 `:fold` + 双卡并行 VAE** | — | **`144.49 s`** | **`164.06 s`** | — | **解码 `29.07s → 15.11s`（`1.92×`），4/4 MP4 SHA-256 逐字节一致** |
| **`v0.5.0` M2.8** | **SP2 FP32 `:fold` + 双卡并行 VAE** | — | **`141.87 s`** | **`162.57 s`** | — | **解码 `30.28s → 15.01s`（`2.02×`），SP2 组内 4 次 MP4 哈希一致** |

- **M2.8 物理双 T4 实测（Linux，1184×672，73 帧，8 步，FP32 Fold）。** 从单卡 VAE 切到双卡 VAE，TP2 整片耗时从 180.69 秒降至 164.06 秒，SP2 从 178.63 秒降至 162.57 秒。各配置均取首次请求后的一次热跑，耗时不含服务启动。历史版本的运行配置存在差异。
- **独立 VAE 接口（已释放 DiT）。** 73 帧 U8 服务端耗时从 31.11 秒降至 17.44 秒（1.78×，三次中位数），F32 从 31.14 秒降至 16.96 秒（1.84×，单次）。释放后首个 39 帧 U8 请求双卡较慢（21.80 秒，单卡 17.46 秒）。[完整报告](./docs/V050_M28_VAE_PARALLEL.md)

### 3. 物理 `2× RTX 4090 D`（SM89 / Linux / P2P）ComfyUI 完整 768p 2-Pass 工作流实测

使用官方统一工作流（`1344×768` 768p、2-Pass SelfLift `8+4=12` 步、Spark ON、Audio ON、Turbo 768p LoRA `0.75`、INT8 Video VAE，ComfyUI `v0.50.0` 原生已开启真实 `spark-attn`）：

- **`p2p-bench` 通信实测**：CUDA P2P 双向互通（`205 MiB` AllReduce `11.20 ms` / `19.20 GB/s` 单向），`peer_mismatch = 0`；TP2 vs SP2 每层通信（`20000×5376, p2p`）从 `24.28 ms` 降至 **`9.92 ms`（`-59.2%`）**。
- **端到端对比**：

| 场景 / 配置 | 轮次（种子） | 驻留 | Pass 1 | Pass 2 | 2-GPU VAE（服务端 / 墙钟） | 整片墙钟 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **10s (`243f`)** 原生单卡 | `r0` (`20261202`) | — | `21.0 s` | `50.0 s` | 原生 | **`148.83 s`** |
| **10s** Tela `TP2 :branch` | `r1` (`20261203`) | `50+50` | `27.33 s` | `60.72 s` | `6.64 s` / `11.14 s` | `154.83 s` |
| **10s** Tela `SP2 :branch` (`auto`) | `r1` (`20261203`) | `50+50` | `27.09 s` | `50.07 s` | `8.72 s` / `13.46 s` | **`139.29 s`**（比 TP2 快 `15.54 s`） |
| **10s** Tela **`SP2 :fold`** | `r1` (`20261203`) | `50+50` | **`17.29 s`** | **`42.94 s`** | `6.92~10.13 s` / `11.38~14.81 s` | **`123.30 s`**（较原生 `-25.53 s / -17.2%`） |
| **15s (`362f`)** 原生单卡 | `r0` (`20261202`) | — | `35.0 s` | `88.0 s` | 原生 | **`221.06 s`** |
| **15s (`362f`)** Tela **`SP2 :fold`** | `r0` (`20261202`) | `50+50` | **`25.46 s`** | **`77.03 s`** | **`11.02 s` / `17.54 s`** | **`188.42 s`**（同种子较原生 `-32.64 s / -14.8%`） |

> 注：以上均在 Linux + CUDA P2P 环境测得（不等同于无 P2P 的 Windows WDDM）；10s 组 `r0` 与 `r1` 种子相差 1，且本轮未加测单卡 `1× 4090 D Tela Fold`，因此较原生单卡的收益含引擎差异与双卡并行共同作用；`10s SP2 Fold` 首次冷启含建 `.telafold` 缓存整片 `257.50 s`（差值 `134.20 s`）。[完整 4090 D 实测与口径说明](./docs/V051_4090D_BENCHMARK.md)

### 4. 单卡 `RTX 2080 Ti 22 GB` 实测参考

- **SM75 M1+M2 消融（`1184×672, 129f, 8 步`, Profiler OFF）**：原版 DiT `173.4 s` / 总 `203.6 s` → 默认组合 **`156.7 s`（`-9.6%`）/ `185.3 s`（`-9.0%`）**，视频 PSNR `∞ dB`，音频 `max_abs = 0`。
- **ComfyUI 导演台 10 秒 `1184×672` 二采（`243f`, `8+4` 步, 1 参考图 + 音频, Turbo LoRA `0.75`）**：
  - `.telafold` 缓存命中后后台启动就绪仅 **`24.8 s`**（首次建缓存 `120.0 s`）；
  - 开启 `--ram-budget 12gb`（64 GB 内存默认）+ `TelaH3RemoteVAEProxy`（243 帧解码 `32.1 s`），第 2 段 10 秒无损续接端到端 **`406.05 s`（`6 分 46 秒`）**，稳定快于早期 v0.1.0（`~7 分 10 秒`）及 ComfyUI 原生。
- **双向纯潜空间拼接 E2E 验证（`--sp-emulate 2`, `22f` 双锚点, `73f` 桥接 → `175f` 一步拼合解码）**：选取的 A/B 保留区间（`A_prefix 0..50`、`A_anchor 51..67`、`B_anchor 107..123`、`B_suffix 124..174`）相对独立解码达到 **`PSNR = ∞ dB`**（紧邻过渡区的 `68..72` 与 `102..106` 接缝帧需单独观感评估）。

---

## 硬件支持矩阵

> **双卡搭配建议**：同构双卡（同型号/同显存）适合 TP2 / SP2；异构双卡（如 `4090 + 3060`）请使用内置的 Split Mode（配合 `TelaH3SplitDeviceBind`）。建议先运行 `p2p-bench.exe --diag --markdown` 实测主板 PCIe 跨卡带宽。
>
> **Windows 运行库要求**：预编译 `tela.exe` 动态链接 **CUDA 13（`cublasLt64_13.dll`）** 与 **Microsoft Visual C++ 2015–2022 Redistributable (x64)**。PyTorch `cu130+` 或已装 CUDA Toolkit 13.x 可直接运行；CUDA 12 环境可执行 `pip install nvidia-cublas`（CUDA 13）或装 CUDA 13 运行库（`backend = auto` 缺库时自动提示并平滑回退原生 ComfyUI）。

| 目标组件 | 支持架构 | 不支持架构 |
| :--- | :--- | :--- |
| 预编译 `tela.exe` / `tela.dll` | `sm_75`, `sm_86`, `sm_89`, `sm_120`（RTX 20/30/40/50、T4、A5000、A40、L4、L40S） | `sm_70`（V100）、`sm_61`（P40）、`sm_80`（A100，上游限制） |
| `ComfyUI-Tela-H3-Bridge`（`backend = native`） | 所有 ComfyUI 支持的 CUDA 设备 | 无（归档、回退与前后拼接均不依赖 `tela.exe`） |

---

## 安装与部署

完整参数与故障排查见 [docs/USAGE_CN.md](./docs/USAGE_CN.md)：

1. 将原版 [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector) 安装至 `ComfyUI/custom_nodes/`。
2. 将 `comfyui-bridge/ComfyUI-Tela-H3-Bridge/` 复制至 `ComfyUI/custom_nodes/`。
3. 如需使用 Tela / 双卡加速，从 [Releases](../../releases) 下载预编译包，将 `tela.exe` 放置于：
   ```text
   ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe
   ```
4. **重启 ComfyUI（Windows 双卡必加 `--cuda-device all`）**：Windows 下 ComfyUI `v0.49+` 默认仅暴露 GPU 0，请使用 `--cuda-device all` 启动（若已通过环境变量或启动参数暴露双卡则无需重复设置）；推荐导入全新合一工作流 [`examples/director_2pass_tela_continue_bridge_workflow.json`](./examples/director_2pass_tela_continue_bridge_workflow.json)（原版双节点工作流 [`examples/director_2pass_tela_rollback17f_workflow.json`](./examples/director_2pass_tela_rollback17f_workflow.json) 亦保留兼容）。
5. 如需接入开源无限画布，见 [`integrations/infinite-canvas/README_CN.md`](./integrations/infinite-canvas/README_CN.md)。

---

## 开源协议

- `tela-patch/` 与预编译二进制：**BUSL-1.1**，基于 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（`3fe81c80`），详见 [`tela-patch/LICENSE-BUSL-1.1`](./tela-patch/LICENSE-BUSL-1.1)。
- `comfyui-bridge/`、`examples/`、`scripts/`、`kaggle/`、CI 与文档：**MIT**，详见 [`comfyui-bridge/ComfyUI-Tela-H3-Bridge/LICENSE`](./comfyui-bridge/ComfyUI-Tela-H3-Bridge/LICENSE)。
