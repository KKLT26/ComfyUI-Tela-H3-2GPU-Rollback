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
- **零 NCCL 通信层（`PeerChannel`）**：支持 Windows / Linux 双平台（`native/src/kernels/common/peer_comm.{h,cu}`），自动探测直连 CUDA P2P（NVLink / PCIe P2P），执行 256B P2P 往返探针校验；无 P2P / 跨主机桥（PHB）拓扑下提供三种锁页主机中转路径：`host_bounce`（经典 4 跳保底默认）、`host_pipeline`（RS+AG 分块流水线）与 **`host_exchange`（2 跳完整交换 + 独立 D2H/H2D 全双工分块流水线；实机物理 `2× Tesla T4` 诊断测速比 `host_bounce` 提速 `1.64×`、甚至略快于 PHB 直连 `p2p` `1.07×`，真实 672p 6 步生成通信耗时降 `41.0%`、成片像素 PSNR = `∞ dB` 比特级完全一致）**，均通过 `--tp-transport` / `TELA_TP_TRANSPORT` 与 `--tp-chunk-mb` / `TELA_TP_CHUNK_MB` 切换。
- **双卡硬件诊断工具（`p2p-bench.exe --diag --markdown`）**：零新增 DLL 依赖动态调用 NVML，自动读取系统/WDDM/驱动、两张卡真实 PCIe 代际与通道宽度、P2P 探测、多轮独立数据双缓冲复用数值校验（覆盖 A/B、Chunk 扫测与多尺寸扫测，失败返回非零退出码 `2`）并输出一键可复制的 Markdown 诊断报告。
- **长时间运行稳定性（v0.1.1+）**：`PeerChannel` 生产默认关闭 CUDA Event 通信计时（`--tp-timing off`；开启时在每次 `evaluate_step()` 自动结算并设上限），双卡线程同步采用异常安全 `run_with_peer`（主卡异常时必等待副卡线程收束），避免长会话 Event 累积或悬空引用。
- **权重与计算切分**：双卡切分注意力头（`56 -> 28`）与 FFN 隐藏维（`14336 -> 7168`），单卡 DiT 权重占用由约 `21 GB` 降至约 `10.5 GB`，在 `2× 16 GB–24 GB` 设备上实现 `50/50` 全层常驻。
- **双卡 `:branch` LoRA 并行**：支持跨卡 BF16 LoRA 分支计算（`dit_branch.cpp`），同时兼容 `:fold`。
- **纯潜空间单步接口（`POST /v1/h3/eval`）**：配合 `--preload-codecs off`，仅在引擎侧分配 DiT 权重，支持单卡 CUDA Graph 与双卡 TP、Drift-Control 逐行时间步（`video_rows_t` / `audio_rows_t`）、PDD 与 HorizonBasis，`GET /health` 与每步响应头实时回报 `tp_world / tp_mode / tp_devs / resident_blocks / peer_resident_blocks`，Qwen3-VL 与 VAE 仍由 ComfyUI 管理。
- **启用方式**：支持 `--tp-devices 0,1`、`--tp-host-bounce on`、`TELA_TP_DEVICES=0,1`、`TELA_TP_HOST_BOUNCE=1` 与 `TELA_TP_EMULATE=2`（覆盖 CLI、HTTP 服务及 C API）。

### ComfyUI 桥接与 17 帧潜空间回退插件（`comfyui-bridge/ComfyUI-Tela-H3-Bridge/`）
- **惰性后端调度（`TelaH3RemoteModelLoader`）**：支持 `auto` / `tela` / `native` 切换。在默认 `auto` 模式下，只要本地服务在线或已放置 `bin/tela.exe`（且通过 Windows CUDA 13 / VC++ 运行库预检，`auto_launch=True`），即通过 ComfyUI Lazy Input 跳过上游 PyTorch UNet 分配（`0 VRAM`），自动解析上游 `UNETLoader` 与启用中的 `LoraLoaderModelOnly`，无窗口托管后台 `bin/tela.exe` 子进程，推理前自动清理 ComfyUI `comfy-aimdo` 显存缓冲，并在推理间隔调用 `/free` 释放显存；未放置 `tela.exe` 或缺少 `cublasLt64_13.dll` 时零报错自动回退至原生 `spark-attn` 链路（并给出明确提示）。
- **同构双卡 TP + 异构双卡分工（Split Mode）与真实遥测**：`tp_devices = auto` 自动校验两张卡的 SM 架构、显存与 SM 数量比例——同构双卡自动开启 2-GPU TP（`0,1`），异构混插（如 `4090 + 3060 12G`、`5090 + 3090`、`3090 + 2080 Ti`、甚至 `4090 + 1080 Ti`）自动切入 **Split Mode（主卡常驻 Tela DiT，副卡承担 Qwen3-VL 文本编码与视频/音频 VAE）**。节点通过结构化 `TELA_DEVICE_PLAN` 输出（零全局共享状态）直连默认工作流已内置的 `TelaH3SplitDeviceBind`（遵循 ComfyUI 官方 `deepclone_multigpu` + `register_load_device` 规范；在 `single` / `tp` / `native` 或单卡环境下严格原样透传不改设备），配合按实际连线校验的 GPU 显存隔离钩子，实现主卡 50/50 热驻留不反复 `/free`、副卡编解码不被驱逐（仍保留 latent/条件经本机 HTTP 的轻量传输）。每步日志与 `active_backend` 实时显示 `TP=2(...)` 或 `SPLIT(dit=GPU0,aux=GPU1,hot)` 状态。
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

#### 物理 `2× Tesla T4` 四种通信路径实测对比（`v0.3.0-beta.1`, `p2p-bench --diag`, `205.1 MiB`）

| 通信方式 | 单次 AllReduce | 100 次（1 步） | 有效带宽（单向 / 双向） | 相对 `host_bounce` | 数值校验 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `host_bounce`（v0.1.1 默认） | `68.708 ms` | `6,870.8 ms` | `3.13 / 6.26 GB/s` | `1.00×` | `PASS` |
| `host_pipeline`（RS+AG 流水线） | `56.882 ms` | `5,688.2 ms` | `3.78 / 7.56 GB/s` | `1.21×` | `PASS` |
| `p2p`（PCIe PHB 直连） | `44.797 ms` | `4,479.7 ms` | `4.80 / 9.60 GB/s` | `1.53×` | `PASS` |
| **`host_exchange`（`16 MiB` 分块）** | **`41.783 ms`** | **`4,178.3 ms`** | **`5.15 / 10.29 GB/s`** | **`1.64×`** | **`PASS`** |

- **物理 `2× T4` 真实 `1184×672, 73f` 生成对比（`seed=42`, `50/50` 常驻）**：
  - 无 LoRA 6 步：`host_bounce` 通信 `35.85 s`（占 DiT `27.7%`，带宽 `3.16 GB/s`，DiT `129.40 s`）→ **`host_exchange` 通信 `21.14 s`（占 DiT `17.1%`，通信降 `41.0%`，带宽 `5.35 GB/s` / `1.69×`，DiT 降 `4.5%` 至 `123.58 s`）**，解码视频帧像素完全一致（`PSNR = inf dB`）。
  - Turbo 8 步 `:branch` LoRA（`0.75`）：`host_bounce` DiT `197.63 s`（总 `303.89 s`）→ **`host_exchange` DiT `187.42 s`（省 `10.21 s` / `-5.2%`，总 `294.04 s`，峰值显存 `12.81 GiB`）**，解码视频帧像素完全一致（`PSNR = inf dB`）。
- **Windows 单卡模拟参考（`RTX 2080 Ti 22 GB`, PCIe Gen3 ×16 WDDM）**：`host_bounce 59.26 ms` → `host_pipeline 48.00 ms` → `host_exchange 40.85 ms`（通信层 `1.44×–1.46×`；真实 Windows 物理双卡实测数据持续征集中）。

#### `v0.4.0-beta.1` SM75 底层算子加速、四层 Profiler 与 M2.3 实测
- **默认开关策略**：
  - **SM75 Spark INT8 `16 KiB` 内核（`sm75_16k_sb2`）**：Turing（`sm_75`）**默认开启**，消除 `33 KiB > 32 KiB` 共享内存占用悬崖（`2 blk/SM`、0 寄存器溢出；可用 `TELA_SM75_SPARK_MODE=16k|32k|baseline` 切换），详见 [`docs/V040_M1_BENCHMARK.md`](./docs/V040_M1_BENCHMARK.md)。
  - **SM75 INT8 MMA GEMM（`v2_auto(sw4/sw8)`）**：Turing（`sm_75`）**默认开启**，双缓冲寄存器流水线 + 自适应 Swizzle 将全部 12 组 H3/VAE GEMM 推至实测峰值的 `81.0%–94.8%`（可用 `TELA_SM75_GEMM_MODE=auto|baseline|v2|v2s8` 切换），详见 [`docs/V040_M2_BENCHMARK.md`](./docs/V040_M2_BENCHMARK.md)。
  - **`host_exchange` AR#2 + MLP 残差 Gate 融合（M2.3-A）**：`host_exchange` 下**默认开启**（`TELA_TP_AR_GATE_FUSE=auto|on|off`），详见 [`docs/V040_M23A_BENCHMARK.md`](./docs/V040_M23A_BENCHMARK.md)。
  - **FC2 分块计算通信重叠（M2.3-B）**：**默认关闭（实验性）**，需显式 `TELA_TP_FC2_OVERLAP=on`（可选 `TELA_TP_OVERLAP_ROWS=<n>`），详见 [`docs/V040_M23B_BENCHMARK.md`](./docs/V040_M23B_BENCHMARK.md)。
  - **四层 H3 DiT + Spark + 双卡 Profiler**：**默认关闭**（`TELA_H3_PROFILE=1` 开启）。
  - **SM80+（RTX 30 / 40 / 50）**：本次 SM75 优化不改变这些架构的 Spark 和 INT8 GEMM 调度。双卡通信改动也适用于这些架构。
- **单卡 RTX 2080 Ti 2×2 消融实测（`1184×672, 129f, 8 步, --qkv-chunk 4096 --vram-budget 19gb`, Profiler OFF）**：
  - 原版基线（`A`）：DiT `173.4 s` / 整片 `203.6 s` → Spark `16k`（`B`）：`166.3 s`（`-4.1%`）→ GEMM `v2_auto`（`C`）：`158.4 s`（`-8.7%`）→ **组合默认（`D`）**：**DiT `156.7 s`（`-9.6%`）/ 整片 `185.3 s`（`-9.0%`）**；解码视频 `PSNR = inf dB`，解码 `f32le` 音频（`376,000` 采样）`max_abs = 0, bit_exact = True`。
- **物理 `2× Tesla T4` 实测（`bab71d7`, `1184×672, 73f, 8 步, :branch LoRA, 50/50 全常驻`）**：
  - B 组显式指定 `--tp-transport host_exchange --tp-chunk-mb 16`，启用 Gate 融合并关闭 Profiler。自动模式优先探测 P2P，不可用时回退至 `host_bounce`。B 组结果：DiT **`173.662 s`**（`CLI 283.7 s`），相比历史同配置 `v0.3.0-beta.1` `host_exchange`（`187.42 s`，跨会话历史对照）描述性下降 **`7.34%`**。
  - 实验性 FC2 重叠（`C/E/F/G`）：`AR#2` 末尾暴露等待降 `52.2%–60.5%`（C 对 B，E/F/G 对 D） 且 14/14 音视频解码哈希逐位一致，但同 chunk 墙钟 DiT 变化在 `-0.22%` 至 `+0.82%` 区间内（因此 `TELA_TP_FC2_OVERLAP` 保持默认关闭）。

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

> **双卡搭配建议**：建议使用**两张同型号显卡**（显存与算力一致），避免张量并行在每层同步时出现木桶效应；消费级双卡在不同主板 PCIe 拓扑（如 ×8/×8 vs 芯片组 ×4）下的实际加速比受通信带宽影响，建议先运行附带的 `p2p-bench.exe` 实测跨卡带宽。
>
> **Windows 预编译版运行库要求**：预编译 `tela.exe` 依赖 **CUDA 13 运行库（`cublasLt64_13.dll`）** 与 **Microsoft Visual C++ 2015–2022 Redistributable (x64)**。若你的 ComfyUI 已使用 PyTorch `cu130+` 或系统已装 CUDA Toolkit 13.x 即可直接运行；若仍为 CUDA 12 环境，可安装 `pip install nvidia-cublas`（CUDA 13）或 CUDA Toolkit 13.x，`backend = auto` 模式下缺库时会自动提示并无缝回退 ComfyUI 原生。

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
