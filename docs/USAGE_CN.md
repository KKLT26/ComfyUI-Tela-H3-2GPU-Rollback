# 安装与参数说明（v0.5.2）

## 1. 部署步骤

1. 将上游原版 [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector)（H3 导演台，作者：拉拉拉的小黄瓜）安装至 `ComfyUI/custom_nodes/`。
2. 将本仓库 `comfyui-bridge/ComfyUI-Tela-H3-Bridge/` 复制至 `ComfyUI/custom_nodes/`。
3. 若启用 Tela 引擎，从 Releases 下载预编译包，解压 `tela.exe` 至：
   ```text
   ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe
   ```
   若暂不放置 `tela.exe`，工作流默认 `backend = auto` 也会零报错自动回退原生 `spark-attn` 链路运行（或手动切到 `backend = native`）。同构双卡自动启用 TP2/SP2，异构双卡自动启用 Split Mode。
4. **重启 ComfyUI（Windows 双卡重要提示）**：Windows 下 ComfyUI `v0.49+` 默认会把 `CUDA_VISIBLE_DEVICES` 设为 `0`（仅暴露第一张卡），请务必在启动命令中添加 **`--cuda-device all`**（若已通过环境变量或启动参数暴露双卡则无需重复设置；**如果添加启动参数后仍只识别一张显卡，请检查启动脚本中的 `CUDA_VISIBLE_DEVICES` 环境变量**）。重启后推荐导入全新三合一工作流 [`examples/director_2pass_tela_continue_bridge_workflow.json`](../examples/director_2pass_tela_continue_bridge_workflow.json)（旧版双节点工作流 [`examples/director_2pass_tela_rollback17f_workflow.json`](../examples/director_2pass_tela_rollback17f_workflow.json) 亦完全兼容）。

如需独立进程或远程节点方式运行，手动命令示例：
```bash
# 双卡 <20 GiB（TP2，非 P2P 自动启用 host_exchange）
./tela serve --listen 127.0.0.1:8765 --models /path/to/ComfyUI/models --tp-devices 0,1 --preload-codecs off

# 双卡 >=20 GiB（SP2 序列并行，通信量 -58%）
./tela serve --listen 127.0.0.1:8765 --models /path/to/ComfyUI/models --sp-devices 0,1 --preload-codecs off
```

---

## 2. 节点参数

### 2.1 `TelaH3RemoteModelLoader`（Backend Switch）

| 参数 | 可选值 / 默认值 | 说明 |
| :--- | :--- | :--- |
| `backend` | `auto` / `tela` / `native` | `auto`（默认）：本地服务在线或已放置 `bin/tela.exe`（且 `auto_launch=True`）时自动拉起 Tela 并跳过上游 PyTorch UNet 分配；未放置 `tela.exe` 时零报错自动回退原生链路。`tela` 强制走 Tela；`native` 强制走原生并停掉托管进程。 |
| `tela_url` | `http://127.0.0.1:8765` | `tela serve` 服务地址。 |
| `auto_launch` | `True` | `backend` 为 `auto` 或 `tela` 且指向本机地址时，自动在后台无窗口托管 `bin/tela.exe` 生命周期，并自动发现 `--video-vae-decode`（优先 `int8_convrot`，缺省回退 `fp16`）。 |
| `tp_devices` | `auto` / `0,1` / `split (...)` / `0` / `1` / `emulate2` | GPU 拓扑：`auto` 在同构双卡下启用双卡并行（`0,1`），异构双卡自动切入 **Split Mode（主卡常驻 DiT，副卡跑 Qwen3-VL / VAE）**，单卡走 GPU 0。v0.5.0 起非 P2P 双卡默认启用 **`host_exchange`（16 MiB）+ Gate 融合**，无需额外环境变量。 |
| `parallel_mode` | `auto` / `tp2` / `sp2` | 双卡并行算法（可选输入）：`auto`（默认）在两卡显存均 `≥ 20 GiB`（经验阈值，如双 2080 Ti 22G / 3090 / 4090 / 5090）自动启用 **SP2（`--sp-devices 0,1`，理论激活通信量 `-58.3%`、实测模拟微基准 `-58.1%`、双 T4 实测 DiT 通信 `-43.2%`，与单卡逐位一致；实际驻留率仍取决于分辨率/时长/LoRA）**；任一卡 `< 20 GiB`（如双 T4 / 4060 Ti 16G）自动启用 **TP2（`--tp-devices 0,1`，优先保权重驻留）**。亦可用环境变量 `TELA_PARALLEL_MODE` 覆盖。 |
| `lora_mode` | `auto` / `branch` / `fold` / `fold_legacy` | 默认 `auto`：单卡自动走 **FP32 `fold` + `.telafold` 持久化缓存**；双卡默认走 **`branch`（BF16 旁路，画质逐位基准，无冷启折叠耗时）**。**双卡固定 Turbo LoRA 连续批量出片**时，手动切 **`fold`** 可额外提速 ~12%–13%（首次生成 `.telafold` 缓存后重启 ~25s 秒命中）。`fold_legacy` 仅为旧版 BF16 舍入兼容调试项，不推荐日常使用。 |
| `spark` | `on` / `auto` / `off` | Spark 稀疏注意力开关，默认 `on`（所有底模启用，单步快 ~1.5×–1.8×，对比 Dense PSNR `40.46 dB`）；追求 100% Dense 零近似可切 `off`。 |
| `auto_free_vram` | `True` | 推理前自动清 ComfyUI 显存，推理后调用 `POST /free` 释放引擎显存（v0.5.0 权重借用零落盘）。**v0.5.2 新增 Windows 系统文件缓存自适应策略（`TELA_WIN_CACHED_READ=auto|1|0`）**：内存充足时自动复用 Windows OS 文件缓存加速 `/free` 恢复与流式加载，低内存主机自动回退 Direct I/O。当 spill 目录所在磁盘剩余空间 **`≥ 24 GiB`** 时，按宿主机内存自动分档 `--ram-budget`：`>72 GiB` 不限、`48–72 GiB` 默认 **`12gb`**、`<48 GiB` 默认 **`4gb`**（盘空间 `< 24 GiB` 时跳过自动预算；可用 `TELA_RAM_BUDGET=off|8gb|16gb` 与 `TELA_SPILL_DIR` 覆盖）；Windows 单卡需给桌面留显存防 WDDM 降速时可设 `TELA_VRAM_BUDGET`（如 `20gb` / `20480mb` / `off`）。 |

### 2.2 `TelaH3RemoteVAEProxy`（远程 / 双卡并行 INT8 Video VAE）

串联在视频 `VAELoader` 与导演台采样器之间，连入 `TelaH3RemoteModelLoader` 的 `device_plan` 输出即可：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `enabled` | `True` | 开启后经 `POST /v1/h3/vae_decode` 调用 Tela C++ 原生解码；物理双卡自动启用连续时间分块双卡并行（`TELA_VAE_PARALLEL=auto`，与单卡 `max_abs=0` 逐像素一致）。 |
| `return_dtype` | `u8` | `u8`（推荐默认，传输量仅 `f32` 的 1/4 且与 8-bit 视频等价）或 `f32`。 |
| `fallback_to_native` | `True` | Tela 离线、切 `native` 或服务端异常时自动无感退回 ComfyUI 原生 `VAELoader`。 |
| `bypass_in_split_mode` | `True` | 异构 Split 隔离模式下自动旁路，保护主卡 DiT 热驻留与副卡原生 VAE 分工。 |

### 2.3 `TelaH3SplitDeviceBind`（异构双卡副卡绑定）

随包工作流已预连，在同构双卡（`tp`/`sp`）、单卡（`single`）或 `native` 下**严格原样透传不改设备**；仅在异构 `split` 模式下自动将 Qwen3-VL 与 Video/Audio VAE 绑定到副卡实现主卡 DiT 50/50 热驻留。

### 2.4 `MiniMaxH3LatentContinueBridge`（三合一：直接续接 / 17 帧回退 / 前后拼接 A→B）

直接串联在 `MiniMaxH3TimelinePlanner`（`Segment Plan`）与 `MiniMaxH3FiniteSegmentVideoSampler`（`finite_plan`）之间，无需额外 KSampler：

| 参数 | 说明 |
| :--- | :--- |
| `mode`（节点顶部三枚快捷标签同步） | `off`（正常生成新镜头，零开销透传）；`continue_17f`（直接续接 / 17 帧无损回退）；`bidirectional_bridge`（前后纯潜空间拼接 A→B）。 |
| `clip_a` / `trim_a_steps_17f` | 前段镜头 A（可点「🎬 选镜头 A」打开可视化归档图库）。`trim_a_steps_17f = 0` 表示**直接续接不回退**；`≥ 1` 表示往前无损回退 `N × 17` 帧（可点 `⏮ 末帧` 预览衔接点或 `✂ 导出裁剪` 单独存片）。 |
| `clip_b` / `trim_b_steps_17f` | 仅 `bidirectional_bridge` 生效：后段镜头 B（点「🎬 选后段 B」选片，支持 `⇄` 互换 A/B），`trim_b_steps_17f` 可跳过 B 开头 `M × 17` 帧。**要求 A 与 B 分辨率一致且均经 `MiniMaxH3Archive17F` 归档**。 |
| `anchor_length` | 锁定潜空间锚点长度：默认 **`22f (7 tok, recommended)`**（推荐日常，~0.92s 动作/声景惯性，前后拼接需 `≥ 56f` 桥接，最佳 `73f/90f`）；**`39f (12 tok, long-context)`**（前后拼接需 `≥ 90f` 桥接，推荐 `107f/124f` 或 10 秒）；**`5f (2 tok)`** 紧凑锚点。 |
| `bridge_output` | 仅前后拼接生效：`full_spliced`（默认，纯潜空间拼合 `A前 + 过渡 + B后` 一步解码出全片，跳过 A/B 二次 VAE 编码，可继续归档/续接）；`bridge_only`（仅输出过渡段含锚点，可继续归档/续接）；`bridge_trimmed`（裁掉双端锚点仅导出纯中间过渡段供外部剪辑软件使用，归档为 `trimmed_<sha>.pt` 元数据档案，不参与二次 17f 回退续接）。 |
| `bridge_duration` | 仅前后拼接生效：默认 `follow_planner`（直接跟随导演台时长，需导演台分段数为 `1`），也可手动指定 5-token 对齐桥接时长。 |

> **兼容旧节点**：原 `MiniMaxH3Rollback17F`、`MiniMaxH3RollbackContinuePlan` 及面向自定义 KSampler 的低层节点 `MiniMaxH3BidirectionalBridgePrepare` / `MiniMaxH3BidirectionalBridgeSplice` 均保留注册，旧工作流无需修改即可打开。

---

## 3. 实战注意事项与画质取舍

1. **哪些优化零画质影响**：`host_exchange` + Gate 融合、SM75 `16 KiB` Spark 内核、SM75 INT8 GEMM `v2_auto`、SM75 `:branch` LoRA 优化、**SP2 双卡序列并行**、权重借用 `/free` & `.telafold` 缓存、**双卡并行 INT8 Video VAE**、以及 17 帧回退 / A→B 拼接中的 A/B 原片保留区——以上全部为 **逐位 / 逐像素无损（`PSNR = ∞ dB`、`max_abs = 0`）**。
2. **哪些设置会改变画质或细节**：
   - **`lora_mode = fold`（FP32）vs `branch`**：折叠进 INT8 会产生一次重定量化噪声，主体观感接近但细部背景与部分种子音轨会变化（相对 `branch` PSNR ~`19.5–21 dB`）；画质/对齐优先请用 `branch`，追求速度优先用 `fold`。
   - **`spark = on` vs `off`**：稀疏注意力对 Dense 有极轻微近似（PSNR `40.46 dB` / SSIM `0.9791`），肉眼极难分辨。
   - **TP2 vs 单卡**：同档画质无退化，但因跨卡 AllReduce 浮点累加顺序差异存在数值微漂（PSNR `34.35 dB`）；需要与单卡 100% 逐位一致请用 **SP2**。
3. **步数设置**：导演台开启二采（`secondPass = true`）推荐 `BasicScheduler = 12` 步（8 低 + 4 高）；关闭二采单阶段挂 8 步 Turbo LoRA 时改 `8` 步即可。
4. **跨模式续接约束**：在**分辨率**与 **`lowres_scale`** 保持一致的前提下，归档潜空间支持跨引擎（`tela <-> native`）、跨采样模式（`2-Pass <-> 单采`）及换底模/LoRA/时长续接。

---

## 4. 缓存结构与本地 HTTP 接口

- 完整归档：`ComfyUI/user/h3_full_latents/<stream_sha256>.pt`（默认上限 `10 GiB`，可用 `H3_FULL_LATENT_LIMIT_GB=0` 取消上限）
- 裁切缓存：`cut_<file_sha256>.pt`、`cut_stream_<stream_sha256>.pt`
- `.telafold` 持久化折叠缓存：`~/.cache/tela/h3_fold_cache/`（可用 `TELA_FOLD_CACHE_DIR` 指定目录或 `TELA_FOLD_CACHE=off` 关闭）
- 裁剪导出目录：`ComfyUI/output/h3_director_cuts/<name>_rb<steps>_<frames>f.mp4`
- 路由端点（仅监听回环地址并校验路径边界）：`GET /h3-rollback/clips`、`GET /h3-rollback/media`、`POST /h3-rollback/export`、`POST /h3-canvas/rollback`

---

## 5. 故障排查

| 错误 / 现象 | 原因 | 处理方式 |
| :--- | :--- | :--- |
| `tela.exe not found` | 未在默认目录找到可执行文件 | 将 `tela.exe` 置于插件 `bin/` 目录或配置环境变量 `TELA_EXE`。 |
| `No full-latent archive found` | 输入视频未经 `MiniMaxH3Archive17F` 归档或已被重新编码 | 选择经归档链路生成的原片或由节点导出的裁剪视频。 |
| Windows 双卡只识别到 1 张卡（仅用 GPU 0） | ComfyUI `v0.49+` 在 Windows 默认设置 `CUDA_VISIBLE_DEVICES=0`，或启动脚本里手动写了 `CUDA_VISIBLE_DEVICES=0` | 在 ComfyUI 启动脚本中加入 **`--cuda-device all`**；如果添加后仍只识别一张显卡，请检查启动脚本或系统环境变量中的 `CUDA_VISIBLE_DEVICES`。 |
| Windows 单卡跑 10s 高分二采第 2 段突然变慢 | 浏览器挂多段高清预览导致亮机卡撞上 WDDM 显存墙，或旧版 Direct I/O 反复读盘 | 升级至 **`v0.5.2`**（默认 `TELA_WIN_CACHED_READ=auto` 自动走系统文件缓存）；减少浏览器常驻视频预览标签，必要时设 `TELA_VRAM_BUDGET=20gb` 留出显示余量。 |
| A→B 拼接报分辨率不一致 / 桥接时长过短 / 多分段报错 | A 与 B 分辨率不同、`39f` 锚点配了 `<90f` 时长，或导演台分段数 `≥ 2` | 确保 A/B 同分辨率；`22f` 锚点配 `≥ 56f`，`39f` 锚点配 `≥ 90f`；导演台分段数设为 `1`。 |
| 缺少 `cublasLt64_13.dll` 或 `MSVCP140*.dll` | 预编译 `tela.exe` 依赖 CUDA 13 运行库与 VC++ 2015–2022 Redistributable | `backend = auto` 会自动提示并回退原生 ComfyUI；需启用 Tela 时装 PyTorch `cu130+`、`pip install nvidia-cublas`（CUDA 13）或 CUDA Toolkit 13.x。 |
| 复用外部 `tela serve` 出现 `TP` 不一致告警 | 手动提前启动的服务占用了 8765 端口 | 关掉外部残留 `tela serve` 进程，或以期望的 `--tp-devices` / `--sp-devices` 重启。 |
| `CUDA error: no kernel image` | 显卡计算能力不在 `sm_75/86/89/120` 范围内 | `sm_70`（V100）/ `sm_61`（P40）/ `sm_80`（A100）需切换 `backend = native`。 |
