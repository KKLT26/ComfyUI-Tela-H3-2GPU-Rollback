# 安装与参数说明

## 1. 部署步骤

1. 将上游原版 [Songssx/ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector)（H3 导演台，作者：拉拉拉的小黄瓜）安装至 `ComfyUI/custom_nodes/`。
2. 将本仓库 `comfyui-bridge/ComfyUI-Tela-H3-Bridge/` 复制至 `ComfyUI/custom_nodes/`。
3. 若启用 Tela 引擎，从 Releases 下载 `tela-2gpu-tp-win64-sm75_86_89_120.zip`，解压 `tela.exe` 至：
   ```text
   ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe
   ```
   若暂不放置 `tela.exe`，工作流默认 `backend = auto` 也会零报错自动回退原生 `spark-attn` 链路运行（或手动切到 `backend = native`）。双卡并行建议使用**两张同型号显卡**以避免木桶效应。
4. 重启 ComfyUI，导入 [`examples/director_2pass_tela_rollback17f_workflow.json`](../examples/director_2pass_tela_rollback17f_workflow.json)。

如需独立进程或远程节点方式运行，可将二进制放入 `scripts/` 后执行 `双击启动_双卡Tela.bat`，或手动运行：
```bash
./tela serve --listen 127.0.0.1:8765 --models /path/to/ComfyUI/models --tp-devices 0,1 --preload-codecs off
```

---

## 2. 节点参数

### `TelaH3RemoteModelLoader`（Backend Switch）

| 参数 | 可选值 / 默认值 | 说明 |
| :--- | :--- | :--- |
| `backend` | `auto` / `tela` / `native` | `auto`（默认）：本地服务在线或已放置 `bin/tela.exe`（且 `auto_launch=True`）时自动拉起 Tela 并跳过上游 PyTorch UNet 分配；未放置 `tela.exe` 时零报错自动回退原生链路（`spark-attn`，需 ComfyUI `v0.49.0+` 与 `comfy-kitchen 0.2.44+`；旧版可切 `sol-attn` 或旁路该节点）。`tela` 强制走 Tela；`native` 强制走原生并停掉托管进程。 |
| `tela_url` | `http://127.0.0.1:8765` | `tela serve` 服务地址。 |
| `auto_launch` | `True` | `backend` 为 `auto` 或 `tela` 且指向本机地址时，自动在后台无窗口托管 `bin/tela.exe` 生命周期。 |
| `tp_devices` | `auto` / `0,1` / `split (auto)` / `split (dit=0, aux=1)` / `split (dit=1, aux=0)` / `0` / `1` / `emulate2` | GPU 工作模式：`auto` 在同构双卡下启用 2-GPU TP（`0,1`），在异构双卡（如 `4090 + 3060`、`5090 + 3090`、`3090 + 2080 Ti`）下自动切入 **Split Mode（主卡常驻 Tela DiT，副卡跑 Qwen3-VL / VAE）**，单卡下走 GPU 0。也可手动选 `split (...)`、`0,1` 或 `0/1`。非 P2P 双卡可通过环境变量 `TELA_TP_TRANSPORT=host_exchange`、`TELA_TP_CHUNK_MB=16` 切换高速 2 跳完整交换流水线。 |
| `lora_mode` | `auto` / `branch` / `fold` | 默认 `auto`：双卡 TP 下自动使用 `branch`（BF16 旁路），单卡下自动使用 `fold`（INT8 折叠省显存）；也可手动指定。 |
| `spark` | `on` / `auto` / `off` | Spark 稀疏注意力开关，默认 `on`（所有底模均启用 Spark，Pass 2 单步提速约 `1.6x–1.8x`）；`auto` 遵循 `tela` 预设（非官方默认底模回退 Dense）；`off` 强制纯 Dense（`mma_int8`）。 |
| `auto_free_vram` | `True` | 进入 Tela 采样前自动清空 ComfyUI 模型及 `comfy-aimdo` DynamicVRAM cast buffer，采样结束后调用 `POST /free` 释放引擎侧显存。在 `≤ 64 GiB` 内存主机上（且临时盘剩余 `≥ 24 GiB`），插件自动附加 `--ram-budget 4gb --spill-dir <ComfyUI/temp/tela_spill>` 防止与 Qwen3-VL 争抢物理内存；可通过环境变量 `TELA_RAM_BUDGET`（如 `off` / `8gb`）与 `TELA_SPILL_DIR` 覆盖。 |

### `TelaH3SplitDeviceBind`（异构双卡分工 · CLIP & VAE 副卡绑定）

随包提供的 ComfyUI 标准工作流与无限画布 API 工作流已内置并连好此节点，无需手动连线：

| 参数 / 输出 | 说明 |
| :--- | :--- |
| `aux_device` | `auto (split aux)`（默认）：仅当上游 `device_plan` 为 `split` 模式时，才自动把 Qwen3-VL（`clip`）与视频/音频 VAE 绑定到规划的副卡；在 `tp`（同构双卡）、`single`（单卡）、`native` 或未连 `device_plan` 时**严格原样透传**，零报错且绝不干扰双卡 TP 显存。也可手动选 `gpu:1` / `gpu:0` / `default` / `cpu (clip only)`。 |
| `device_plan` | 连入 `TelaH3RemoteModelLoader` 的第 3 个输出 `device_plan`（`TELA_DEVICE_PLAN`），每次执行独立传递 `{mode, dit_gpu, aux_gpu, server}`，彻底无全局变量串工作流风险。 |
| `clip` / `video_vae` / `audio_vae` | 接入 `CLIPLoader` 与两个 `VAELoader` 输出并连给下游导演台节点；仅在两个 VAE 均已绑定至非 DiT 副卡且被下游消费时才启用 Split 显存隔离，主卡 Tela DiT 保持 50/50 热驻留不反复 `/free`，副卡模型亦不被驱逐。 |
| `backend_info` | 可选兼容输入（连 `active_backend` 字符串；优先读取 `device_plan`）。 |

### `MiniMaxH3Archive17F` / `MiniMaxH3Rollback17F` / `MiniMaxH3RollbackContinuePlan`

| 节点 / 参数 | 说明 |
| :--- | :--- |
| `MiniMaxH3Archive17F` | 串联在采样器与 `SaveVideo` 之间，归档单段及多段输出至 `ComfyUI/user/h3_full_latents/`。容量上限默认 `10 GiB`，可通过环境变量 `H3_FULL_LATENT_LIMIT_GB=0` 取消限制。 |
| `MiniMaxH3Rollback17F.enable` | 设为 `False` 时经 `ExecutionBlocker` 跳过回退计算及下游预览保存。 |
| `MiniMaxH3Rollback17F.rollback_steps` | 回退步数 `k`（步长 17 帧）。`0` 表示不裁切直接续接且不生成重复预览视频；支持对已裁切缓存继续回退。 |
| `MiniMaxH3Rollback17F.history_clip` | 默认 `(latest archived shot)` 指向最新归档；可通过节点内历史图库选择任意原片或裁剪缓存，亦可经 `video_path_override` 或外部 `video` 端口输入。 |
| `MiniMaxH3RollbackContinuePlan.enable` | 控制是否将回退潜空间注入下游 `Segment Plan`。 |

### 跨模式续接约束

在**分辨率**与 **`lowres_scale`** 保持一致的前提下，潜空间缓存支持跨引擎（`tela <-> native`）、跨采样模式（`2-Pass <-> 单采`）及更换底模、LoRA、步数与时长后的直接续接（跳过 VAE 二次编码）。

---

## 3. 缓存结构与本地 HTTP 接口

- 完整归档：`ComfyUI/user/h3_full_latents/<stream_sha256>.pt`
- 裁切缓存：`cut_<file_sha256>.pt`、`cut_stream_<stream_sha256>.pt`
- 裁剪导出目录：`ComfyUI/output/h3_director_cuts/<name>_rb<steps>_<frames>f.mp4`
- 路由端点（仅监听回环地址并校验路径边界）：`GET /h3-rollback/clips`、`GET /h3-rollback/media`、`POST /h3-rollback/export`、`POST /h3-canvas/rollback`

---

## 4. 故障排查

| 错误 / 现象 | 原因 | 处理方式 |
| :--- | :--- | :--- |
| `tela.exe not found` | 未在默认目录找到可执行文件 | 将 `tela.exe` 置于插件 `bin/` 目录或配置环境变量 `TELA_EXE`。 |
| `No full-latent archive found` | 输入视频未经 `MiniMaxH3Archive17F` 归档或已被重新编码 | 选择经归档链路生成的原片或由节点导出的裁剪视频。 |
| 缺少 `cublasLt64_13.dll` 或 `MSVCP140*.dll` | 预编译 `tela.exe` 依赖 CUDA 13 运行库与 VC++ 2015–2022 Redistributable | 在 `backend = auto` 下会自动提示并回退原生 ComfyUI；如需启用 Tela，使用 PyTorch `cu130+`、安装 `pip install nvidia-cublas`（CUDA 13）或安装 NVIDIA CUDA Toolkit 13.x 与 VC++ 运行库，也可将 `CUDA_BIN_DIR` 指向包含 `cublasLt64_13.dll` 的目录。 |
| 复用外部 `tela serve` 出现 `TP` 不一致告警 | 手动提前启动的单卡服务占用了 8765 端口，节点未重启它 | 关掉外部残留 `tela serve` 进程，或重启外部服务时显式传入 `--tp-devices 0,1`。 |
| Windows 双卡 WDDM 驱动 P2P 异常 | 个别主板/驱动声明支持 P2P 但实测报错 | v0.1.1+ 已自动做 256B P2P 探针校验并平滑回退锁页内存中转；也可手动设置环境变量 `TELA_TP_HOST_BOUNCE=1` 或传 `--tp-host-bounce on` 强制主机中转。 |
| `CUDA error: no kernel image` | 显卡计算能力不在 `sm_75/86/89/120` 范围内 | `sm_70`（V100）/ `sm_61`（P40）/ `sm_80`（A100）需切换 `backend = native`。 |
| 独立启动器沿用旧配置 | 参数持久化于 `scripts/tela_user_config.json` | 重新执行启动脚本并输入 `r` 重置配置。 |
