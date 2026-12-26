# v0.5.1 维护收官说明与物理 `2× RTX 4090 D`（SM89）ComfyUI 完整工作流实测

> **版本定位**：`v0.5.1` 冻结底层 CUDA/并行核心架构，定位为 **稳定性、内存占用与诊断体验优化维护版本**，所有默认推理与画质路径与 `v0.5.0` 保持 **100% 一致**。

---

## 一、`v0.5.1` 改动清单（全部向后兼容、零默认画质变化）

| 模块 | 改动内容 | 默认行为变化 |
| :--- | :--- | :--- |
| **Remote VAE 内存与拷贝优化**（`tela_bridge.py`） | 1. 单批次（`batch = 1`）直接返回张量，移除冗余 `torch.cat`（理论减少一次完整 FP32 张量分配：243 帧 768p 约 `3.01 GB`，362 帧 768p 约 `4.48 GB`）。<br>2. 新增 `TelaClient.vae_decode_raw()` + `_load_safetensors_tensor_zerocopy()`，使用预分配 `bytearray`（`readinto`）与 `torch.frombuffer` 减少 HTTP 响应与 Safetensors 解析中的额外复制。<br>3. 严格校验 `Content-Length`、截断响应（抛 `IncompleteRead` 并重置连接，避免 `BufferError`）与 Safetensors 偏移/形状/字节长度一致性。<br>4. 保留原版 `.div_(255.0)`，确保优化前后 U8 与 F32 输出 **100% 逐位一致**（`torch.equal == True`）。 | 数值逐位不变，仅减少额外内存复制与峰值分配 |
| **`p2p-bench` 跨平台诊断修正**（`p2p_bench.cu`） | 修复 Linux 环境下误将驱动模式打印为 `WDDM/Driver` / `WDDM/Standard` 的显示瑕疵（仅 Windows 显示 `TCC/WDDM`，Linux 显示 `CUDA Driver` / `Linux/Native`），并更新 `≥ 20 GiB` 双卡的 `SP2` 推荐文案。 | 仅诊断文本修正 |
| **显存钩子与注意力日志增强**（`tela_bridge.py` / `dit.cpp` / `pipeline.cpp`） | 1. `/v1/h3/eval` 响应新增 `attn_mode=dense|spark` 字段并在 ComfyUI 日志打印。<br>2. `_wrapped_free_memory` 触发 `/free` 前打印 `req / real_free / target / for_dynamic` 诊断信息（保留原 `4 GiB` 安全阈值不变）。 | 纯日志增强，零行为变化 |
| **实验性 Pass 2 跳过 Dense 开关**（默认关闭） | 新增 `TELA_SPARK_PASS2_SKIP_DENSE=1`（**默认关闭**）：仅在显式开启、`spark != off` 且严格匹配 SelfLift Pass 2 特征（与前序 Pass 1 同帧数、空间放大且起始 sigma 衔接 `< 0.95`）时，向 `/v1/h3/eval` 传递 `spark_warmup=0`。普通低降噪重绘不受影响。*注：该实验开关尚未完成双 4090 D 成片主观画质复验，仅作可选实验项。* | **默认关闭**，开启才生效 |
| **ComfyUI 2-Pass 压测日志解析脚本**（`scripts/bench_comfyui_2pass.py`） | 修正早期测试脚本的日志串轮问题（按最后一次 `got prompt` 边界切片）与新版 `prep/ref/eval/res/attn` 及 `Remote VAE decode OK` 正则，轮询间隔收敛至 `0.25 s`。 | 独立工具脚本 |

---

## 二、物理 `2× RTX 4090 D`（SM89）实测数据

### 1. 测试环境与工作流条件
- **硬件拓扑**：`2× NVIDIA GeForce RTX 4090 D`（`sm_89`，单卡 `23.54 GiB`，`114 SMs`，PCIe Gen4 ×16，Linux 6.8，驱动 `610.43.03`，112 GiB RAM，**CUDA P2P 双向互通**）。
- **软件与模型**：Linux，ComfyUI `v0.50.0`（原生已开启真实 `spark-attn`），`v0.5.0` 正式版 Linux 预编译包；官方统一示例工作流 [`examples/director_2pass_tela_continue_bridge_workflow.json`](../examples/director_2pass_tela_continue_bridge_workflow.json)。
- **生成参数**：`1344×768`（768p）、2-Pass SelfLift（`8` 步低分 + `4` 步高分 = `12` 步）、Spark ON、Audio ON；底模 `minimax_h3_fl2va_pruned_int8_convrot.safetensors`，LoRA `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors @ 0.75`，文本编码器 `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`，视频 VAE `minimax_h3_video_vae_int8_convrot.safetensors`。

### 2. `p2p-bench` 通信与 SP2 微基准
- 数值自检：**`peer_mismatch = 0`**，**`sp2_comm` 6/6 PASS**（含物理 `p2p_odd`）。
- `205.1 MiB` BF16 `[20000 × 5376]`（10 次均值）：

| 传输方式 | 单次 AllReduce 均值 | 100×（1 步参考） | 有效单向带宽 | 状态 |
| :--- | ---: | ---: | ---: | :---: |
| **`p2p`** | **`11.200 ms`** | `1120.0 ms` | **`19.20 GB/s`**（双向 `38.40 GB/s`） | PASS |
| **`host_exchange`**（chunk=16 MiB） | `20.525 ms` | `2052.5 ms` | `10.48 GB/s`（8 MiB 最优 `19.843 ms`） | PASS |
| `host_pipeline` | `25.007 ms` | `2500.7 ms` | `8.60 GB/s` | PASS |
| `host_bounce` | `25.453 ms` | `2545.3 ms` | `8.45 GB/s` | PASS |

- **TP2 vs SP2 每层通信微基准**（`mode=p2p, 20000×5376, 15 iters`）：
  - TP2（2× AllReduce）：`24.278 ms/层`（50 层 `1.21 s/步`，8 步 `9.71 s`）
  - **SP2（AllGather + AllToAll）**：**`9.915 ms/层`**（`AG 5.808 ms + A2A 4.107 ms`，50 层 `0.50 s/步`，8 步 `3.97 s`）→ **通信耗时 `-59.2%`（`2.45×`）**（注：微基准为 `20,000` 行，实际 15 秒高分阶段为 `109,105` 行，不可直接线性套用）。

### 3. ComfyUI 官方 768p 2-Pass 工作流端到端实测

| 场景 / 配置 | 轮次与种子 | 实际模式 / 驻留 | Pass 1 合计（稳态步） | Pass 2 合计（后续步均值） | 2-GPU VAE（服务端 / 墙钟） | 整片墙钟 | 备注 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **5s (`124f`)** 原生单卡 | `r0 / r1` (`20261202/03`) | `native` | `~10 s` | `~20 s` | 原生 | `88.88 s` / `85.09 s` | 单卡 5s 参考 |
| **10s (`243f`)** 原生单卡 | `r0` (`20261202`) | `native` | `21.0 s` (`~2.37 s/it`) | `50.0 s` (`~12.51 s/it`) | 原生 | **`148.83 s`** | 10s 单卡基线 |
| **10s** Tela `TP2 :branch` | `r1` (`20261203`) | `tp2 / p2p` · `50+50` | `27.33 s` (`2.61 s`) | `60.72 s` (`11.86 s`) | `6.64 s` / `11.14 s` | `154.83 s` | `r0=158.85 s` |
| **10s** Tela `SP2 :branch` (`auto`) | `r1` (`20261203`) | `sp2 / p2p` · `50+50` | `27.09 s` (`1.92 s`) | `50.07 s` (`9.04 s`) | `8.72 s` / `13.46 s` | **`139.29 s`** | 比 TP2 Branch 快 `15.54 s` (`-10.0%`) |
| **10s** Tela **`SP2 :fold`** | `r1` (`20261203`) | `sp2 / p2p` · `50+50` | **`17.29 s`** (`1.56 s`) | **`42.94 s`** (`7.95 s`) | `6.92~10.13 s` / `11.38~14.81 s` | **`123.30 s`** | 较原生 `-25.53 s (-17.2%)`；`r0=257.50 s`* |
| **15s (`362f`)** 原生单卡 | `r0` (`20261202`) | `native` | `35.0 s` (`~3.80 s/it`) | `88.0 s` (`~22.19 s/it`) | 原生 | **`221.06 s`** | 同种子 `20261202` |
| **15s (`362f`)** Tela **`SP2 :fold`** | `r0` (`20261202`) | `sp2 / p2p` · `50+50` | **`25.46 s`** (`2.48 s`) | **`77.03 s`** (`13.82 s`) | **`11.02 s` / `17.54 s`** | **`188.42 s`** | 同种子较原生 **`-32.64 s (-14.8%)`** |

### 4. 口径边界与局限说明（务必阅读）
1. **缺少单卡 `1× 4090 D Tela Fold` 对照**：高分后续步 `1.57×`（10s：`12.51s vs 7.95s`）与 `1.61×`（15s：`22.19s vs 13.82s`）均为 **Tela 双卡 SP2 Fold 相对 ComfyUI 原生单卡** 的对比（原生取进度条步均值、Tela 取后续步服务端耗时），包含引擎差异与双卡并行共同作用，不可直接解读为纯 1 卡→2 卡 Tela 加速比。
2. **种子说明**：10s 组的 `r0`（`20261202`）与 `r1`（`20261203`）种子相差 1；`10s SP2 Branch` vs `10s TP2 Branch`（均为 `r1 / 20261203`）以及 `15s Native` vs `15s SP2 Fold`（均为 `r0 / 20261202`）为严格同种子对比。
3. **首次 Fold 缓存构建差值**：`10s SP2 Fold r0 (257.50 s)` 与 `r1 (123.30 s)` 之间的 `134.20 s` 差值包含首次服务启动、`.telafold` 缓存构建与初始化开销，并非纯折叠耗时。
4. **未拆解端到端耗时**：以 15s SP2 Fold（`188.42 s`）为例，Pass 1（`25.46 s`）+ Pass 2（`77.03 s`）+ Remote VAE（`17.54 s`）占 `120.03 s`（`63.7%`），其余 `68.39 s`（`36.3%`）为 ComfyUI 其余阶段未逐节点拆解的端到端耗时（含文本编码、Latent 上采样、AudioVAE、归档与 H.264 保存等）。
5. **系统环境差异**：本轮 4090 D 实测在 **Linux + CUDA P2P** 下完成，不能直接等同于无 P2P 的 Windows WDDM 双消费卡环境表现。

---

## 三、`v0.5.1` 收尾核验记录

- **统一补丁（`tela-patch/tela_2gpu_tp_eval.patch`，68 文件，基于上游 `3fe81c8`）**：
  - SHA-256：`e8ed5ce5b2e6984e56335423c01906ba99d2219cacc23e081829b3bce08c0867`
  - 干净基线 `git apply --check` / `git apply` 0 冲突，68 文件逐文件比对 `0` 差异。
- **本机 RTX 2080 Ti CUDA 回归**：`--test-fold-fp32` 4/4 PASS、`--test-sp2-comm` 6/6 PASS、`--test-int8-swiglu-branch` 7/7 PASS、`--emulate --diag --iters 4` `peer_mismatch=0` PASS。
- **Python 回归测试**：6/6 PASS（U8 全 256 像素值 & F32 与 `v0.5.0` `torch.equal` 逐位一致；HTTP 正常/截断 `IncompleteRead` 无 `BufferError`/非法 `Content-Length`/HTTP 500/无 `Content-Length`；Safetensors 偏移与长度异常校验；`TELA_SPARK_PASS2_SKIP_DENSE` 默认关闭与 SelfLift Pass 2 严格隔离；`v0.5.0` 默认配置保持一致；4090 D 归档日志回放 0 串轮）。

