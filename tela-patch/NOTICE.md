# Tela Zero-NCCL 2-GPU TP2/SP2 + Dual-GPU Video VAE + Pure-Latent DiT Eval Patch

## Upstream Attribution & License

- **Upstream Repository**: `sfumato-ai/tela` (https://github.com/sfumato-ai/tela)
- **Base Commit**: `3fe81c80b3816c9b7093b0194d58de0f2c18cdc5` (`v0.5.24`)
- **License**: **Business Source License 1.1 (BUSL-1.1)** — see `LICENSE-BUSL-1.1` in this directory (ScrapeGraphAI Inc., Change Date `2030-12-07` → Apache-2.0).

## Patch Summary (68 Files)

1. **Zero-NCCL 2-GPU Megatron Tensor Parallelism (`TP2`) & Ulysses Sequence Parallelism (`SP2`)**
   - Native Windows + Linux `PeerChannel` (`native/src/kernels/common/peer_comm.{h,cu}`): auto-selects direct CUDA P2P (NVLink / PCIe P2P with 256 B round-trip self-test) and defaults non-P2P topologies to **`host_exchange`** (2-hop 16 MiB chunked full-duplex pipeline + AR#2/MLP residual Gate fusion), with `host_pipeline` and `host_bounce` retained via `--tp-transport` / `TELA_TP_TRANSPORT`.
   - **TP2 (`--tp-devices 0,1` / `TELA_TP_DEVICES=0,1`)**: shards weights and compute across 2 GPUs (`56 → 28` attention heads, `14336 → 7168` FFN), halving per-GPU weight VRAM (`~10.5 GB/GPU`) for `50/50` DiT residency on `2× 16 GB–24 GB` GPUs.
   - **SP2 (`--sp-devices 0,1` / `TELA_SP_DEVICES=0,1`, `--sp-emulate 2`)**: Ulysses 2-GPU sequence parallelism (`AllGather h` + 28-head QKV/Attention + `AllToAll attn_out` + local half-sequence OutProj/MLP with `norm::Range`/`row_mod` alignment, local Gate fusion, and symmetric dual-rank Spark Reblock cache coordination), cutting per-layer activation communication volume by **-58.3%** while preserving **100% bit-exact Dense & Spark parity with single GPU**.
   - Environment-variable activation (`TELA_TP_DEVICES`, `TELA_SP_DEVICES`, `TELA_TP_EMULATE`, `TELA_SP_EMULATE`, `TELA_TP_TRANSPORT`, `TELA_TP_AR_GATE_FUSE`, `TELA_TP_FC2_OVERLAP`) across CLI, `tela serve`, and `tela.dll`/`libtela.so` C API callers.
   - **TP2 / SP2 `:branch` BF16 LoRA Slicing** (`dit_branch.cpp`): preserves full BF16 LoRA quality across both shards (`QKV` halved in SP2; all 4 linears sharded in TP2), with exact per-shard VRAM budget accounting.
2. **SM75 (Turing) CUDA Kernel Optimizations & 4-Layer H3 Profiler (`v0.4.0` / `v0.4.1`)**
   - **SM75 Spark INT8 Attention (`exact.cu`)**: `16 KiB` single-buffer SMEM + register prefetch (`TELA_SM75_SPARK_MODE=16k|32k|baseline`, default `16k`, bit-exact).
   - **SM75 INT8 GEMM (`int8_sm75.cu`)**: double-buffered fragment preload, 2 blocks/SM `dual_swiglu`, shape-adaptive L2 swizzle `v2_auto(sw4/sw8)` (`TELA_SM75_GEMM_MODE=auto|baseline|v2|v2s8`, bit-exact).
   - **SM75 `:branch` LoRA Turbo (`lora/branch.cu`, default ON, bit-exact)**: `MaxN=64` + `16 KiB` single-buffer SMEM + 8-way L2 CTA swizzle (`TELA_SM75_LORA_OPT=auto|on|off`).
   - **Opt-In INT8 Branch SwiGLU Fusions (`TELA_INT8_BRANCH_SWIGLU_FUSE=off|up_swiglu|fc1_swiglu`, default `off`)**.
   - **4-Layer H3 Profiler (`core/h3_profiler.{h,cpp}`)**: per-rank CUDA event pools with 4-linear `:branch` LoRA split, Spark stage breakdown, and dual-GPU DMA telemetry (`TELA_H3_PROFILE=1`).
3. **FP32-Accumulated INT8 Fold, Zero-Spill `/free` Weight Borrowing & Persistent `.telafold` Cache (`v0.5.0` M2.6 / M2.7)**
   - **FP32 INT8 ConvRot Fold (`TELA_H3_INT8_FOLD_FP32=1`)**: fixes legacy BF16 accumulation precision loss when folding small-delta Turbo LoRAs into INT8 ConvRot weights, while preserving upstream BF16 oracle behavior when unset.
   - **Persistent `.telafold` Cache (`fold_cache.{h,cpp}`)**: stat-indexed base digest + atomic write + cross-process file lock + dual-GPU shared-fold deduplication (`TELA_FOLD_CACHE=on|off`, `TELA_FOLD_CACHE_DIR`), cutting repeat cold start to ~25 s.
   - **Zero-Spill `/free` Weight Borrowing (`dit_weights.cpp`, `spill_file.{h,cpp}`)**: parks unmodified / `.telafold`-backed blocks with `0 MiB` NVMe spill rewrite on `POST /free`.
4. **Native Dual-GPU Parallel Video VAE & Pure-Latent HTTP Endpoints (`v0.5.0` M2.8)**
   - **Dual-GPU `ViT3DDecoder` Temporal Parallel Decode (`video_vae.{h,cpp}`, `TELA_VAE_PARALLEL=auto|1|0`)**: contiguous temporal chunk split across 2 physical GPUs with 5-frame FP16 seam blend for **100% bit-exact parity (`max_abs = 0`)**.
   - **Pure-Latent Single-Step DiT Endpoint (`POST /v1/h3/eval`)**: in-memory `safetensors` velocity RPC supporting 1-GPU CUDA Graph, TP2, and SP2, Drift-Control per-row `video_rows_t` / `audio_rows_t`, PDD & HorizonBasis heads.
   - **Standalone Video VAE Decode Endpoint (`POST /v1/h3/vae_decode`)**: lazy text-encoder/tokenizer checks, automatic `minimax_h3_video_vae_fp16.safetensors` fallback, and aligned `BF16`/`F16`/`F32` -> `U8`/`F32` decode.
5. **Micro-Benchmark (`p2p-bench`) & Checkpoint Compatibility**
   - Measures real AllReduce bandwidth (`--diag --markdown`), plus `--test-fc2-overlap`, `--test-int8-swiglu-branch`, `--test-sp2-comm`, and `--test-fold-fp32`; adds compatibility for ComfyUI-packaged `qwen3vl` and INT8 ConvRot checkpoints.

## Build Instructions

```bash
git clone https://github.com/sfumato-ai/tela.git
cd tela
git checkout 3fe81c80b3816c9b7093b0194d58de0f2c18cdc5
git apply --check /path/to/tela-patch/tela_2gpu_tp_eval.patch
git apply /path/to/tela-patch/tela_2gpu_tp_eval.patch

# Linux (75=Turing, 86=Ampere, 89=Ada, 120=Blackwell)
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75;86;89;120" -DTELA_TESTS=OFF -DTELA_ROOFLINE_BENCH=OFF
cmake --build build --target tela tela-cli p2p-bench -j
```

**Windows (Visual Studio 2022 x64 Native Tools Command Prompt + CUDA Toolkit 12.8+ / 13.x + Ninja):**
```powershell
cmake -S native -B build_win64 -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES="75;86;89;120" -DTELA_TESTS=OFF -DTELA_ROOFLINE_BENCH=OFF
cmake --build build_win64 --parallel --target tela tela-cli p2p-bench
```
