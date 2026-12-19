# Tela Zero-NCCL 2-GPU Tensor Parallelism + Pure-Latent DiT Eval Patch

## Upstream Attribution & License

- **Upstream Repository**: `sfumato-ai/tela` (https://github.com/sfumato-ai/tela)
- **Base Commit**: `3fe81c80b3816c9b7093b0194d58de0f2c18cdc5` (`v0.5.24`)
- **License**: **Business Source License 1.1 (BUSL-1.1)** — see `LICENSE-BUSL-1.1` in this directory (ScrapeGraphAI Inc., Change Date `2030-12-07` → Apache-2.0).

## Patch Summary (30 Files)

1. **Zero-NCCL 2-GPU Megatron Tensor Parallelism (`--tp-devices 0,1` / `TELA_TP_DEVICES=0,1`)**
   - Native Windows + Linux `PeerChannel` (`native/src/kernels/common/peer_comm.{h,cu}`): auto-selects direct CUDA P2P (NVLink / PCIe P2P) and falls back to Pinned Host Bounce on non-P2P topologies.
   - Shards weights and compute across 2 GPUs (`56 → 28` attention heads, `14336 → 7168` FFN), halving per-GPU weight VRAM (`~10.5 GB/GPU`) for `50/50` DiT residency on `2× 16 GB–24 GB` GPUs.
   - Environment-variable activation (`TELA_TP_DEVICES=0,1`, `TELA_TP_EMULATE=2`) across CLI, `tela serve`, and `tela.dll`/`libtela.so` C API callers.
   - **TP `:branch` BF16 LoRA Slicing** (`dit_branch.cpp`): preserves full BF16 LoRA quality across both shards.
2. **Pure-Latent Single-Step DiT Endpoint (`POST /v1/h3/eval`)**
   - In-memory `safetensors` velocity endpoint supporting 1-GPU CUDA Graph and 2-GPU TP (`:fold` / `:branch`), session/refiner/cond caching, Drift-Control per-row `video_rows_t` / `audio_rows_t`, PDD & HorizonBasis heads.
   - `--preload-codecs off` leaves Qwen3-VL / Video VAE / Audio VAE in ComfyUI while `tela serve` allocates only DiT weights.
3. **Micro-Benchmark (`p2p-bench`) & Checkpoint Compatibility**
   - Measures real AllReduce bandwidth on dual-GPU topologies; adds compatibility for ComfyUI-packaged `qwen3vl` and INT8 ConvRot checkpoints.

## Build Instructions

```bash
git clone https://github.com/sfumato-ai/tela.git
cd tela
git checkout 3fe81c80b3816c9b7093b0194d58de0f2c18cdc5
git apply --check /path/to/tela-patch/tela_2gpu_tp_eval.patch
git apply /path/to/tela-patch/tela_2gpu_tp_eval.patch

# Linux (75=Turing, 86=Ampere, 89=Ada, 120=Blackwell)
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75;86;89;120" -DTELA_TESTS=OFF
cmake --build build --target tela tela-cli p2p-bench -j
```

**Windows (Visual Studio 2022 x64 Native Tools Command Prompt + CUDA Toolkit 12.8+ / 13.x + Ninja):**
```powershell
cmake -S native -B build_win64 -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES="75;86;89;120" -DTELA_TESTS=OFF
cmake --build build_win64 --parallel --target tela tela-cli p2p-bench
```
