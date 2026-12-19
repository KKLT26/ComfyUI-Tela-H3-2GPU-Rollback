# Dual-GPU Verification on Kaggle (`2× Tesla T4`)

Reproduce Zero-NCCL 2-GPU Tensor Parallelism on MiniMax H3 using Kaggle's **`GPU T4 x2`** environment (`2× 15 GB` Turing `sm_75`, ~30 GB RAM).

## Test Profile

- **Architecture (`sm_75`)**: Same Turing compute capability as `RTX 2080 Ti`.
- **VRAM Pressure (`15 GB × 2`)**: A ~21 GB INT8 ConvRot MiniMax H3 DiT exceeds a single 15 GB T4 (`31/50` blocks resident, 19 blocks streamed per step). With `--tp-devices 0,1`, per-GPU weight VRAM drops to ~10.5 GB and reaches **`50/50` full residency**.
- **Interconnect**: Non-P2P topology exercises the **Pinned Host Bounce** path of `PeerChannel`, establishing a conservative lower bound (`1.67×–2.00×`) compared to NVLink or PCIe P2P systems.

## Usage

1. Create a Kaggle Notebook and import `tela_h3_2gpu_tp_kaggle_2xt4.ipynb`.
2. Configure sidebar settings:
   - **Accelerator**: `GPU T4 x2`
   - **Internet**: `On`
3. Attach `tela-patch/tela_2gpu_tp_eval.patch` as a Kaggle Dataset (or set `PATCH_URL` in Cell 2).
4. Execute Cells 1–6 sequentially.
5. Stop the session when finished to conserve weekly GPU quota.

## Measured Results (`2× Tesla T4`)

| Workload | `1× T4` | `2× T4 TP` | Speedup | Residency | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `480p` (`832×480`), `73f` DiT | `104.8 s` | `62.9 s` | **`1.67×`** | `31/50 → 50/50` | Visually identical |
| `672p` (`1184×672`), `73f` DiT | `221.3 s` | `126.2 s` | **`1.75×`** | `31/50 → 50/50` | PSNR `34.35 dB` / SSIM `0.950` |
| `tela serve` warm E2E (`:branch`, 8-step) | `225.8 s` | `113.2 s` | **`2.00×`** | `31/50 → 50/50` | Full BF16 LoRA |
| `672p` (`1184×672`), `124f` (`5.17 s`) `:branch` | — | `comm = 14.9%` | Stable, 0 OOM | **`50/50`** | — |
