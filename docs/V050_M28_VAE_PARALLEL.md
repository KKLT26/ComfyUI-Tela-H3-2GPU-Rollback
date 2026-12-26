# Milestone M2.8: Native Dual-GPU Video VAE Temporal Parallel Decode & Standalone `/v1/h3/vae_decode` ComfyUI Proxy (`feat/v0.5.0-vae-parallel`)

> **Scope & Verification Boundary**
> - Section 3 records local **Windows 11 + single NVIDIA GeForce RTX 2080 Ti (21.78 GiB usable WDDM, SM75)** single-GPU & 2-rank emulation tests (`--tp-emulate 2`, `TELA_VAE_PARALLEL=0` vs `1`), standalone CUDA regressions (`p2p-bench.exe`), ComfyUI Bridge unit tests, and live `TelaH3RemoteVAEProxy <-> tela.exe serve` tests.
> - **Section 6 records the completed physical `2× Tesla T4` (15 GiB × 2, PHB, Linux SM75) verification** via `scripts/kaggle_vae_parallel_bench.py` on `feat/v0.5.0-vae-parallel @ 6b90d8c` (**100% PASS**: Stage 0 17/17 CUDA self-tests, Stage 1 bit-exact `/v1/h3/vae_decode` up to `1.84×`, Stage 2 E2E warm 73f 672p decode **`1.92×` (TP2) / `2.02×` (SP2)** and E2E wall **`164.06 s` (TP2) / `162.57 s` (SP2)** with **100% byte-identical MP4 SHA-256**).
> - Default behavior: `TELA_VAE_PARALLEL=auto` enables 2-GPU parallel Video VAE decode **only on physical 2-GPU runs** (`!emulate`, `dev1 != dev0`) with `num_chunks >= 2`, and stays single-GPU on 1-GPU / `--tp-emulate 2` unless explicitly set to `TELA_VAE_PARALLEL=1`.

---

## 1. Motivation & Design

After M2.7 (`feat/v0.5.0-fold-lifecycle @ 3ab1fd6`) cut 2× T4 8-step 73-frame `1184×672` warm DiT down to `147.26s` (SP2 FP32 Fold) / `150.80s` (TP2 FP32 Fold) and eliminated `/free` spill (`0.77–1.34s`, `0.0 MiB` spill), **Video VAE decode (`~30.8s` single-GPU on T4, ~17% of end-to-end time)** became the next largest sequential bottleneck — with GPU 1 sitting 100% idle during decode. Moreover, ComfyUI workflows (including `TimelineDirector`'s `MiniMaxH3SegmentVideoArchive`) still decoded Video VAE inside PyTorch on a single GPU.

M2.8 addresses both in two layers:

| Sub-Milestone | Scope | Key Mechanism |
|---|---|---|
| **M2.8-A** | Tela C++ native dual-GPU `ViT3DDecoder` temporal parallel decode (`video_vae.{h,cpp}`, `stages.h`, `codecs.cpp`, `pipeline.cpp`) | Contiguous temporal chunk split (`GPU 0: [0, split)`, `GPU 1: [split, num_chunks)`), independent per-rank `PinnedUploader` + `D2hStager` + CUDA stream, read-only shared host weights pinned once on main thread, single 5-frame FP16 seam transfer (`22.8 MiB` at `1184×672`) blended on GPU 0 via the exact `launch_blend_temporal` + `launch_finalize_frames` kernels for **100% bit-exact parity (`max_abs = 0`, `PSNR = ∞`)**. |
| **M2.8-B** | Standalone `POST /v1/h3/vae_decode` HTTP endpoint + ComfyUI `TelaH3RemoteVAEProxy` node (`engine/`, `serve/`, `comfyui-bridge/`) | Safetensors binary transport (`latent` `[1,24,T,H,W]` or `[24,T,H,W]` in `F32`/`BF16`/`F16` -> `frames` `[F,H,W,3]` in `U8` default or `F32`); lazy text-encoder/tokenizer checks in `Codecs` so standalone ComfyUI VAE decode works with zero text encoder or tokenizer on disk; drop-in ComfyUI `VAE` proxy compatible with both `VAEDecode` and `TimelineDirector` with automatic native fallback. |

---

## 2. Implementation Details

### 2.1 M2.8-A: Dual-GPU Temporal Split & Bit-Exact Seam Merge (`video_vae.{h,cpp}`)
- **Environment Control**: `TELA_VAE_PARALLEL=auto|1|0` (`auto` = enabled on physical 2-GPU `!emulate`, disabled on `emulate`; `1/on/true` forces parallel including `emulate2` validation; `0/off/false` forces 1-GPU).
- **Contiguous Chunk Split**:
  - H3 `ViT3DDecoder` splits video latents into `num_chunks` overlapping temporal windows (`k_tokens_chunk_size = 5`, `k_token_overlap = 2`, `k_frame_overlap = 5`, `k_clip_length = 17`).
  - When `num_chunks >= 2`, `split = num_chunks / 2`: GPU 0 executes chunks `[0, split)` writing frames `[0, seam_out_frame)` and retaining its final `part1` overlap in `pers0.dev_prev_overlap`; GPU 1 executes chunks `[split, num_chunks)` capturing the leading `seam_frames <= 5` FP16 frames of chunk `split` to `host_seam_next` and writing disjoint frames `[seam_out_frame + seam_frames, out_f)`.
  - After `peer_thread.join()`, GPU 0 uploads `host_seam_next` (`<= 22.8 MiB` at 672p), runs `launch_blend_temporal(pers0.dev_prev_overlap, dev_seam_next, seam_frames, ...)` and `emit_decode_frames(...)` into `[seam_out_frame, seam_out_frame + seam_frames)`.
  - Both output buffers (`out_u8` and optional `frames_f32`) are pre-sized before thread spawn and written at strictly disjoint frame ranges -> zero host race and **exact floating-point equivalence** to sequential decode.
- **Oneshot & Peer VRAM Safety (`pipeline.cpp`)**:
  - `decode_outputs()` snapshots `(saved_dev0, saved_dev1, saved_emulate)` **before** `--oneshot` tears down `model_.tp_rt` on tight VRAM, so `tela render` CLI still activates physical 2-GPU VAE decode with a temporary `local_peer_arena` (protected by `PeerArenaGuard` using `gpu::NothrowDeviceGuard(dev1)`).
  - Persistent `tela serve` calls `ensure_vram` on GPU 1 (`"decode_vram_peer"` / `"vae_decode_vram_peer"`) when physical 2-GPU decode runs with resident DiT, and trims/releases expanded arenas cleanly on exit (`dit_was_parked` restores ~0 MiB mapped VRAM).

### 2.2 M2.8-B: `/v1/h3/vae_decode` Endpoint & ComfyUI `TelaH3RemoteVAEProxy`
- **HTTP Route**: `POST /v1/h3/vae_decode` (`Content-Type: application/octet-stream`), advertised via `/health` `"has_vae_decode": true`.
  - Request safetensors: tensor `"latent"` (`[1, 24, T, H_lat, W_lat]` or `[24, T, H_lat, W_lat]`; `F32`, `BF16`, or `F16`) + optional `__metadata__["return_dtype"]` (`"u8"` default, ~174 MiB for 73f 672p, or `"f32"`).
  - Response safetensors: tensor `"frames"` (`[F, H, W, 3]`, `U8` or `F32` in `[0, 1]`) + `__metadata__` (`elapsed_ms`, `vae_label`, `parallel`, `frames`, `height`, `width`, `dtype`).
  - Malformed requests (truncated payload, invalid JSON, missing `"latent"`, `C != 24`, `B != 1`, unsupported `return_dtype`) return HTTP 400 (`engine::ValidationError`).
- **Lazy Text-Codec Checks & Float VAE Fallback (`codecs.cpp`, `options.cpp`)**: Moved `check_file(paths.text_encoder)` and `find_tokenizer()` out of eager `Codecs::Codecs` / `Codecs::Impl` construction into `open_text()`, guarded `host_fits_codecs` (`noexcept`), and added automatic `k_vae_fp16_file` (`minimax_h3_video_vae_fp16.safetensors` -> `DecodePrecision::fp16`) fallback when neither `--video-vae-decode` nor `--quant vae-video-dec` is explicitly specified and `minimax_h3_video_vae_int8_convrot.safetensors` is absent. `BF16`/`F16` tensor reads in `vae_decode_safetensors` use aligned 2-byte `std::memcpy` (UBSan-safe even on odd-length safetensors headers).
- **ComfyUI Node (`TelaH3RemoteVAEProxy`) & Managed Server Discovery**:
  - `_ensure_managed_tela_serve()` resolves `--video-vae-decode` via `TELA_VIDEO_VAE_DECODE` -> `folder_paths.get_full_path("vae", ...)` / nested `vae/` scan (`int8_convrot` preferred, `fp16` fallback) -> upstream `VAELoader` connected to `TelaH3RemoteVAEProxy` (wired into `_make_cfg` and `IS_CHANGED`).
  - `RETURN_TYPES = ("VAE",)`; wraps ComfyUI's native `VAE`, supports `device_plan` server inheritance, `mode == "native"` bypass, and `bypass_in_split_mode=True` (default) bypass on isolated Split Mode so Aux GPU native VAE and Main GPU hot DiT stay undisturbed.
  - Registers a dormant client (`is_resident=False, auto_free_vram=False, update_policy=False`) so executing `TelaH3RemoteVAEProxy` before `TelaH3RemoteModelLoader` never triggers premature `POST /free` or clobbers Loader policies; implements `.clone()` and `__setattr__` forwarding for seamless `TelaH3SplitDeviceBind` chaining.
  - Routes 5D 24-channel video latents (`T >= 2`, empty `vae_options`, non-nested, supporting `B >= 1`) to `POST /v1/h3/vae_decode` and returns `[B, F, H, W, 3]` `float32` on `native_vae.output_device` matching `comfy/sd.py:VAE.decode`, with automatic fallback on remote errors when `fallback_to_native=True`.

---

## 3. Local RTX 2080 Ti Verification Results

### 3.1 Suite 1: `/v1/h3/vae_decode` Bit-Exact Parity Across All Chunk Boundaries (`TELA_VAE_PARALLEL=0` vs `1` emulate2)

Persistent `tela.exe serve --tp-emulate 2 --preload-codecs off --vram-budget 19gb` (without text encoder or tokenizer), parked via `POST /free` (`vram_free = 21237 MiB`):

| Case | Latent Shape | Output Shape | Chunks (`split`) | `1gpu` U8 / F32 (ms) | `emulate2` U8 / F32 (ms) | `emulate2` `gpu0 \| gpu1 \| seam` (U8 ms) | U8 `max_abs` | F32 `max_abs` |
|---|---|---|---|---:|---:|---|---:|---:|
| `t1_still` (cold VAE load) | `[1,24,1,12,20]` | `[1,192,320,3]` | still (`1gpu`) | `3183.4 / 423.0` | `3123.0 / 421.5` | `1gpu` fallback | **`0`** | **`0.0`** |
| `t6_1chunk` | `[1,24,6,12,20]` | `[18,192,320,3]` | 1 (`1gpu`) | `472.5 / 473.9` | `472.0 / 461.2` | `1gpu` fallback | **`0`** | **`0.0`** |
| `t12_2chunks_even` | `[1,24,12,12,20]` | `[39,192,320,3]` | `0 \| 1` | `610.7 / 616.3` | `881.8 / 901.0` | `460.0 \| 414.1 \| 1.6` | **`0`** | **`0.0`** |
| `t14_3chunks_pad3` | `[1,24,14,12,20]` | `[47,192,320,3]` | `0 \| 1..2` (pad=3) | `799.0 / 798.5` | `1021.7 / 1043.6` | `458.6 \| 556.1 \| 0.9` | **`0`** | **`0.0`** |
| `t17_3chunks_odd` | `[1,24,17,12,20]` | `[56,192,320,3]` | `0 \| 1..2` | `764.6 / 779.1` | `1043.6 / 1020.7` | `466.5 \| 570.0 \| 0.8` | **`0`** | **`0.0`** |
| **`t22_4chunks_672p`** | **`[1,24,22,42,74]`** | **`[73,672,1184,3]`** | **`0..1 \| 2..3`** | **`7555.7 / 7678.2`** | **`7848.0 / 8087.4`** | **`3938.6 \| 3857.2 \| 6.2`** | **`0`** | **`0.0`** |
| `t27_5chunks_odd` | `[1,24,27,12,20]` | `[90,192,320,3]` | `0..1 \| 2..4` | `1093.1 / 1095.9` | `1340.3 / 1384.5` | `616.2 \| 714.2 \| 0.8` | **`0`** | **`0.0`** |

Additional Suite 1 checks (all **PASS**):
- **Post-VAE VRAM cleanup**: `/free` free VRAM `21237 MiB` -> after 14 decodes `21233 MiB` (0 arena leak).
- **Input format parity**: 4D `[24,12,12,20]` == 5D `[1,24,12,12,20]` (`exact`), `BF16` == `BF16->F32` (`exact`), `F16` == `F16->F32` (`exact`).
- **Validation**: All 6 malformed requests (`truncated`, `bad_json`, `missing_latent`, `bad_channels`, `bad_batch`, `bad_return_dtype`) returned **HTTP 400**.
- **672p 73-frame load balance**: GPU 0 (`3938.6 ms`) vs GPU 1 (`3857.2 ms`) = 98% symmetric split with **`6.2 ms` seam blend (`0.08%`)** -> projects ~`1.7–1.9×` speedup on 2 physical GPUs (to be verified on Kaggle 2× T4).

### 3.2 Suite 2: End-to-End `tela.exe render --tp-emulate 2` (73f `1184×672`, `audio=generate`, 2 steps)

Both warm (`prompt_cache=hit`) runs on identical checkpoint, seed `42`, `--vram-budget 19gb`:

| Mode | `TELA_VAE_PARALLEL` | `decode_ms` | `[tela:vae]` Log | MP4 SHA-256 |
|---|---:|---:|---|---|
| Sequential baseline | `0` | `9806.9 ms` | — (`1gpu`) | `567b43f1a50868a0427b7e77d6cb244aca92b52835e8c8f7dda597cd7174b8f0` |
| Parallel emulate2 | `1` | `8796.3 ms` | `parallel=emulate2 devs=0,0 chunks=0..1\|2..3 seam_frames=5 total_ms=8634.8 gpu0_ms=4801.5 gpu1_ms=3709.7 seam_ms=5.9` | **`567b43f1a50868a0427b7e77d6cb244aca92b52835e8c8f7dda597cd7174b8f0` (EXACT)** |

> Note: First cold `prompt_cache=miss` run vs subsequent `prompt_cache=hit` runs differ in upstream Tela before VAE (including audio stream SHA); matched `prompt_cache=hit` runs are 100% byte-identical across video + audio.

### 3.3 Suite 3: Live `TelaH3RemoteVAEProxy <-> tela.exe serve` + Unit Tests + CUDA Regressions

- **Live Proxy (`1×73×672×1184×3`, `BF16` input, `return_dtype="u8"`)**:
  - DiT-resident (`17.5 GiB` mapped -> auto-parked rank 1 in `526.3 ms`, `spill_added=0.0 MiB`): server `7949.4 ms` (`3965.7 | 3906.9 | 7.5 ms`), total Python wall `11.80s` (includes cold VAE load + 174 MiB HTTP + float32 conversion).
  - Post-`/free`: server `7915.6 ms` (`3985.8 | 3892.0 | 6.1 ms`), total Python wall `11.09s`.
  - **DiT-resident output == Post-`/free` output (`torch.equal == True`, bit-exact)**.
- **Bridge Unit Tests (`12/12 PASS`)**: `py_compile`, `__init__.py` export, `_resolve_managed_video_vae_decode` priority chain (`int8`/`fp16`/subfolder/graph/env), dormant client registration & Loader policy isolation, `.clone()` & `__setattr__` forwarding, Split Mode isolated bypass + override, U8 decode, F32 + batch `B=2`, non-video / `T=1` / nested / `vae_options` / `.encode()` / attribute delegation, HTTP 500 auto-fallback, `fallback_to_native=False` error propagation, and `IS_CHANGED` cache invalidation.
- **P1-2 / P2-2 GPU Checks (`PASS`)**: Verified C++ `minimax_h3_video_vae_fp16.safetensors` (`prec=fp16`) auto-fallback when `int8_convrot` is absent, plus strictly odd-length (1-byte misaligned) safetensors headers for both `BF16` and `F16` inputs matching aligned `F32` bit-for-bit under `emulate2`.
- **CUDA Regressions (`17/17 PASS`)**: `p2p-bench.exe --test-fold-fp32` (4/4), `--test-sp2-comm` (6/6), `--test-int8-swiglu-branch` (7/7).

---

## 4. v0.5.0 Out-of-the-Box Finalization (Transport Default, Bridge SP2 & Bidirectional Pure-Latent Bridge)

In addition to M2.8 dual-GPU Video VAE parallel decode and `/v1/h3/vae_decode`, three zero-regression usability & capability upgrades are bundled for the `v0.5.0` release:

1. **Non-P2P `Auto` Transport Defaults to `host_exchange`** (`native/src/kernels/common/peer_comm.cu`, `p2p_bench.cu` banner updated to `v0.5.0`):
   - When CUDA P2P is unavailable or fails roundtrip probing (typical Windows consumer dual-GPU setups), `PeerTransport::auto_` now selects `PeerMode::host_exchange` instead of `host_bounce` (`~1.44×–1.49×` faster PCIe AllReduce/SP2 out of the box with zero env vars; explicit `--tp-transport host_bounce` and `--tp-host-bounce on` remain fully preserved).
2. **ComfyUI Bridge Managed `SP2` Launch (`parallel_mode`)** (`tela_bridge.py`):
   - Added backward-compatible optional input `parallel_mode: ["auto", "tp2", "sp2"]` on `TelaH3RemoteModelLoader` (kept in `"optional"` so existing workflow JSON widget indices never shift) plus `TELA_PARALLEL_MODE` env override.
   - Under `"auto"` on homogeneous physical 2-GPU pairs: `min(vram0, vram1) >= 20 GiB` (e.g., dual 2080 Ti 22GB / 3090 / 4090 / 5090) automatically launches `--sp-devices 0,1` (**SP2**, 50/50 full residency + **-58% PCIe traffic**); `< 20 GiB` (e.g., dual T4 15GB / 4060 Ti 16GB) launches `--tp-devices 0,1` (**TP2**). Also fixed stereo `audio_denoise_mask` broadcast expansion (`[1, 1, 1, Ta]` -> `[2, Ta]`) inside `TelaRemoteMiniMaxH3Model._forward`.
3. **Bidirectional Pure-Latent Shot Bridging (`bidirectional_bridge.py`, registered in `__init__.py`)**:
   - **`MiniMaxH3BidirectionalBridgePrepare`** & **`MiniMaxH3BidirectionalBridgeSplice`**:
     - Zero VAE decode/re-encode round trips: locks Shot A's tail and Shot B's head directly in raw H3 AV latent space via dual-end `noise_mask` (`VISUAL_COND_TIMESTEP=0.999` / `AUDIO_COND_TIMESTEP=1.0`), supporting live `LATENT` inputs or `.pt` / archived MP4 paths (`MiniMaxH3Archive17F` / `h3_multi_seg_v1`).
     - Supports `22f (7 tok, recommended default)`, `5f (2 tok, compact)`, and `39f (12 tok, long-context)` anchors across `39f/56f/73f/90f/107f/124f` phase-aligned bridge durations, preserving H3's exact `mod 5` (`1, 4, 4, 4, 4`) temporal phase invariant so `A_prefix + bridge + B_suffix` splices directly in pure latent space for single-pass decode.
   - **Real RTX 2080 Ti E2E GPU Verification (`--sp-emulate 2`, 4-step Euler, 320×192, 22f dual anchors, 73f bridge -> 175f pure-latent splice)**:
     - Shot A (`73f`, `7.52s`) & Shot B (`73f`, `6.28s`) -> Dual-end locked 4-step SP2 bridge (`6.19s`, head/tail 7-tok anchors 100% preserved, free middle std `0.9296`) -> Pure-latent splice (`51f + 73f + 51f = 175f`, `52` video tok, `292` audio tok) -> One-shot 175f `/v1/h3/vae_decode` (`chunks=0..4|5..9`, `2267.1 ms` decode, `seam_ms = 0.7 ms`).
     - Pixel fidelity vs independently decoded Shot A & Shot B (inspected preserved intervals; immediate transition seam frames `68..72` and `102..106` are outside these intervals and require visual review): **`A_prefix (0..50) PSNR = ∞ dB`**, **`A_anchor (51..67) PSNR = ∞ dB`**, **`B_anchor (107..123) PSNR = ∞ dB`**, **`B_suffix (124..174) PSNR = ∞ dB`**.
   - **Additional Unit & CUDA Checks**: SP2 Bridge + Bidirectional Bridge unit tests (**ALL PASS**), VAE Proxy unit tests (**12/12 PASS**), `p2p-bench.exe --test-sp2-comm` (**6/6 PASS**, `-58.3%` SP2 vs TP2 comm) + `--diag` (`host_exchange = 40.99 ms` vs `host_bounce = 59.79 ms`, `PASS`).
4. **Unified All-in-One Director Node (`MiniMaxH3LatentContinueBridge`) & Tiered 64 GiB Host RAM Tuning (`bidirectional_bridge.py`, `rollback_17f.py`, `js/h3_rollback_picker.js`, `tela_bridge.py`)**:
   - Unified fresh shot (`off`), direct continuation / `N × 17f` lossless rollback (`continue_17f`, supporting `5f / 22f / 39f` anchors + SelfLift carry), and A→B bidirectional pure-latent bridging (`bidirectional_bridge`, supporting `full_spliced` / `bridge_only` / `bridge_trimmed` via non-invasive TimelineDirector hooks) into one drop-in node with 3-tab UI, side-by-side A/B preview, visual gallery modal, and live spliced frame formula bar. Bundled in [`examples/director_2pass_tela_continue_bridge_workflow.json`](../examples/director_2pass_tela_continue_bridge_workflow.json) (all legacy nodes remain registered).
   - Verified with unified unit test suite (**7/7 PASS**, including 175f bit-exact full-spliced hook chain & JSON link validation) and interactive ComfyUI UI inspection (**0 missing nodes / 0 UI errors**).
   - Raised managed `--ram-budget` auto default on `48–72 GiB` hosts from `4gb` to **`12gb`** (keeping `4gb` on `<48 GiB`, unlimited on `>72 GiB`) and added optional `TELA_VRAM_BUDGET` passthrough. Real RTX 2080 Ti 10 s `1184×672` 2-pass SelfLift continuation (`243f`, 1 ref image + audio, Turbo LoRA `0.75`, `TelaH3RemoteVAEProxy` `32.1 s`): `.telafold` cache-hit startup `24.8 s` (vs `120.0 s` initial fold), Shot 2 E2E dropped from `507.01 s` (`4gb` budget) to **`406.05 s` (`6m 46s`)**.

---

## 5. Patch & Integrity Summary

- **Unified Patch**: [`tela-patch/tela_2gpu_tp_eval.patch`](../tela-patch/tela_2gpu_tp_eval.patch)
  - **Upstream Base**: `sfumato-ai/tela @ 3fe81c8` (`git apply --check` & `git apply`: **68 files changed, +12426 / -471 lines**, 8 new files verified)
  - **SHA-256**: `2964a25f6e7cfedf18c967c9f528f9964e52a7a96c23096df1acf621abd9731d`
  - **Privacy Audit**: 0 leaks across `tela.exe`, `p2p-bench.exe`, `tela.dll`, patch, Bridge (including `bidirectional_bridge.py`), scripts, and docs.
- **Physical `2× Tesla T4` Verification**: **COMPLETE & PASSED** on `feat/v0.5.0-vae-parallel @ 6b90d8c` (total Kaggle run `4005.784 s`, `ALL M2.8 PHYSICAL 2x T4 BENCHMARKS PASSED!`). Full breakdown in Section 6 below.

---

## 6. Physical `2× Tesla T4` Verification Results (`6b90d8c`)

Executed via [`scripts/kaggle_vae_parallel_bench.py`](../scripts/kaggle_vae_parallel_bench.py) on Kaggle physical `2× Tesla T4` (15 GiB × 2, PCIe PHB, SM75, Ubuntu Linux, `g++-13`, patch SHA-256 `2964a25f6e7cfedf18c967c9f528f9964e52a7a96c23096df1acf621abd9731d`). All hardened physical topology checks (`devs=0,1`, `host_exchange`), per-request `[tela:vae] parallel=2gpu` log assertions, `.telafold` disk purge between TP2 and SP2, and bit-exact SHA-256 checks passed.

### 6.1 Stage 0: Physical SM75 T4 CUDA Self-Tests (`17/17 PASS`)

| Suite | Cases Passed | Notes |
|---|---:|---|
| `p2p-bench --test-fold-fp32` | **4 / 4 PASS** | `low_alpha_int8` (`pre_gain=1.0000`, `post_gain=1.0129`, `max_abs=2.24e-08`), `row_offset_odd`, `dora_fallback`, `mixed_loha_fallback` |
| `p2p-bench --test-sp2-comm` | **6 / 6 PASS** | `host_exchange_odd_400`, `host_exchange_checked_400`, `host_pipeline_odd`, `host_exchange_scalar_odd_cols`, `host_bounce_odd`, physical **`p2p_odd`** (`ag_err=0 a2a_err=0 g10_err=0`) |
| `p2p-bench --test-int8-swiglu-branch` | **7 / 7 PASS** | All 7 shape/rank/bias checks passed; `4096×28672×5376 R=64` bench: `plain=24.426 ms`, `dual_swiglu(1br)=27.496 ms` |

### 6.2 Stage 1: Standalone `POST /v1/h3/vae_decode` (`1-GPU` vs Physical `2-GPU`)

All 5 parked-DiT shapes (`1184×672`, U8 & F32) plus DiT-resident 73f U8 achieved **100% identical U8 & F32 SHA-256** between 1-GPU and physical 2-GPU:

| Case | Frames | Chunks (`split`) | `1-GPU` U8 (ms) | `2-GPU` U8 (ms) | U8 Speedup | `1-GPU` F32 (ms) | `2-GPU` F32 (ms) | F32 Speedup | `[tela:vae]` U8 Kernel (`gpu0 \| gpu1 \| seam` ms) | Parity |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| `t12_39f_672p` * | 39 | `0 \| 1` | `17,462.9` | `21,801.3` | `0.80×` (`+24.8%`) | `17,056.9` | `21,379.8` | `0.80×` (`+25.3%`) | `10,633.0` (`10,492.4 \| 9,172.6 \| 9.3`) | **bit-exact** |
| `t14_47f_672p_pad3` | 47 | `0 \| 1..2` | `23,197.1` | `14,704.1` | **`1.58×`** (`-36.6%`) | `24,047.1` | `15,202.5` | **`1.58×`** (`-36.8%`) | `13,346.3` (`8,428.1 \| 13,196.7 \| 9.1`) | **bit-exact** |
| `t17_56f_672p_odd` | 56 | `0 \| 1..2` | `23,939.3` | `15,052.8` | **`1.59×`** (`-37.1%`) | `23,864.0` | `15,925.7` | **`1.50×`** (`-33.3%`) | `13,665.7` (`7,800.5 \| 13,517.2 \| 9.1`) | **bit-exact** |
| **`t22_73f_672p_x3`** (×3 med) | **73** | **`0..1 \| 2..3`** | **`31,110.0`** | **`17,435.2`** | **`1.78×`** (`-44.0%`, `-13.67 s`) | **`31,136.6`** | **`16,964.6`** | **`1.84×`** (`-45.5%`, `-14.17 s`) | **`15,049.1–16,480.8`** (`14,863.6 \| 13,872.5 \| 9.3`) | **bit-exact** |
| `t27_90f_672p_odd` | 90 | `0..1 \| 2..4` | `38,959.1` | `23,398.0` | **`1.67×`** (`-39.9%`, `-15.56 s`) | `38,126.1` | `23,919.6` | **`1.59×`** (`-37.3%`, `-14.21 s`) | `22,009.0` (`15,667.5 \| 21,780.2 \| 9.8`) | **bit-exact** |
| `resident_73f` (cold VAE + DiT) | 73 | `0..1 \| 2..3` | `38,461.3` | `28,867.0` | **`1.33×`** (`-24.9%`, `-9.59 s`) | — | — | — | `17,592.5` (`17,406.5 \| 14,994.4 \| 9.3`) | **bit-exact** |

> \* **Transparency note on `t12_39f_672p`**: `t12` was the very first pair of calls immediately after `POST /free` parked the DiT, so `server_ms` (`21,801.3 ms` U8 / `21,379.8 ms` F32) included ~`9.3–11.2 s` of one-time post-`/free` peer staging/restaging overhead outside the decoder kernel. Inside `ViT3DDecoder`, the actual `[tela:vae]` kernel time on `t12` was **`10,633.0 ms`** (`1.64×` faster than `1-GPU`'s `17,462.9 ms`), and every subsequent shape (`t14`, `t17`, `t22`, `t27`) immediately realized **`1.50×–1.84×`** end-to-end HTTP speedup with only `~1.3–1.4 s` framing/copy overhead.

### 6.3 Stage 2: End-to-End 8-Step 73f `1184×672` `audio=generate` (`:fold`, `host_exchange 16 MiB`)

Every group ran `r0` (fresh server, `prompt_cache_hit=false`) followed by `r1` (steady-state warm, `prompt_cache_hit=true`). All 4 TP2 renders (`1gpu r0/r1`, `2gpu r0/r1`) produced **100% byte-identical MP4 SHA-256** (`57e89e676dd615bab4c4b3c697f67c1de32cf492d7b6105812e07d76e531b926`), and all 4 SP2 renders produced **100% byte-identical MP4 SHA-256** (`a65738e8a2d840bc441df00db66db4776c81cea2649f2b1aa57e01d271c8e50a`):

| Mode | VAE | Run | Ready (s) | DiT (s) | Decode (s) | Wall (s) | `[tela:vae]` Kernel (`gpu0 \| gpu1 \| seam` ms) | MP4 SHA-256 (12 hex) |
|---|---|---:|---:|---:|---:|---:|---|---|
| TP2 `:fold` | `vae_1gpu` | `r0` | `31.59` | `144.64` | `29.30` | `229.87` | — (`1gpu`, `encode=51.04 s`) | `57e89e676dd6` |
| TP2 `:fold` | `vae_1gpu` | **`r1` (warm)** | `31.59` | `147.18` | `29.07` | `180.69` | — (`1gpu`) | `57e89e676dd6` |
| TP2 `:fold` | `vae_2gpu` | `r0` | `37.59` | `147.40` | `22.82` | `174.60` | `22,520.9` (`22,332.2 \| 21,887.3 \| 9.4`) | **`57e89e676dd6`** |
| **TP2 `:fold`** | **`vae_2gpu`** | **`r1` (warm)** | `37.59` | **`144.49`** | **`15.11`** (**`1.92×`**, `-48.0%`, `-13.97 s`) | **`164.06`** (**`-9.2%`**, `-16.63 s`) | **`14,840.0`** (`14,653.3 \| 14,364.5 \| 9.4`) | **`57e89e676dd6`** |
| SP2 `:fold` | `vae_1gpu` | `r0` | `280.11` | `145.13` | `30.04` | `180.27` | — (`1gpu`, cold SP2 fold) | `a65738e8a2d8` |
| SP2 `:fold` | `vae_1gpu` | **`r1` (warm)** | `280.11` | `143.42` | `30.28` | `178.63` | — (`1gpu`) | `a65738e8a2d8` |
| SP2 `:fold` | `vae_2gpu` | `r0` | `32.10` | `145.05` | `24.07` | `173.96` | `23,818.5` (`23,627.8 \| 23,054.3 \| 9.2`) | **`a65738e8a2d8`** |
| **SP2 `:fold`** | **`vae_2gpu`** | **`r1` (warm)** | **`32.10`** | **`141.87`** | **`15.01`** (**`2.02×`**, `-50.4%`, `-15.27 s`) | **`162.57`** (**`-9.0%`**, `-16.06 s`) | **`14,753.5`** (`14,588.3 \| 14,251.0 \| 9.4`) | **`a65738e8a2d8`** |

- **Key Takeaways**:
  1. **Steady-state decode speedup**: **`1.92×` on TP2** (`29.07 s -> 15.11 s`, `-13.97 s`) and **`2.02×` on SP2** (`30.28 s -> 15.01 s`, `-15.27 s`), with only **`9.4 ms` seam blend (`0.06%`)** and **100% byte-identical MP4 output**.
  2. **First-call (`r0`) warmup**: On a newly started server, `r0` decode took `22.82 s` (TP2, `1.28×`) / `24.07 s` (SP2, `1.25×`) due to one-time CUDA/cuBLASLt/peer initialization on GPU 1, before settling to `~15.0–15.1 s` (`~1.92×–2.02×`) from `r1` onward.
  3. **End-to-end milestone result**: Physical `2× Tesla T4` 8-step 73f `1184×672` warm generation dropped to **`164.06 s` (TP2)** / **`162.57 s` (SP2)** — **`-47.73 s` (`-22.5%`) / `-48.43 s` (`-23.0%`)** faster than `v0.5.0` `:branch`, and **`1.85×–1.87×` faster (`-46.0%` to `-46.5%`)** than the `v0.3.0-beta.1` `host_bounce` baseline (`303.89 s`).
