# Milestone M2.7: Fold Lifecycle, Zero-Spill `/free`, Persistent `.telafold` Cache & ComfyUI Bridge Integration (`feat/v0.5.0-fold-lifecycle`)

> **Scope & Verification Boundary**
> - Sections 3.1–3.6 report local **Windows 11 + single NVIDIA GeForce RTX 2080 Ti (22.5 GiB WDDM, SM75)** single-GPU & 2-rank emulation tests (`--tp-emulate 2` / `--sp-emulate 2`) plus standalone CUDA tests (`p2p-bench.exe`).
> - Section 5 reports **physical dual-GPU (`2× Tesla T4`, 15 GiB each, PCIe PHB, Linux `g++-13`, 8 steps, 1184×672, 73f, audio=generate)** end-to-end 6-group lifecycle benchmarks (`A / B / B_hit / C / D / D_hit` + Profiler-ON + 3-seed parity) run on `feat/v0.5.0-fold-lifecycle @ c2a4d92` (patch SHA-256 `05d356901af6`).
> - Engine default `TELA_H3_INT8_FOLD_FP32` remains **OFF** (explicit opt-in `=1`), and ComfyUI Bridge dual-GPU `lora_mode="auto"` default remains **`:branch`**.

---

## 1. Problems Solved in M2.7

Prior physical 2× T4 validation of `TELA_H3_INT8_FOLD_FP32=1` (`feat/v0.5.0-fold-fp32 @ 00c09b0`) demonstrated a **13.13%** warm end-to-end speedup for TP2 Fold (`-27.90s`/clip) and **11.91%** for SP2 Fold (`-25.12s`/clip), but exposed four lifecycle bottlenecks blocking seamless ComfyUI and persistent-server adoption:

| Priority | Bottleneck | M2.7 Fix |
|---|---|---|
| **P0-1** | `POST /free` spilled ~19–25 GiB to NVMe (`87–100s` park + `83–100s` restore on Kaggle 2× T4); ComfyUI Bridge hardcoded `240s` startup timeout and `30s` initial `/free` timeout. | `Heap::spill_device_range` & `Heap::set_resident` now count `unborrowed_bytes` only; resident weights register immutable file-backed spans via `Heap::borrow_range` (from `.telafold` for `:fold` and original checkpoint for `:branch`). Bridge startup timeout upgraded to `max(timeout_s, 600s)` (overrideable via `TELA_STARTUP_TIMEOUT_S`), initial `/free` timeout to `max(min(timeout_s, 600s), 300s)`. |
| **P0-2** | `plan_dit_residency()` overestimated dual-GPU `:branch` VRAM using full unsharded LoRA factor sizes (`+700 MiB` on TP2, `+393.8 MiB` on SP2) and counted Refiner/Condition/Head IO branch bytes on `tp_rank > 0`. | Added metadata-only `lora::factor_bytes_sharded(...)` matching `build_tp_sliced_branch` alignment; skipped Refiner/Condition/Head IO scan on `tp_rank > 0`; logged exact `dit_residency` telemetry. |
| **P1-1 + P1-2** | Dual-GPU `:fold` redundantly dequantized, folded, and requantized all 200 INT8 matrices **twice** (once per rank) and allocated temporary `Arena` buffers 400× per startup (`~196–208s` cold start on 2× T4). `lora_fold` log reported eligible candidates rather than true executed FP32 vs BF16 fallback counts. | Single-pass GPU 0 folding with **deduplicated `.telafold` persistent cache** (`single` / `tp2` / `sp2` all `~17.96 GiB` on disk, sharing `OutProj/FC1/FC2` across ranks in SP2 via `rank_mask = 0b11`) + RAM peer-shard sharing fallback when `TELA_FOLD_CACHE=0` + reusable `fold_out_stage`. Header+Table SHA-256 + per-entry 64-bit `fold_hash64` integrity checks with Windows-safe auto-unlink & rebuild on corruption. True executed `executed_fp32` / `bf16_fallback` counts logged. |
| **P1-3** | ComfyUI Bridge lacked formal FP32 Fold wiring (`TELA_H3_INT8_FOLD_FP32=1` had to be passed manually via external environment). | Extended `TelaH3RemoteModelLoader.INPUT_TYPES()` `lora_mode` choices to `["auto", "branch", "fold", "fold_legacy"]` (default `"auto"` unchanged; dual-GPU default remains `:branch`, single-GPU `"auto"` and explicit `"fold"` set `TELA_H3_INT8_FOLD_FP32=1` unless overridden by `TELA_H3_INT8_FOLD_FP32=0`; `"fold_legacy"` forces `0`). Wired into `_make_cfg` and `IS_CHANGED`. |

---

## 2. Architecture & Integrity Details

### 2.1 Deduplicated `.telafold` Cache (`native/src/models/h3/fold_cache.{h,cpp}`)
- **Content-Addressed Key (`v2`, SHA-256)**: Hashes format/algorithm version (`tela_h3_int8_fold_cache_v2`), layout (`single` / `tp2` / `sp2`), `fp32_enabled`, H3 dimensions, **100% full-byte checkpoint content digest** (never partial sampling), full optional overlay digest, exact `:fold` LoRA order + float32 strength bits + 100% full-file LoRA digests, and all 200 linear keys/shapes/seeds/factor byte sizes.
  - **Stat-Indexed Checkpoint Digest Cache (`.ckpt_digests/*.ckptdigest`)**: First run streams 100% of checkpoint bytes (`full_content_hash256`) and atomically persists OS file identity (`vol/dev`, `FileIndex/inode`, `size`, `mtime`, `ctime`) + digest + SHA-256 integrity footer; subsequent unchanged restarts look up the digest in `< 1 ms`, while any in-place edit or same-size swap invalidates the index and triggers full re-hashing. Set `TELA_FOLD_CACHE_STRICT_HASH=1` to force full 100%-byte re-hashing on every startup.
- **SP2 Deduplication**: For `sp2`, `QKV` (`j=0`) stores separate rank-0 (`rank_mask=1`) and rank-1 (`rank_mask=2`) entries, while `OutProj / FC1 / FC2` (`j=1,2,3`) are stored **once** with `rank_mask=3` (`0b11`), keeping SP2 cache size at **`17.956 GiB`** instead of ~30.5 GiB.
- **Cross-Process Serialization & Safe Temp Cleanup**: Per-key OS-kernel exclusive lock (`<key>.telafold.lock` via `LockFileEx` on Windows / `flock` on POSIX) serializes concurrent builders and re-checks `try_open_h3_fold_cache()` upon lock acquisition so peer processes immediately hit the newly built cache without duplicate folding. Stale temp sweeping (`sweep_stale_fold_temps`) parses owner PIDs and preserves `.telafold.tmp.<pid>.*` files belonging to any live process (`os::is_process_alive`).
- **Atomic Persistence & Cap**: Written to a `.tmp` file, flushed with `os::sync_file`, and swapped via `os::atomic_replace`. Controlled via:
  - `TELA_FOLD_CACHE=1|0` (default `1`)
  - `TELA_FOLD_CACHE_DIR=<path>` (default `<tela_cache>/h3_fold_cache`)
  - `TELA_FOLD_CACHE_MAX_GB=<float>` (default `48` GiB LRU eviction + `2 GiB` free-space guard)
  - `TELA_FOLD_CACHE_STRICT_HASH=1|0` (default `0`)
- **Clear Hit vs Execution Logs**: `lora_fold` distinguishes fresh execution (`executed_fp32=200 bf16_fallback=0 cache=miss|off`) from cache hit (`cached_fp32=200 cached_bf16_fallback=0 executed_fp32=0 bf16_fallback=0 cache=hit`).
- **Windows-Safe Corruption Recovery**:
  - Header/key/size/table SHA-256 mismatch is discarded in `try_open_h3_fold_cache` (`discarding invalid cache ...`) and transparently rebuilt.
  - Mid-payload bit flips throw `CorruptFoldCacheError` during `load_linear_from_fold_cache` (`fold_hash64` mismatch). Top-level `model::load()` drains the stream, resets BOTH ranks' `Heap`s (releasing every `borrowed_` `std::shared_ptr<const os::MappedFile>` so Windows `MapViewOfFile` releases the handle with zero `ERROR_SHARING_VIOLATION`), unlinks the corrupt `.telafold`, and rebuilds cleanly once.

### 2.2 Zero-Spill `POST /free` (`native/src/core/heap.cpp`, `dit_weights.cpp`, `pipeline.cpp`)
- `Heap::set_resident(0, ...)` and `Heap::spill_device_range(...)` compute `unborrowed_bytes` from `sources()`, skipping immutable file-backed spans (`copy.file != nullptr`).
- Resident INT8 weights loaded from `.telafold` (for `:fold`) or contiguous checkpoint slices (for `:branch` — full blocks on single/SP2 `j=1..3` and row-sliced `QKV`/`FC1` on TP2/SP2 `j=0,2`) register `Heap::borrow_range(...)`.
- On `POST /free`, only small unborrowed headers/AdaLN tensors are snapshotted into RAM, eliminating multi-gigabyte NVMe spill writes. `park_heaps()` now logs per-rank `dit_park` (`park_ms`, `used_mib`, `borrowed_mib`, `shadow_mib`, `spill_added_mib`).

---

## 3. Local RTX 2080 Ti Verification Results

**Test Configuration**: Windows 11, RTX 2080 Ti (21.78 GiB usable WDDM), `1184×672`, `73 frames`, `2 steps`, `euler`, `cfg=1.0`, `--audio generate`, `Spark ON`, `--spark-reblock-reuse off`, `--qkv-chunk 4096`, Turbo 8-step LoRA `0.75`, `--vram-budget 9gb` per emulated rank (`17gb` single), `host_exchange` 16 MiB.

### 3.1 Startup, Cache Size, `/free` Lifecycle & Bit-Exact Video Parity (`--ram-budget 24gb`)

| Case | `.telafold` Size | Ready | Rank 0 `total / fold` | Rank 1 `total / fold` | `POST /free` | `dit_park` (`borrowed / spill_added`) | `after_free` Load | MP4 SHA-256 (16-hex) |
|---|---:|---:|---|---|---:|---|---:|---|
| `tp2_fold_off` (`CACHE=0`, RAM peer-share) | — | `29.66s` | `25.40s / 18.28s` (`38/50`) | **`1.51s / 0.00s`** (`42/50`) | `0.719s` | `0.0 / 0.0 MiB` | `2.68s` | `dc7965a9c00db32d` |
| `tp2_fold_miss` (`CACHE=1`, build) | **`17.958 GiB`** | `48.60s` | `39.16s / 18.29s` (`42/50`) | `6.19s / 0.00s` (`42/50`) | **`0.112s`** | `7723.2 / 0.0 MiB` | `4.61s` | **`dc7965a9c00db32d`** (EXACT) |
| `tp2_fold_hit` (`CACHE=1`, reuse) | `17.958 GiB` | **`16.30s`** | **`7.18s / 0.00s`** (`42/50`) | **`6.01s / 0.00s`** (`42/50`) | **`0.100s`** | `7723.2 / 0.0 MiB` | `4.30s` | **`dc7965a9c00db32d`** (EXACT) |
| `sp2_fold_off` (`CACHE=0`, RAM peer-share) | — | `29.62s` | `21.99s / 17.88s` (`22/50`) | **`3.19s / 0.00s`** (`24/50`) | `1.869s` | `1580.0 / 5060.0 MiB` | `4.09s` | `e46e2335b2416a8c` |
| `sp2_fold_miss` (`CACHE=1`, build) | **`17.956 GiB`** | `66.68s` | `50.52s / 17.78s` (`24/50`) | `13.28s / 0.00s` (`24/50`) | **`0.094s`** | `7501.6 / 0.0 MiB` | `3.92s` | **`e46e2335b2416a8c`** (EXACT) |
| `sp2_fold_hit` (`CACHE=1`, reuse) | `17.956 GiB` | `54.89s`* | `38.03s / 0.00s` (`24/50`) | `13.91s / 0.00s` (`24/50`) | **`0.090s`** | `7501.6 / 0.0 MiB` | `4.81s` | **`e46e2335b2416a8c`** (EXACT) |
| `single_fold_miss` (`CACHE=1`, cold SSD) | **`17.956 GiB`** | `132.99s` | `129.87s / 102.65s` (`42/50`) | — | **`0.127s`** | `15444.8 / 0.0 MiB` | `4.0s` | **`e46e2335b2416a8c`** (EXACT = SP2) |
| `single_fold_hit` (`CACHE=1`, reuse) | `17.956 GiB` | **`16.60s`** | **`13.39s / 0.00s`** (`42/50`) | — | **`0.131s`** | `15444.8 / 0.0 MiB` | `4.00s` | **`e46e2335b2416a8c`** (EXACT = SP2) |

> *Honest note on `sp2_fold_hit` (`54.89s`) and `sp2_branch` (`110.68s`) under `--ram-budget 24gb` with 2-rank emulation*: Under `--vram-budget 9gb` per emulated rank, SP2 keeps `24/50` resident and streams `26/50` blocks per rank (`52` blocks = `~16.2 GiB` across both ranks). When `--ram-budget 24gb` is set on a 64 GiB Windows host, upstream `os::MappedFile::prefers_file_backed_tail()` selects private RAM copies rather than file-backed tail borrowing, causing heavy Windows host-memory commit/page-fault latency during load. Under `--ram-budget 6gb` (see §3.2 & §3.4), `prefers_file_backed_tail()` activates and SP2 `:branch` ready time drops from `110.68s` to **`15.14s`**.

### 3.2 Low-RAM Spill Pressure A/B (`--ram-budget 6gb` + `/v1/h3/eval` Lifecycle)

Forces `os::prefers_nvme_spill()` to trigger whenever unborrowed VRAM exceeds tight RAM headroom (reproducing Kaggle / low-RAM spill conditions on local Windows):

| Case (`--ram-budget 6gb`, TP2 FP32 Fold) | Ready | `eval1` | `POST /free` | `eval2` (restore+step) | **Combined `free + restore + eval2`** | Rank 0 / Rank 1 `spill_added` | Output Tensor SHA-256 |
|---|---:|---:|---:|---:|---:|---|---|
| **`cache=off`** (`TELA_FOLD_CACHE=0`) | `48.33s` | `1.794s` | `4.393s` | `5.020s` | **`9.413s`** | `7444.0 + 7814.0 = 15,258 MiB` (`14.9 GiB`) | `3a12ea1615fe9092` |
| **`cache=hit`** (`.telafold` borrow) | **`16.93s` (`-65.0%`)** | `1.827s` | **`0.190s` (`-95.7%`, `23.1×`)** | `5.598s` (`+11.5%`) | **`5.788s` (`-38.5%`)** | **`0.0 + 0.0 = 0.0 MiB` (`-100%`)** | **`3a12ea1615fe9092` (EXACT)** |

### 3.3 Corrupt `.telafold` Cache Auto-Recovery (Windows)
- **Payload 1-byte flip at 50% file offset (`tp2_corrupt_payload`)**: Passed Header+Table SHA-256, then caught deterministically on **Rank 1** (`fold_cache checksum mismatch at block=24 j=3 rank_mask=2`). Both ranks' heaps were reset to release all `MapViewOfFile` handles, corrupt `.telafold` was deleted cleanly on Windows, cache rebuilt in single pass (`ready=60.95s`), and output MP4 matched reference bit-for-bit (`dc7965a9c00db32d`).
- **Header 1-byte flip at byte offset 12 (`tp2_corrupt_header`)**: Immediately rejected by `try_open_h3_fold_cache` (`discarding invalid cache ... (header/key/size mismatch)`), unlinked, and rebuilt cleanly (`ready=48.90s`).

### 3.4 Sharded `:branch` VRAM Budget Fix (P0-2) & Checkpoint Borrowing
- **TP2 `:branch`**:
  - `rank=0`: `expected_branch_mib=1165.5` (`1093.75` block + `71.75` refiner, vs old `1865.5 MiB`, **`-700.0 MiB` overcount fixed**)
  - `rank=1`: `expected_branch_mib=1093.8`, `non_block_branch_mib=0.0` (vs old `1865.5 MiB`, **`-771.7 MiB` overcount fixed**)
  - `POST /free` (`24gb`): `0.354s`, `borrowed_mib=5277.5 MiB`, `spill_added_mib=0.0 MiB`, MP4 before/after `/free` bit-exact (`fb451d28c71c35f5`).
- **SP2 `:branch`**:
  - `rank=0`: `expected_branch_mib=1471.8` (`1400.0` block + `71.75` refiner, **`-393.8 MiB` overcount fixed**)
  - `rank=1`: `expected_branch_mib=1400.0`, `non_block_branch_mib=0.0` (**`-465.5 MiB` overcount fixed**)
  - Under `--ram-budget 6gb` (`/v1/h3/eval` cycle): Ready **`15.14s`**, `borrowed_mib=14194.0 / 15804.0 MiB` (89.8% checkpoint-borrowed), **`POST /free = 0.547s`** (`rank0=281.1ms`, `rank1=265.0ms`, **`spill_added_mib=0.0`**), output tensor bit-exact (`6f8c1289aec25709`).

### 3.5 CUDA & Bridge Regression Suite
- `p2p-bench.exe --test-fold-fp32`: **4/4 PASS**
- `p2p-bench.exe --test-int8-swiglu-branch`: **7/7 PASS**
- `p2p-bench.exe --test-sp2-comm --emulate`: **6/6 PASS** (`SP2 vs TP2 comm -58.1%`)
- `p2p-bench.exe --test-gate-fuse --emulate`: **2/2 PASS**
- `p2p-bench.exe --test-fc2-overlap --emulate`: **4/4 PASS** (`stress_fail=(0,0)/30 abort_recover=PASS`)
- `tela_bridge.py`: `py_compile` + 6 managed launch cases (`auto`/`branch`/`fold`/`fold_legacy`/env override/timeout clamping) + `IS_CHANGED` invalidation + `INPUT_TYPES` backward compatibility + initial `/free` double-failure retry/warning/shared `is_resident=True` recovery **ALL PASS**.

### 3.6 Post-Review Hardening Verification (3 P1 + 3 P2 End-to-End on RTX 2080 Ti)
- **P1-1 (`scripts/kaggle_fold_vs_branch_serve.py`)**: Verified `cleanup_stale_spills()` sweeps only `CACHE_DIR/spill/shard_*.spill` while preserving `.telafold` caches; `validate_start()` rejects `executed_fp32=0 bf16_fallback=200` and `cached_bf16_fallback=1`, while validating both `miss` (`executed_fp32=200 bf16_fallback=0`) and `hit` (`cached_fp32=200 cached_bf16_fallback=0 executed_fp32=0 bf16_fallback=0`); added `run_checked_group()` for separate-process restart cache-hit verification.
- **P1-2 (Full 100%-Byte Checkpoint Digest + Strict Hash)**: Copied the full `19.53 GiB` INT8 checkpoint and flipped **1 single byte at 17% offset (`3,564,964,941`, outside the former 4×256 KiB windows)** — `tela.exe` computed a brand-new key (`40e8596eea74` vs `92594aac63af`, `cache=miss`, **0 false cache hit**). Verified `.ckpt_digests/*.ckptdigest` stat-indexed reuse on unchanged restarts and `TELA_FOLD_CACHE_STRICT_HASH=1` full re-hash producing the exact same key (`cache=hit`, `strict_rehit=37.02s`).
- **P1-3 (Cross-Process Build Lock + Safe Temp Sweeping)**: Launched two simultaneous `tela.exe serve` processes (`race_A` + `race_B`) on an empty cache dir with planted live-PID and dead-PID `.telafold.tmp.*` files. One process acquired `FoldKeyLock` and built (`cache=miss`, `ready=64.22s`), while the peer waited (`waiting for another process building cache ...`) and immediately hit (`cache=hit`, `ready=70.37s`); live-PID temp file survived untouched and dead-PID temp file was swept.
- **P2-1 (Bridge Initial `/free` Failure Handling)**: `_ensure_managed_tela_serve()` checks `free_vram()`, retries once on failure, logs an explicit warning, and keeps shared `is_resident=True` so ComfyUI's VRAM hook retries automatically on demand (unit-tested with simulated `free_vram() -> False`).
- **P2-2 & P2-3 (Hit Log Semantics & Header Corrupt Re-Hit)**: Confirmed `cache=hit` logs `cached_fp32=200 cached_bf16_fallback=0 executed_fp32=0 bf16_fallback=0 cache=hit`; verified header 1-byte flip triggers `discarding invalid cache` -> `cache=miss` rebuild (`53.42s`) -> subsequent fresh process restart `cache=hit`.

---

## 4. Patch & Privacy Audit
- **Base upstream commit**: `3fe81c8`
- **Unified patch**: `tela-patch/tela_2gpu_tp_eval.patch`
  - **64 files changed** (`11,661` insertions, `436` deletions), including **8 new files** (`p2p_bench.cu`, `h3_profiler.{h,cpp}`, `peer_comm.{h,cu}`, `dit_tp.h`, `fold_cache.{h,cpp}`).
  - **SHA-256**: `05d356901af69151607293384944a0d3d2bb5d995dbd2ba8a268458b57c97b64`
  - Verified clean `git apply --check` and `git apply` onto a fresh `git archive` of `3fe81c8`.
- **Privacy audit**: `0` personal paths/usernames/identifiers across `tela.exe`, `p2p-bench.exe`, `tela.dll`, `tela_2gpu_tp_eval.patch`, `tela_bridge.py`, `kaggle_fold_vs_branch_serve.py`, and this document.

---

## 5. Physical 2× Tesla T4 6-Group Lifecycle Benchmark (`c2a4d92`)

**Environment & Fixed Controls**:
- **Hardware**: Physical 2× NVIDIA Tesla T4 (SM75, 14.56 GiB usable each, PCIe PHB, 4 vCPU, 30 GiB RAM, 57.6 GiB disk), Ubuntu Linux `g++-13` SM75 build (`734.2s`, 0 errors), `p2p-bench --test-fold-fp32` **4/4 PASS**.
- **Models & Params**: `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (`19.53 GiB`) + `qwen3vl_32b_minimax_h3_int4.safetensors` + `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` (`0.75`), `1184×672`, `73 frames`, `8 steps`, `euler`, `cfg=1.0`, `--audio generate`, `Spark ON`, `--spark-reblock-reuse off`, `--qkv-chunk 4096`, `host_exchange` 16 MiB, `--ram-budget 24gb`, `--preload-codecs off`.
- **Total run duration**: `150.8 min`, exit code `0`, all `13/13` artifacts archived locally.

### 5.1 Pre-M2.7 (`00c09b0`) vs M2.7 (`c2a4d92`) Lifecycle Comparison

| Group | Parallel / LoRA / Cache | Pre-M2.7 Ready | **M2.7 Ready** | Pre-M2.7 `/free` | **M2.7 `/free` (`spill`)** | Pre-M2.7 `after_free` (`load`) | **M2.7 `after_free` (`load`)** | **Combined `free + after_free`** |
|---|---|---:|---:|---:|---:|---|---|---|
| **A** | `tp2` `:branch` | `72.64s` | `122.62s` | `91.38s` | **`3.77s` (`0.0 MiB`, `-95.9%`)** | `301.30s` (`83.24s`) | **`266.85s` (`54.79s`)** | `392.68s -> 270.62s` (**`-31.1%`**) |
| **B** | `tp2` FP32 `:fold` (`miss` build) | `196.05s` | `247.18s`* | `87.66s` | **`1.34s` (`0.0 MiB`, `-98.5%`)** | `276.67s` (`86.25s`) | **`204.03s` (`3.69s`)** | `364.33s -> 205.37s` (**`-43.6%`**) |
| **B_hit** | `tp2` FP32 `:fold` (`hit` restart) | `196.05s` | **`15.34s` (`-92.2%`, `12.8×`)** | `87.66s` | **`1.34s` (`0.0 MiB`, `-98.5%`)** | `276.67s` (`86.25s`) | **`190.72s` (`3.88s`)** | `364.33s -> 192.06s` (**`-47.3%`**) |
| **C** | `sp2` `:branch` | `79.09s` | `196.11s` | `97.93s` | **`1.14s` (`0.0 MiB`, `-98.8%`)** | `310.63s` (`97.57s`) | `313.00s` (`80.99s`) | `408.56s -> 314.14s` (**`-23.1%`**) |
| **D** | `sp2` FP32 `:fold` (`miss` build) | `208.08s` | `266.03s`* | `99.66s` | **`0.77s` (`0.0 MiB`, `-99.2%`)** | `290.21s` (`100.10s`) | **`186.99s` (`3.95s`)** | `389.87s -> 187.76s` (**`-51.8%`**) |
| **D_hit** | `sp2` FP32 `:fold` (`hit` restart) | `208.08s` | **`38.97s` (`-81.3%`, `5.3×`)** | `99.66s` | **`0.78s` (`0.0 MiB`, `-99.2%`)** | `290.21s` (`100.10s`) | **`220.14s` (`26.57s`)** | `389.87s -> 220.92s` (**`-43.3%`**) |

> *Honest note on one-time cold build (`B` `247.18s`, `D` `266.03s`) & `D_hit` `after_free` (`26.57s`)*: First-time `.telafold` construction includes a one-time `100%` full-checkpoint digest (`31.87s` / `44.76s` over `19.53 GiB`) plus writing the deduplicated `~18 GiB` `.telafold` file to disk. This one-time overhead is amortized immediately on the first restart (`15.34s` / `38.97s` via stat-indexed digest hit) and on every single `POST /free` + restore cycle (`-169s` to `-202s` saved per cycle). In `D_hit`, loading the Video VAE during `first` (`45.43s`) evicted part of the `18 GiB` `.telafold` Linux page cache under 30 GiB host RAM, causing a `26.57s` disk re-read on `after_free` (still `-43.3%` faster end-to-end than pre-M2.7).

### 5.2 Warm Steady-State Performance & Profiler Step 3 Breakdown (Physical 2× T4)

| Group | Mode / LoRA | Warm Med Wall (s) | Warm Med DiT (s) | Warm Med VAE (s) | Comm Med (s / %) | Sampling Residency (R0, R1) | Step 3 Wall / LoRA / MLP (ms) |
|---|---|---:|---:|---:|---|---|---|
| **A** | `tp2` `:branch` | `212.10` | `174.83` | `30.76` | `28.66s` (`16.4%`) | `50/50`, `50/50` | `20975.4` / `2970.5` / `8685.3` |
| **B** | `tp2` FP32 `:fold` | **`186.69` (`-11.98%`)** | **`150.80` (`-13.74%`)** | `30.74` | `27.99s` (`18.6%`) | `50/50`, `50/50` | `18427.2` / `0.0` / `7257.2` |
| **C** | `sp2` `:branch` | `206.31` | `168.42` | `30.93` | `15.14s` (`9.0%`) | `36/50`, `37/50` | `20177.9` / `2918.2` / `9344.1` |
| **D** | `sp2` FP32 `:fold` | **`184.19` (`-10.72%` vs C / `-13.16%` vs A)** | **`147.26` (`-12.56%` vs C / `-15.77%` vs A)** | `31.45` | `14.65s` (`10.0%`) | `40/50`, `40/50` | `17904.9` / `0.0` / `8011.1` |

### 5.3 Per-Rank Lifecycle Telemetry, Residency & Bit-Exact Parity (Physical 2× T4)
- **Zero-Spill `dit_park` across all 6 groups**:
  - `B` / `B_hit`: `rank0 park_ms=942.4 / 940.9 (borrowed=9251.1 / 10826.0 MiB)`, `rank1 park_ms=390.8 / 390.9 (borrowed=9194.3 / 9302.0 MiB, shadow=107.7 MiB)`, **`spill_added_mib=0.0`**.
  - `D` / `D_hit`: `rank0 park_ms=388.9 / 394.3 (borrowed=13464.4 / 15804.0 MiB)`, `rank1 park_ms=368.9 / 374.2 (borrowed=15628.3 / 15802.0 MiB, shadow=173.7 MiB)`, **`spill_added_mib=0.0`**.
  - `A` / `C`: `spill_added_mib=0.0` on both ranks (`A` `borrowed=7958.5 / 6436.0 MiB`, `C` `borrowed=13440.4 / 13440.4 MiB`).
- **Exact `dit_residency` Branch Budget**:
  - `A`: `rank=0 expected_branch_mib=1165.5 (non_block=71.8)`, `rank=1 expected_branch_mib=1093.8 (non_block=0.0)`.
  - `C`: `rank=0 expected_branch_mib=1471.8 (non_block=71.8)`, `rank=1 expected_branch_mib=1400.0 (non_block=0.0)`.
- **Bit-Exact Determinism & Zero Drift vs `00c09b0`**:
  - All 6 groups (`A`, `B`, `B_hit`, `C`, `D`, `D_hit`) produced 100% bit-exact MP4s across `first == warm1 == after_free == hit` (`B`/`B_hit` `sha=57e89e676d`, `D`/`D_hit` `sha=a65738e8a2`).
  - All 12 multi-seed (`42 / 43 / 44`) video PSNR and audio correlation numbers matched pre-M2.7 `00c09b0` to **all 6 decimal places** (e.g., `seed42 A vs B = 21.650786 dB`, `C vs D = 19.500881 dB`, `seed44 A vs B = 18.906071 dB`, `C vs D = 19.754395 dB`), confirming zero numerical drift from single-pass `.telafold` caching and zero-spill borrowing.
