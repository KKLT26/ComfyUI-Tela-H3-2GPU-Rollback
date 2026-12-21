"""External Infinite Canvas bridge nodes (`MiniMaxH3CanvasBridge`, `MiniMaxH3TailLatentCache`).

Built directly into `ComfyUI-Tela-H3-Bridge` so external frontends such as
`ZhuYichuan/infinite-canvas` work out of the box without installing a separate custom node:
  - `MiniMaxH3CanvasBridge`: maps flat canvas slots (`prompt`, `width`, `height`, `seconds`,
    `image_1..9`, `audio_1..3`, `prev_video`) into `MiniMaxH3TimelinePlanner` JSON and matches
    exact 17f rollback cut caches (`cut_*.pt` / `cut_stream_*.pt`) or 22f tail latent caches.
  - `MiniMaxH3TailLatentCache`: persists both compact 22f tail continuation caches (LRU) and
    full 17f rollback archives via `rollback_17f.save_full_archive`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
import wave
from pathlib import Path

import folder_paths
import numpy as np
import torch
from PIL import Image

from .rollback_17f import exact_cut_cache_path, save_full_archive

logger = logging.getLogger(__name__)

CACHE_MAX_FILES = 1000
CACHE_MAX_BYTES = 10 * 1024 * 1024 * 1024  # 10 GiB cap
CACHE_MAX_AGE_SECONDS = 30 * 24 * 3600  # 30 days
TAIL_VIDEO_TOKENS = 8  # covers 22+ frames cleanly
TAIL_AUDIO_TOKENS = 64  # covers >2s audio cleanly


def _cache_dir() -> Path:
    base = Path(folder_paths.get_user_directory()) / "h3_tail_latent_cache"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _prune_cache(cache_dir: Path) -> None:
    now = time.time()
    entries: list[tuple[float, int, Path]] = []
    for p in cache_dir.glob("tail_*.pt"):
        try:
            st = p.stat()
            if (now - st.st_mtime) > CACHE_MAX_AGE_SECONDS:
                p.unlink(missing_ok=True)
                continue
            entries.append((st.st_mtime, st.st_size, p))
        except OSError:
            continue
    entries.sort(key=lambda x: x[0], reverse=True)
    kept_bytes = 0
    for idx, (_, size, p) in enumerate(entries):
        if idx >= CACHE_MAX_FILES or (kept_bytes + size) > CACHE_MAX_BYTES:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        else:
            kept_bytes += size


def _frame_fingerprint_from_rgb(arr_uint8: np.ndarray) -> np.ndarray:
    im = Image.fromarray(arr_uint8).resize((16, 16), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _extract_last_frame_from_video(video_obj) -> tuple[np.ndarray | None, int, int]:
    """Extract last RGB frame (uint8 HxWx3) and (width, height) from a ComfyUI VIDEO input."""
    if video_obj is None:
        return None, 0, 0
    try:
        comps = video_obj.get_components()
        imgs = getattr(comps, "images", None)
        if imgs is not None and len(imgs) > 0:
            last = imgs[-1].detach().cpu().numpy()
            arr = np.clip(last * 255.0, 0, 255).astype(np.uint8)
            return arr, int(arr.shape[1]), int(arr.shape[0])
    except Exception:
        pass
    try:
        src = video_obj.get_stream_source()
        if isinstance(src, (str, Path)) and os.path.isfile(str(src)):
            import av

            last_arr = None
            with av.open(str(src)) as container:
                for frame in container.decode(video=0):
                    last_arr = frame.to_ndarray(format="rgb24")
            if last_arr is not None:
                return last_arr, int(last_arr.shape[1]), int(last_arr.shape[0])
    except Exception as exc:
        logger.warning("[H3CanvasBridge] Failed to extract last frame from video: %s", exc)
    return None, 0, 0


def _slice_tail_tensor(t: torch.Tensor, max_t: int) -> torch.Tensor:
    if t.ndim >= 3 and t.shape[2] > max_t:
        t = t[:, :, -max_t:]
    t = t.detach().cpu()
    if t.is_floating_point():
        t = t.to(torch.float16)
    return t.contiguous()


def _slice_carry(carry):
    if carry is None:
        return None
    if isinstance(carry, torch.Tensor):
        return _slice_tail_tensor(carry, TAIL_VIDEO_TOKENS)
    if isinstance(carry, dict):
        return {k: _slice_carry(v) for k, v in carry.items()}
    if isinstance(carry, (list, tuple)):
        return type(carry)(_slice_carry(v) for v in carry)
    return carry


def _find_matching_tail_cache(fp: np.ndarray, width: int, height: int) -> str | None:
    cdir = _cache_dir()
    best_path = None
    best_mae = 1e9
    for p in sorted(cdir.glob("tail_*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            meta = torch.load(p, map_location="cpu", weights_only=False)
            if int(meta.get("width") or 0) != int(width) or int(meta.get("height") or 0) != int(height):
                continue
            cand_fp = meta.get("last_frame_fp")
            if cand_fp is None:
                continue
            mae = float(np.mean(np.abs(fp.astype(np.float32) - np.asarray(cand_fp, dtype=np.float32))))
            if mae < best_mae:
                best_mae = mae
                best_path = str(p)
        except Exception:
            continue
    if best_path is not None and best_mae < 12.0:
        try:
            os.utime(best_path, None)
        except OSError:
            pass
        logger.info("[H3CanvasBridge] Tail latent cache HIT (MAE=%.2f): %s", best_mae, best_path)
        return best_path
    logger.info("[H3CanvasBridge] Tail latent cache MISS (best MAE=%.2f)", best_mae)
    return None


def _align_h3_frames(seconds: float) -> int:
    raw = max(22, int(round(float(seconds) * 24.0)))
    n = max(1, int(round((raw - 5) / 17.0)))
    return min(3592, int(5 + 17 * n))


def _snap_32(val: int) -> int:
    return max(64, int(round(int(val) / 32.0)) * 32)


def _stage_tensor_image(img_tensor, idx: int) -> dict | None:
    if img_tensor is None:
        return None
    arr = img_tensor[0].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])

    digest = hashlib.sha1(arr.tobytes()).hexdigest()[:12]
    input_dir = folder_paths.get_input_directory()
    staged_dir = os.path.join(input_dir, "h3_canvas_staged")
    os.makedirs(staged_dir, exist_ok=True)

    fname = f"ref_{w}x{h}_{digest}.png"
    dst = os.path.join(staged_dir, fname)
    if not os.path.isfile(dst):
        Image.fromarray(arr).save(dst, format="PNG")

    return {"id": f"ref-{idx:02d}", "file": f"h3_canvas_staged/{fname}", "name": fname, "width": w, "height": h}


def _stage_audio(audio_obj, idx: int) -> dict | None:
    if audio_obj is None or not isinstance(audio_obj, dict):
        return None
    waveform = audio_obj.get("waveform")
    sample_rate = int(audio_obj.get("sample_rate") or 44100)
    if waveform is None:
        return None

    wav = waveform[0].detach().cpu().numpy()
    if wav.ndim == 1:
        wav = wav[None, :]
    channels, num_samples = int(wav.shape[0]), int(wav.shape[1])
    pcm = np.clip(wav.T * 32767.0, -32768, 32767).astype(np.int16)
    raw_bytes = pcm.tobytes()

    digest = hashlib.sha1(raw_bytes).hexdigest()[:12]
    input_dir = folder_paths.get_input_directory()
    staged_dir = os.path.join(input_dir, "h3_canvas_staged")
    os.makedirs(staged_dir, exist_ok=True)

    fname = f"aud_{sample_rate}_{digest}.wav"
    dst = os.path.join(staged_dir, fname)
    if not os.path.isfile(dst):
        with wave.open(dst, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(raw_bytes)

    return {
        "id": f"aud-{idx:02d}",
        "file": f"h3_canvas_staged/{fname}",
        "name": fname,
        "mode": "reference",
        "trimStart": 0.0,
        "duration": round(num_samples / float(sample_rate), 3),
    }


def _stage_video_fallback(video_obj) -> tuple[str | None, float]:
    if video_obj is None:
        return None, 0.0
    input_dir = folder_paths.get_input_directory()
    staged_dir = os.path.join(input_dir, "h3_canvas_staged")
    os.makedirs(staged_dir, exist_ok=True)
    fname = f"prev_{uuid.uuid4().hex[:10]}.mp4"
    dst = os.path.join(staged_dir, fname)
    try:
        video_obj.save_to(dst)
        dur = float(video_obj.get_duration() or 0.0)
        return f"h3_canvas_staged/{fname}", dur
    except Exception as exc:
        logger.warning("[H3CanvasBridge] Fallback video stage failed: %s", exc)
        return None, 0.0


class MiniMaxH3TailLatentCache:
    """Save compact 22f tail latent cache (LRU) + full 17f rollback archive for external canvases."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "latent": ("LATENT",),
            }
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "cache_tail"
    CATEGORY = "model/conditioning/minimax"

    def cache_tail(self, video, latent):
        try:
            samples = latent.get("samples") if isinstance(latent, dict) else None
            if samples is not None:
                if getattr(samples, "is_nested", False):
                    parts = samples.unbind()
                    v_lat = _slice_tail_tensor(parts[0], TAIL_VIDEO_TOKENS)
                    a_lat = _slice_tail_tensor(parts[1], TAIL_AUDIO_TOKENS) if len(parts) > 1 else None
                else:
                    v_lat = _slice_tail_tensor(samples, TAIL_VIDEO_TOKENS)
                    a_lat = None

                last_rgb, w, h = _extract_last_frame_from_video(video)
                if last_rgb is not None and w > 0 and h > 0:
                    fp = _frame_fingerprint_from_rgb(last_rgb)
                    cdir = _cache_dir()
                    out_path = cdir / f"tail_{int(time.time())}_{uuid.uuid4().hex[:8]}.pt"
                    payload = {
                        "video_latent": v_lat,
                        "audio_latent": a_lat,
                        "selflift_low_resolution_carry": _slice_carry(latent.get("selflift_low_resolution_carry")),
                        "last_frame_fp": fp,
                        "width": w,
                        "height": h,
                        "created_at": time.time(),
                    }
                    torch.save(payload, out_path)
                    _prune_cache(cdir)
                    try:
                        save_full_archive(video, latent)
                    except Exception:
                        logger.exception("[H3CanvasBridge] Full archive unavailable, tail cache retained")
                    size_mb = out_path.stat().st_size / (1024 * 1024)
                    logger.info("[H3TailCache] Cached tail latent (%.2f MB, %dx%d) -> %s", size_mb, w, h, out_path.name)
        except Exception as exc:
            logger.warning("[H3TailCache] Non-fatal cache write error: %s", exc)
        return (video,)


class MiniMaxH3CanvasBridge:
    """Assemble MiniMaxH3TimelinePlanner JSON from flat external-canvas API workflow slots."""

    @classmethod
    def INPUT_TYPES(cls):
        optional = {f"image_{i}": ("IMAGE",) for i in range(1, 10)}
        for i in range(1, 4):
            optional[f"audio_{i}"] = ("AUDIO",)
        optional["prev_video"] = ("VIDEO",)
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1184, "min": 256, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 672, "min": 256, "max": 2048, "step": 32}),
                "seconds": ("FLOAT", {"default": 10.1, "min": 1.0, "max": 30.0, "step": 0.1}),
                "low_steps": ("INT", {"default": 8, "min": 1, "max": 50}),
                "high_steps": ("INT", {"default": 4, "min": 0, "max": 30}),
                "lowres_scale": ("FLOAT", {"default": 0.6, "min": 0.25, "max": 1.0, "step": 0.05}),
                "upscaler_model": (
                    "STRING",
                    {"default": "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"},
                ),
                "dump_segments": ("BOOLEAN", {"default": False}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("STRING", "INT", "INT", "FLOAT", "INT")
    RETURN_NAMES = ("timeline_data", "width", "height", "generation_seconds", "total_steps")
    FUNCTION = "build"
    CATEGORY = "model/conditioning/minimax"

    def build(
        self,
        prompt: str,
        width: int,
        height: int,
        seconds: float,
        low_steps: int,
        high_steps: int,
        lowres_scale: float,
        upscaler_model: str,
        dump_segments: bool,
        **kwargs,
    ):
        w = _snap_32(width)
        h = _snap_32(height)
        seg_frames = _align_h3_frames(seconds)

        images, img_ids = [], []
        for idx in range(1, 10):
            entry = _stage_tensor_image(kwargs.get(f"image_{idx}"), idx)
            if entry is not None:
                images.append(entry)
                img_ids.append(entry["id"])

        audios, aud_ids = [], []
        for idx in range(1, 4):
            entry = _stage_audio(kwargs.get(f"audio_{idx}"), idx)
            if entry is not None:
                audios.append(entry)
                aud_ids.append(entry["id"])

        raw_parts = [p.strip() for p in (prompt or "").split("===SEG===") if p.strip()] or [""]
        segments = []
        cursor = 0
        overlap = 22
        for txt in raw_parts:
            segments.append({
                "images": img_ids,
                "audios": aud_ids,
                "prompt": txt,
                "startFrame": cursor,
                "endFrame": cursor + seg_frames,
            })
            cursor = cursor + seg_frames - overlap

        total_frames = segments[-1]["endFrame"]
        total_dur = round(total_frames / 24.0, 3)

        external_prev_latent = None
        external_overlap_frames = 0
        video_clips = []
        prev_video = kwargs.get("prev_video")
        if prev_video is not None:
            last_rgb, vw, vh = _extract_last_frame_from_video(prev_video)
            if last_rgb is not None:
                fp = _frame_fingerprint_from_rgb(last_rgb)
                hit = exact_cut_cache_path(prev_video)
                if hit is not None:
                    w, h = _snap_32(vw), _snap_32(vh)
                else:
                    hit = _find_matching_tail_cache(fp, w, h)
                if hit is None and (vw != w or vh != h):
                    hit = _find_matching_tail_cache(fp, vw, vh)
                    if hit is not None:
                        w, h = _snap_32(vw), _snap_32(vh)
                if hit is not None:
                    external_prev_latent = hit
                    external_overlap_frames = 22
                else:
                    rel_vid, vdur = _stage_video_fallback(prev_video)
                    if rel_vid and vdur > 0:
                        video_clips.append({
                            "id": "prev-clip-01",
                            "file": rel_vid,
                            "name": os.path.basename(rel_vid),
                            "start": max(0.0, -vdur),
                            "duration": vdur,
                            "hasAudio": True,
                            "referenceMode": "reference",
                        })

        tl = {
            "version": 10,
            "fps": 24,
            "globalPrompt": "",
            "secondPass": int(high_steps) > 0,
            "secondPassModel": str(upscaler_model).strip(),
            "secondPassHighSteps": max(0, int(high_steps)),
            "secondPassLowresScale": float(lowres_scale),
            "dumpSegments": bool(dump_segments) or len(segments) > 1,
            "selection": {"start": 0, "duration": total_dur},
            "videoAudioEnabled": True,
            "videoClips": video_clips,
            "images": images,
            "audios": audios,
            "segmentConfig": {
                "count": len(segments),
                "activeIndex": 0,
                "mode": "timeline",
                "segments": segments,
            },
        }
        if external_prev_latent is not None:
            tl["externalPrevLatent"] = external_prev_latent
            tl["externalOverlapFrames"] = external_overlap_frames

        total_steps = int(low_steps) + max(0, int(high_steps))
        return (json.dumps(tl, ensure_ascii=False), w, h, total_dur, total_steps)
