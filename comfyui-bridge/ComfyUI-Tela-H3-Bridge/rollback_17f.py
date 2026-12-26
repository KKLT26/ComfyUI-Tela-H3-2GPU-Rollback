"""Native ComfyUI 17-frame lossless rollback nodes + non-invasive TimelineDirector continuation hook.

Works with unmodified upstream `Songssx/ComfyUI-MiniMaxH3-TimelineDirector`, with BOTH:
- Dual-GPU `TelaH3RemoteModelLoader` (zero-VRAM `tela serve`)
- Native single-GPU ComfyUI `UNETLoader`

Also maintains compatible `user/h3_full_latents/` archive layout and `POST /h3-canvas/rollback`
endpoint for external timeline/canvas frontends.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import subprocess
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import av
import torch

import folder_paths

logger = logging.getLogger("ComfyUI-Tela-H3-Bridge.Rollback17F")

TAG = "h3-cut-v1:"
_LIMIT_GB = float(os.environ.get("H3_FULL_LATENT_LIMIT_GB", "10") or "10")
CACHE_LIMIT_BYTES = int(_LIMIT_GB * (1024 ** 3)) if _LIMIT_GB > 0 else 0  # 0 = unlimited
H3_FPS = 24
_WRITE_LOCK = threading.Lock()
_HTTP_BUSY = asyncio.Lock()
_DIRECTOR_HOOK_LOCK = threading.Lock()
_DIRECTOR_HOOK_INSTALLED = False
_STREAM_INDEX_LOCK = threading.Lock()
_STREAM_INDEX_CACHE: dict[tuple[str, int, int], tuple[str, int, int, int] | None] = {}
_HISTORY_LABEL_TO_PATH: dict[str, str] = {}
_USE_WIRED_VIDEO = "(use wired video input)"
_LATEST_ARCHIVED_CLIP = "(latest archived shot)"


def _execution_blocker(message: str | None = None) -> Any:
    from comfy_execution.graph_utils import ExecutionBlocker

    return ExecutionBlocker(message)


def archive_root() -> Path:
    return Path(folder_paths.get_user_directory()) / "h3_full_latents"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_identity(path: str | Path) -> tuple[str, int, int, int]:
    """Hash raw H.264 video packets so SaveVideo metadata remuxes preserve the same key."""
    h = hashlib.sha256()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != H3_FPS:
            raise ValueError(f"Only {H3_FPS}fps MiniMax H3 clips are supported (got {stream.average_rate})")
        frame_count = 0
        for pkt in container.demux(stream):
            if pkt.size:
                h.update(bytes(pkt))
                frame_count += 1
        n = int(stream.frames) if stream.frames else frame_count
        return h.hexdigest(), n, int(stream.width), int(stream.height)


def _to_cpu_fp16(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(device="cpu", dtype=torch.float16).contiguous()


def _write_cache_atomic(dst: Path, data: dict[str, Any]) -> None:
    with _WRITE_LOCK:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            return
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            torch.save(data, tmp)
            if CACHE_LIMIT_BYTES > 0:
                existing = sum(p.stat().st_size for p in dst.parent.glob("*.pt"))
                if existing + tmp.stat().st_size > CACHE_LIMIT_BYTES:
                    raise ValueError(
                        "user/h3_full_latents reached limit; raise H3_FULL_LATENT_LIMIT_GB (or set 0 for unlimited) "
                        "or archive old .pt files"
                    )
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)


def _unpack_latent_tensors(latent: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, int] | None:
    if not isinstance(latent, dict):
        return None
    samples = latent.get("samples")
    if samples is None:
        return None
    low = latent.get("selflift_low_resolution_carry")
    if isinstance(low, dict):
        low = low.get("samples")
    v, a = samples.unbind() if getattr(samples, "is_nested", False) else (samples, None)
    t = int(v.shape[2])
    if (t - 2) % 5 != 0 or t < 7:
        return None
    sampled_frames = 5 + (t - 2) // 5 * 17
    if low is not None and int(low.shape[2]) != t:
        raise ValueError(f"SelfLift carry token length mismatch: low={low.shape[2]} vs video={t}")
    if a is not None and int(a.shape[-1]) != round(sampled_frames * 40 / H3_FPS):
        raise ValueError(
            f"Audio latent length mismatch: audio={a.shape[-1]} vs expected={round(sampled_frames * 40 / H3_FPS)}"
        )
    return v, a, low, t, sampled_frames


def save_full_archive(video: Any, latent: dict[str, Any]) -> tuple[str | None, int]:
    """Save full single-segment or multi-segment AV + SelfLift latent archive keyed by video packet SHA-256."""
    src = video.get_stream_source() if hasattr(video, "get_stream_source") else None
    if not isinstance(src, (str, Path)) or not os.path.isfile(str(src)):
        return None, 0
    if not isinstance(latent, dict):
        return None, 0

    key, n, w, h = stream_identity(src)
    dst = archive_root() / f"{key}.pt"

    # 1. Full multi-segment archive collected across TimelineDirector segments (supports rollback across ALL segments!)
    multi_segs = latent.get("_h3_multi_seg_archive")
    if isinstance(multi_segs, list) and len(multi_segs) >= 2:
        total_covered = sum(int(s["out_end"]) - int(s["out_start"]) for s in multi_segs)
        if total_covered == n and n >= 39:
            if not dst.exists():
                data = {
                    "format": "h3_multi_seg_v1",
                    "count": int(n),
                    "width": int(w),
                    "height": int(h),
                    "segments": multi_segs,
                }
                _write_cache_atomic(dst, data)
                logger.info(
                    "[H3 Rollback17F] Archived multi-segment timeline (%d segments, %d frames) -> %s",
                    len(multi_segs),
                    n,
                    dst.name,
                )
            return key, n
        logger.warning(
            "[H3 Rollback17F] Multi-segment frame count mismatch (covered=%d vs mp4=%d); falling back to tail check",
            total_covered,
            n,
        )

    unpacked = _unpack_latent_tensors(latent)
    if unpacked is None:
        return None, n
    v, a, low, t, frames = unpacked

    # 1b. Dual-end trimmed middle transition clip (`bridge_trimmed` -> saved separately as `trimmed_<key>.pt`
    # so the full bridge latent + dual-trim metadata are preserved without polluting rollback gallery / latest shot)
    trim_meta = latent.get("_h3_bridge_trimmed_meta")
    if isinstance(trim_meta, dict):
        th = int(trim_meta.get("trim_head") or 0)
        tt = int(trim_meta.get("trim_tail") or 0)
        if th > 0 and tt > 0 and (frames - th - tt) == n and n > 0:
            trimmed_dst = archive_root() / f"trimmed_{key}.pt"
            if not trimmed_dst.exists():
                data = {
                    "format": "h3_bridge_trimmed_v1",
                    "video": _to_cpu_fp16(v),
                    "audio": _to_cpu_fp16(a) if a is not None else None,
                    "low": _to_cpu_fp16(low) if low is not None else None,
                    "sampled_frames": int(frames),
                    "trim_head": th,
                    "trim_tail": tt,
                    "count": int(n),
                    "width": int(w),
                    "height": int(h),
                }
                _write_cache_atomic(trimmed_dst, data)
                logger.info(
                    "[H3 Rollback17F] Archived bridge_trimmed clip (%df from %df bridge, -%df/-%df) -> %s",
                    n,
                    frames,
                    th,
                    tt,
                    trimmed_dst.name,
                )
            return key, n

    # 2. Standard single-segment archive format (supports fresh 0f + 5f/22f/39f continuation overlaps)
    if (frames - n) in (0, 5, 22, 39) and n >= 22:
        if not dst.exists():
            data = {
                "video": _to_cpu_fp16(v),
                "audio": _to_cpu_fp16(a) if a is not None else None,
                "low": _to_cpu_fp16(low) if low is not None else None,
                "count": int(n),
                "width": int(w),
                "height": int(h),
            }
            _write_cache_atomic(dst, data)
            logger.info("[H3 Rollback17F] Archived %d frames -> %s", n, dst.name)
        return key, n

    # 3. Tail-only fallback for multi-segment runs executed without the segment-accumulator hook
    if n > frames and frames >= 39:
        net_tail = frames - 22
        if not dst.exists():
            data = {
                "format": "h3_multi_seg_v1",
                "count": int(n),
                "width": int(w),
                "height": int(h),
                "segments": [
                    {
                        "video": _to_cpu_fp16(v),
                        "audio": _to_cpu_fp16(a) if a is not None else None,
                        "low": _to_cpu_fp16(low) if low is not None else None,
                        "sampled_frames": int(frames),
                        "trim_head": 22,
                        "out_start": int(n - net_tail),
                        "out_end": int(n),
                    }
                ],
            }
            _write_cache_atomic(dst, data)
            logger.info(
                "[H3 Rollback17F] Archived tail segment (%df..%df of %df total) -> %s",
                n - net_tail,
                n,
                n,
                dst.name,
            )
        return key, n

    logger.info("[H3 Rollback17F] Skip unsupported timeline: %d frames, %d latent tokens", n, t)
    return None, n


def _anchor_tokens_to_frames(anchor_tokens: int) -> int:
    t = int(anchor_tokens)
    if t < 2 or (t - 2) % 5 != 0:
        raise ValueError(f"anchor_tokens must satisfy (t - 2) % 5 == 0 and >= 2 (got {t})")
    return 5 + ((t - 2) // 5) * 17


def slice_rollback_window(data: dict[str, Any], steps: int, anchor_tokens: int = 7) -> dict[str, Any]:
    """Slice exact `anchor_tokens` (2=5f, 7=22f, 12=39f) continuation guide window at `keep = count - steps * 17`."""
    if data.get("format") == "h3_bridge_trimmed_v1":
        raise ValueError(
            f"Clip is a bridge_trimmed export-only middle transition ({int(data.get('count') or 0)}f from "
            f"{int(data.get('sampled_frames') or 0)}f bridge; head -{int(data.get('trim_head') or 0)}f / "
            f"tail -{int(data.get('trim_tail') or 0)}f) and is not 5-token phase-aligned for 17f rollback. "
            "Use bridge_output='full_spliced' or 'bridge_only' if you plan to continue or bridge it further."
        )
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("rollback_steps must be an integer >= 0")
    anchor_t = int(anchor_tokens)
    anchor_frames = _anchor_tokens_to_frames(anchor_t)
    audio_anchor_t = round(anchor_frames * 40 / H3_FPS)

    total_count = int(data["count"])
    keep = total_count - steps * 17
    if keep < anchor_frames:
        raise ValueError(
            f"Rollback leaves {keep} frames (< {anchor_frames}f anchor minimum); "
            f"max steps={max(0, (total_count - anchor_frames) // 17)}"
        )

    # Multi-segment full archive (`h3_multi_seg_v1`)
    if data.get("format") == "h3_multi_seg_v1" or isinstance(data.get("segments"), list):
        segs = data.get("segments") or []
        chosen = None
        for seg in segs:
            if int(seg["out_start"]) < keep <= int(seg["out_end"]):
                chosen = seg
                break
        if chosen is None:
            min_start = min((int(s["out_start"]) for s in segs), default=total_count)
            max_tail_steps = max(0, (total_count - max(anchor_frames, min_start + 1)) // 17)
            raise ValueError(
                f"Cut point {keep}f is outside archived segment range ({min_start}f..{total_count}f); "
                f"try rollback_steps <= {max_tail_steps}."
            )

        v = chosen["video"]
        a = chosen.get("audio")
        low = chosen.get("low")
        t = int(v.shape[2])
        sampled_frames = int(chosen.get("sampled_frames") or (5 + (t - 2) // 5 * 17))
        trim_head = int(chosen.get("trim_head") or 0)
        local_keep = trim_head + (keep - int(chosen["out_start"]))
        delta = sampled_frames - local_keep
        if local_keep < anchor_frames:
            raise ValueError(
                f"Cut point {keep}f lands only {local_keep}f (< {anchor_frames}f) after an independent segment boundary; "
                "pick a different rollback_steps or shorter anchor_length."
            )
        if delta < 0 or delta % 17 != 0:
            raise ValueError(
                f"Cut point {keep}f is not 17f-aligned inside this independent (overlap=0/1) segment "
                f"(local_keep={local_keep}, sampled={sampled_frames}); pick a step within the final segment."
            )
        local_steps = delta // 17
        end = t - 5 * local_steps
        if end < anchor_t or (end - 2) % 5:
            raise ValueError(f"Unaligned multi-segment latent cut index: end={end}, anchor_t={anchor_t}")
        ae = round(local_keep * 40 / H3_FPS)
        a_start = max(0, ae - audio_anchor_t)
        return {
            "video_latent": v[:, :, end - anchor_t : end].clone(),
            "audio_latent": a[..., a_start:ae].clone() if a is not None else None,
            "selflift_low_resolution_carry": low[:, :, end - anchor_t : end].clone() if low is not None else None,
            "width": int(data["width"]),
            "height": int(data["height"]),
            "keep_frames": keep,
            "anchor_tokens": anchor_t,
            "anchor_frames": anchor_frames,
        }

    # Legacy single-segment format
    end = int(data["video"].shape[2]) - 5 * steps
    if end < anchor_t or (end - 2) % 5:
        raise ValueError(f"Unaligned latent cut index: end={end}, anchor_t={anchor_t}")
    ae = round((5 + (end - 2) // 5 * 17) * 40 / H3_FPS)
    a_start = max(0, ae - audio_anchor_t)
    low, a = data.get("low"), data.get("audio")
    return {
        "video_latent": data["video"][:, :, end - anchor_t : end].clone(),
        "audio_latent": a[..., a_start:ae].clone() if a is not None else None,
        "selflift_low_resolution_carry": low[:, :, end - anchor_t : end].clone() if low is not None else None,
        "width": int(data["width"]),
        "height": int(data["height"]),
        "keep_frames": keep,
        "anchor_tokens": anchor_t,
        "anchor_frames": anchor_frames,
    }


def payload_to_comfy_latent(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert a rollback/tail payload dict into a native ComfyUI MiniMax H3 LATENT dict."""
    from comfy.nested_tensor import NestedTensor

    v_lat = payload["video_latent"].to(dtype=torch.float32)
    a_lat = payload.get("audio_latent")
    if a_lat is not None:
        samples = NestedTensor((v_lat, a_lat.to(dtype=torch.float32)))
    else:
        samples = v_lat
    out: dict[str, Any] = {"samples": samples}
    low = payload.get("selflift_low_resolution_carry")
    if low is not None:
        out["selflift_low_resolution_carry"] = low.to(dtype=torch.float32)
    return out


def render_rollback_cut(
    src_path: str | Path,
    cache_path: Path,
    n_frames: int,
    steps: int,
    out_mp4: Path,
    anchor_tokens: int = 7,
) -> tuple[Path, Path, dict[str, Any]]:
    """Trim viewing MP4 by `steps * 17` frames, tag with `h3-cut-v1:`, and write lossless `cut_<sha>.pt`."""
    data = torch.load(cache_path, map_location="cpu", weights_only=True)
    if int(data["count"]) != int(n_frames):
        raise ValueError(f"Frame count mismatch: video={n_frames} vs archive={data['count']}")
    payload = slice_rollback_window(data, steps, anchor_tokens=anchor_tokens)
    keep = int(payload["keep_frames"])

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(src_path),
            "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
            "-metadata", f"comment={TAG}{cache_path.stem}:{steps}",
            "-vf", f"trim=end_frame={keep}",
            "-af", f"atrim=end={keep / H3_FPS:.9f}",
            "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-threads", "4",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(out_mp4),
        ],
        check=True,
        timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    out_stream_key, out_n, out_w, out_h = stream_identity(out_mp4)
    if (out_n, out_w, out_h) != (keep, int(data["width"]), int(data["height"])):
        raise ValueError(f"Trimmed MP4 mismatch: got {(out_n, out_w, out_h)}, expected {(keep, data['width'], data['height'])}")

    payload = dict(payload)
    payload["source_stream_key"] = cache_path.stem
    payload["rollback_steps"] = int(steps)

    # Save BOTH file-hash cut cache (legacy compatibility) and packet-stream-hash
    # cut cache (survives ComfyUI SaveVideo remuxing, renaming, and moving across folders forever).
    cut_pt = archive_root() / f"cut_{sha256_file(out_mp4)}.pt"
    cut_stream_pt = archive_root() / f"cut_stream_{out_stream_key}.pt"
    _write_cache_atomic(cut_pt, payload)
    _write_cache_atomic(cut_stream_pt, payload)
    logger.info(
        "[H3 Rollback17F] Cut %d -> %d frames (-%df), wrote %s + %s",
        n_frames, keep, steps * 17, cut_pt.name, cut_stream_pt.name,
    )
    return out_mp4, cut_pt, payload


def _cached_stream_identity(path: Path) -> tuple[str, int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    cache_key = (str(path.resolve()), int(st.st_size), int(st.st_mtime_ns))
    with _STREAM_INDEX_LOCK:
        if cache_key in _STREAM_INDEX_CACHE:
            return _STREAM_INDEX_CACHE[cache_key]
    try:
        ident = stream_identity(path)
    except Exception:
        ident = None
    with _STREAM_INDEX_LOCK:
        if len(_STREAM_INDEX_CACHE) > 4096:
            _STREAM_INDEX_CACHE.clear()
        _STREAM_INDEX_CACHE[cache_key] = ident
    return ident


def resolve_archive_for_video(video_path: str | Path) -> Path | None:
    """Locate the full archive (`<stream_sha>.pt`) or cut cache (`cut_stream_*.pt` / `cut_*.pt`) for an MP4."""
    p = Path(video_path)
    if not p.is_file():
        return None
    root = archive_root()
    ident = _cached_stream_identity(p)
    if ident is not None:
        skey = ident[0]
        full_pt = root / f"{skey}.pt"
        if full_pt.is_file():
            return full_pt
        cut_stream_pt = root / f"cut_stream_{skey}.pt"
        if cut_stream_pt.is_file():
            return cut_stream_pt
        trimmed_pt = root / f"trimmed_{skey}.pt"
        if trimmed_pt.is_file():
            return trimmed_pt
    file_cut = root / f"cut_{sha256_file(p)}.pt"
    if file_cut.is_file():
        return file_cut
    return None


def _find_cut_payload(src_path: str | Path, stream_key: str | None = None) -> tuple[dict[str, Any] | None, Path | None]:
    """Match a cut cache by packet stream hash first (remux-proof), then by exact file hash / tag."""
    root = archive_root()
    if stream_key:
        stream_cut = root / f"cut_stream_{stream_key}.pt"
        if stream_cut.is_file():
            return torch.load(stream_cut, map_location="cpu", weights_only=True), stream_cut
    file_cut = root / f"cut_{sha256_file(src_path)}.pt"
    if file_cut.is_file():
        return torch.load(file_cut, map_location="cpu", weights_only=True), file_cut
    try:
        with av.open(str(src_path)) as c:
            tag = c.metadata.get("comment", "")
    except Exception:
        tag = ""
    if tag.startswith(TAG):
        raise ValueError(f"Lossless cut cache missing ({file_cut.name}); re-run rollback from original clip")
    return None, None


def scan_archived_history_items(max_scan: int = 200) -> list[dict[str, Any]]:
    """Scan ComfyUI output/ and input/ and return rich metadata for archived full & cut MP4 clips."""
    root = archive_root()
    if not root.is_dir():
        return []

    full_keys = {p.stem for p in root.glob("*.pt") if not p.name.startswith(("cut_", "trimmed_"))}
    cut_stream_keys = {p.stem[len("cut_stream_"):] for p in root.glob("cut_stream_*.pt")}
    cut_file_keys = {
        p.stem[len("cut_"):] for p in root.glob("cut_*.pt") if not p.name.startswith("cut_stream_")
    }
    if not full_keys and not cut_stream_keys and not cut_file_keys:
        return []

    candidates: list[tuple[float, str, str, Path]] = []
    scan_roots: list[tuple[str, Path]] = []
    try:
        scan_roots.append(("output", Path(folder_paths.get_output_directory())))
    except Exception:
        pass
    try:
        scan_roots.append(("input", Path(folder_paths.get_input_directory())))
    except Exception:
        pass

    for prefix, base_dir in scan_roots:
        if not base_dir.is_dir():
            continue
        for p in base_dir.rglob("*.mp4"):
            try:
                if p.is_file() and not p.is_symlink():
                    rel = p.relative_to(base_dir).as_posix()
                    candidates.append((p.stat().st_mtime, prefix, rel, p))
            except OSError:
                continue

    candidates.sort(key=lambda item: item[0], reverse=True)
    items: list[dict[str, Any]] = []
    new_map: dict[str, str] = {}
    for mtime, prefix, rel, path in candidates[:max_scan]:
        ident = _cached_stream_identity(path)
        if ident is None:
            continue
        skey, n_frames, w, h = ident
        rel_label = f"{prefix}/{rel}"
        kind: str | None = None
        max_steps = 0
        label = ""
        if skey in full_keys:
            kind = "full"
            max_steps = max(0, (n_frames - 22) // 17)
            label = f"[Full -{max_steps}x17f | {n_frames}f] {rel_label}"
        elif skey in cut_stream_keys or (cut_file_keys and sha256_file(path) in cut_file_keys):
            kind = "cut"
            max_steps = max(0, (n_frames - 22) // 17)
            label = f"[Cut Cache | {n_frames}f] {rel_label}"
        if not kind:
            continue

        abs_path = str(path.resolve())
        new_map[label] = abs_path
        folder = str(Path(rel).parent.as_posix())
        if folder == ".":
            folder = ""
        items.append(
            {
                "label": label,
                "kind": kind,
                "root": prefix,
                "subpath": rel,
                "rel_path": rel_label,
                "abs_path": abs_path,
                "filename": path.name,
                "folder": folder,
                "frames": int(n_frames),
                "duration_s": round(float(n_frames) / float(H3_FPS), 3),
                "width": int(w),
                "height": int(h),
                "max_steps": int(max_steps),
                "mtime": float(mtime),
                "mtime_str": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
                "media_url": f"/h3-rollback/media?root={quote(prefix)}&subpath={quote(rel)}",
            }
        )

    with _STREAM_INDEX_LOCK:
        _HISTORY_LABEL_TO_PATH.clear()
        _HISTORY_LABEL_TO_PATH.update(new_map)
    return items


def list_archived_history_clips(max_scan: int = 200) -> list[str]:
    """Scan ComfyUI output/ and input/ for historical MP4s with matching full or cut latent caches."""
    items = scan_archived_history_items(max_scan=max_scan)
    return [_LATEST_ARCHIVED_CLIP, _USE_WIRED_VIDEO] + [it["label"] for it in items]


# ---------------------------------------------------------------------------
# Non-invasive runtime hook into unmodified `Songssx/ComfyUI-MiniMaxH3-TimelineDirector`
# ---------------------------------------------------------------------------

def _trim_mp4_head(mp4_path: str | Path, trim_frames: int) -> None:
    src = Path(mp4_path)
    tmp = src.with_name(f"{src.stem}_trim{src.suffix}")
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(src),
            "-vf", f"trim=start_frame={trim_frames},setpts=PTS-STARTPTS",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-threads", "4",
            "-pix_fmt", "yuv420p", "-an", str(tmp),
        ],
        check=True,
        timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    os.replace(tmp, src)


def _trim_audio_head_dict(audio: dict[str, Any] | None, trim_frames: int) -> dict[str, Any] | None:
    if audio is None or trim_frames <= 0:
        return audio
    wf = audio.get("waveform")
    sr = int(audio.get("sample_rate") or 0)
    if wf is None or sr <= 0:
        return audio
    skip = round(trim_frames / H3_FPS * sr)
    if skip <= 0 or wf.shape[-1] <= skip:
        return audio
    out = dict(audio)
    out["waveform"] = wf[..., skip:].clone()
    return out


def _trim_mp4_head_tail(mp4_path: str | Path, trim_head: int, trim_tail: int, total_frames: int) -> None:
    src = Path(mp4_path)
    end_frame = int(total_frames) - int(trim_tail)
    if end_frame <= int(trim_head):
        raise ValueError(
            f"Cannot trim head={trim_head} + tail={trim_tail} from {total_frames}-frame clip"
        )
    tmp = src.with_name(f"{src.stem}_trimht{src.suffix}")
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(src),
            "-vf", f"trim=start_frame={int(trim_head)}:end_frame={end_frame},setpts=PTS-STARTPTS",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-threads", "4",
            "-pix_fmt", "yuv420p", "-an", str(tmp),
        ],
        check=True,
        timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    os.replace(tmp, src)


def _trim_audio_head_tail_dict(
    audio: dict[str, Any] | None,
    trim_head: int,
    trim_tail: int,
) -> dict[str, Any] | None:
    if audio is None or (trim_head <= 0 and trim_tail <= 0):
        return audio
    wf = audio.get("waveform")
    sr = int(audio.get("sample_rate") or 0)
    if wf is None or sr <= 0:
        return audio
    head_s = max(0, round(trim_head / H3_FPS * sr))
    tail_s = max(0, round(trim_tail / H3_FPS * sr))
    end_s = int(wf.shape[-1]) - tail_s
    if end_s <= head_s:
        return audio
    out = dict(audio)
    out["waveform"] = wf[..., head_s:end_s].clone()
    return out


def _get_node_output_args(res: Any) -> tuple[Any, ...]:
    if hasattr(res, "args"):
        return tuple(res.args)
    if isinstance(res, tuple):
        return res
    return (res,)


def _install_timeline_director_hooks(node_registry: dict[str, Any] | None = None, strict: bool = True) -> bool:
    """Lazily wrap TimelineDirector's loop init/prepare/archive/output for:
    1) Lossless rollback latent continuation on segment 0 (when injected);
    2) Full multi-segment latent collection (when segment_count >= 2) so merged multi-segment clips
       also support full-length 17-frame lossless rollback & continuation.

    Touches ZERO files of TimelineDirector on disk; zero overhead on single-segment non-rollback runs.
    """
    global _DIRECTOR_HOOK_INSTALLED
    with _DIRECTOR_HOOK_LOCK:
        if _DIRECTOR_HOOK_INSTALLED:
            return True
        if node_registry is None:
            import nodes
            node_registry = nodes.NODE_CLASS_MAPPINGS

        init_cls = node_registry.get("MiniMaxH3SegmentVideoInitialize")
        loop_init_cls = node_registry.get("MiniMaxH3FiniteLoopInitialize")
        prep_cls = node_registry.get("MiniMaxH3FiniteLoopPrepare")
        arch_cls = node_registry.get("MiniMaxH3SegmentVideoArchive")
        out_cls = node_registry.get("MiniMaxH3SegmentVideoOutput")

        if prep_cls is None or (init_cls is None and loop_init_cls is None):
            if strict:
                raise RuntimeError(
                    "ComfyUI-MiniMaxH3-TimelineDirector nodes not found in NODE_CLASS_MAPPINGS. "
                    "Please install Songssx/ComfyUI-MiniMaxH3-TimelineDirector separately."
                )
            return False

        def _wrap_init(target_cls):
            orig = target_cls.execute

            @classmethod
            def _wrapped_init(cls, *args, **kwargs):
                res = orig(*args, **kwargs)
                fp = kwargs.get("finite_plan") if "finite_plan" in kwargs else (args[0] if args else None)
                src_fp = fp if isinstance(fp, dict) else {}
                prev_lat = src_fp.get("_h3_rollback_prev_latent")
                ov_frames = src_fp.get("_h3_rollback_overlap")
                bidir_spec = src_fp.get("_h3_bidir_bridge_spec")
                if prev_lat is None and isinstance(src_fp.get("source_plan"), dict):
                    prev_lat = src_fp["source_plan"].get("_h3_rollback_prev_latent")
                    ov_frames = src_fp["source_plan"].get("_h3_rollback_overlap")
                if bidir_spec is None and isinstance(src_fp.get("source_plan"), dict):
                    bidir_spec = src_fp["source_plan"].get("_h3_bidir_bridge_spec")
                out_args = _get_node_output_args(res)
                if out_args and isinstance(out_args[0], dict):
                    st = out_args[0]
                    if isinstance(bidir_spec, dict):
                        st["_h3_bidir_bridge_spec"] = bidir_spec
                        st["previous_latent"] = None
                        st["external_overlap"] = 0
                        st["_h3_ext_overlap"] = 0
                        logger.info(
                            "[H3 BidirBridge] Armed dual-end pure-latent bridge (%df anchor/side, output=%s) in %s",
                            int(bidir_spec.get("anchor_frames") or 22),
                            bidir_spec.get("output_mode", "full_spliced"),
                            cls.__name__,
                        )
                    elif prev_lat is not None:
                        st["previous_latent"] = prev_lat
                        st["_h3_ext_overlap"] = int(ov_frames or 22)
                        logger.info(
                            "[H3 Rollback17F] Injected lossless rollback latent (%df overlap) into %s",
                            st["_h3_ext_overlap"],
                            cls.__name__,
                        )
                return res

            target_cls.execute = _wrapped_init

        if init_cls is not None:
            _wrap_init(init_cls)
        if loop_init_cls is not None:
            _wrap_init(loop_init_cls)

        orig_prep = prep_cls.execute

        @classmethod
        def _wrapped_prep(cls, *args, **kwargs):
            loop_state = kwargs.get("loop_state") if "loop_state" in kwargs else (args[1] if len(args) > 1 else None)
            iter_idx = kwargs.get("iteration_index") if "iteration_index" in kwargs else (args[9] if len(args) > 9 else 0)
            bidir_spec = (
                loop_state.get("_h3_bidir_bridge_spec")
                if (int(iter_idx) == 0 and isinstance(loop_state, dict))
                else None
            )

            # Bidirectional pure-latent bridge: apply dual-end locked anchors + noise_mask directly onto
            # target_latent BEFORE orig_prep (keep overlap=0 so single-end Drift-Control is NOT installed).
            if isinstance(bidir_spec, dict):
                from .bidirectional_bridge import build_bridge_latent_on_target

                mod_args = list(args)
                mod_kwargs = dict(kwargs)
                if "target_latent" in mod_kwargs:
                    mod_kwargs["target_latent"] = build_bridge_latent_on_target(
                        mod_kwargs["target_latent"], bidir_spec
                    )
                elif len(mod_args) > 4:
                    mod_args[4] = build_bridge_latent_on_target(mod_args[4], bidir_spec)
                logger.info(
                    "[H3 BidirBridge] Injected dual-end locked bridge latent (%df head + middle + %df tail)",
                    int(bidir_spec.get("anchor_frames") or 22),
                    int(bidir_spec.get("anchor_frames") or 22),
                )
                return orig_prep(*mod_args, **mod_kwargs)

            res = orig_prep(*args, **kwargs)
            # Detect segment 0 with external rollback latent carry
            if (
                int(iter_idx) == 0
                and isinstance(loop_state, dict)
                and int(loop_state.get("_h3_ext_overlap") or 0) > 0
                and loop_state.get("previous_latent") is not None
            ):
                ext_ov = int(loop_state["_h3_ext_overlap"])
                expand = getattr(res, "expand", None)
                if isinstance(expand, dict):
                    for node_cfg in expand.values():
                        if isinstance(node_cfg, dict) and node_cfg.get("class_type") == "MiniMaxH3FiniteLatentContinuation":
                            inp = node_cfg.setdefault("inputs", {})
                            inp["iteration"] = 1
                            inp["overlap_frames"] = ext_ov
                            inp["previous_latent"] = loop_state["previous_latent"]
                            logger.info(
                                "[H3 Rollback17F] Activated native MiniMaxH3FiniteLatentContinuation (%df overlap)",
                                ext_ov,
                            )
                            break
            return res

        prep_cls.execute = _wrapped_prep

        if arch_cls is not None:
            orig_arch = arch_cls.execute

            @classmethod
            def _wrapped_arch(cls, *args, **kwargs):
                fp_in = kwargs.get("finite_plan") if "finite_plan" in kwargs else (args[0] if len(args) > 0 else None)
                state_in = kwargs.get("state") if "state" in kwargs else (args[1] if len(args) > 1 else None)
                sampled_in = kwargs.get("sampled_latent") if "sampled_latent" in kwargs else (args[2] if len(args) > 2 else None)
                iter_idx = kwargs.get("iteration_index") if "iteration_index" in kwargs else (args[5] if len(args) > 5 else 0)
                idx = int(iter_idx)
                written_before = int(state_in.get("written_frames") or 0) if isinstance(state_in, dict) else 0
                prev_segs = list(state_in.get("_h3_multi_seg_latents") or []) if isinstance(state_in, dict) else []

                # Bidirectional pure-latent bridge post-sampling splice & one-shot decode
                bidir_spec = (
                    state_in.get("_h3_bidir_bridge_spec")
                    if (idx == 0 and isinstance(state_in, dict))
                    else None
                )
                if isinstance(bidir_spec, dict) and isinstance(sampled_in, dict):
                    from .bidirectional_bridge import splice_bidirectional_bridge_latent

                    output_mode = str(bidir_spec.get("output_mode") or "full_spliced")
                    full_lat, bridge_only_lat, splice_meta = splice_bidirectional_bridge_latent(
                        bidir_spec["bridge_plan"],
                        sampled_in,
                        enforce_locked_anchors=bool(bidir_spec.get("enforce_locked_anchors", True)),
                        audio_crossfade_tokens=int(bidir_spec.get("audio_crossfade_tokens", 4)),
                    )
                    mod_args = list(args)
                    mod_kwargs = dict(kwargs)
                    chosen_lat = full_lat if output_mode == "full_spliced" else bridge_only_lat
                    target_frames = (
                        int(splice_meta["full_frames"])
                        if output_mode == "full_spliced"
                        else int(splice_meta["bridge_frames"])
                    )
                    if isinstance(fp_in, dict):
                        patched_fp = dict(fp_in)
                        patched_fp["target_output_frames"] = target_frames
                        if "finite_plan" in mod_kwargs:
                            mod_kwargs["finite_plan"] = patched_fp
                        elif len(mod_args) > 0:
                            mod_args[0] = patched_fp
                    if "sampled_latent" in mod_kwargs:
                        mod_kwargs["sampled_latent"] = chosen_lat
                    elif len(mod_args) > 2:
                        mod_args[2] = chosen_lat

                    res = orig_arch(*mod_args, **mod_kwargs)
                    out_args = _get_node_output_args(res)
                    st = out_args[0] if (out_args and isinstance(out_args[0], dict)) else None
                    if st is not None:
                        if output_mode == "bridge_trimmed":
                            anc_f = int(splice_meta["anchor_frames"])
                            br_f = int(splice_meta["bridge_frames"])
                            vfiles = st.get("video_files") or []
                            if vfiles and os.path.isfile(vfiles[0]):
                                _trim_mp4_head_tail(vfiles[0], anc_f, anc_f, br_f)
                            if st.get("merged_audio") is not None:
                                st["merged_audio"] = _trim_audio_head_tail_dict(st["merged_audio"], anc_f, anc_f)
                            net_f = max(0, br_f - 2 * anc_f)
                            st["written_frames"] = net_f
                            st["_h3_bridge_trimmed_meta"] = {
                                "sampled_frames": br_f,
                                "trim_head": anc_f,
                                "trim_tail": anc_f,
                                "count": net_f,
                            }
                            if isinstance(st.get("finite_plan"), dict):
                                st["finite_plan"] = dict(st["finite_plan"], target_output_frames=net_f)
                            logger.info(
                                "[H3 BidirBridge] Trimmed dual %df anchors -> pure middle transition %df",
                                anc_f,
                                net_f,
                            )
                        else:
                            if isinstance(st.get("finite_plan"), dict):
                                st["finite_plan"] = dict(st["finite_plan"], target_output_frames=target_frames)
                            logger.info(
                                "[H3 BidirBridge] Decoded %s (%df, zero VAE round-trip on A/B)",
                                output_mode,
                                target_frames,
                            )
                    return res

                res = orig_arch(*args, **kwargs)
                out_args = _get_node_output_args(res)
                st = out_args[0] if (out_args and isinstance(out_args[0], dict)) else None

                ext_trimmed = 0
                if (
                    idx == 0
                    and isinstance(state_in, dict)
                    and int(state_in.get("_h3_ext_overlap") or 0) > 0
                    and not int(state_in.get("external_overlap") or 0)  # Avoid double-trim if local customized sampler already trimmed
                    and st is not None
                ):
                    trim_f = int(state_in["_h3_ext_overlap"])
                    vfiles = st.get("video_files") or []
                    if vfiles and os.path.isfile(vfiles[0]):
                        _trim_mp4_head(vfiles[0], trim_f)
                        st["written_frames"] = max(0, int(st.get("written_frames") or 0) - trim_f)
                    if st.get("merged_audio") is not None:
                        st["merged_audio"] = _trim_audio_head_dict(st["merged_audio"], trim_f)
                    ext_trimmed = trim_f
                    logger.info(
                        "[H3 Rollback17F] Trimmed opening %d overlap frames from Shot 2 segment_001 -> %d net frames",
                        trim_f,
                        int(st.get("written_frames") or 0),
                    )

                # Collect per-segment CPU fp16 latents for multi-segment runs (zero overhead on 1-segment runs!)
                if st is not None and isinstance(sampled_in, dict):
                    st_fp = st.get("finite_plan")
                    finite_cfg = st_fp if isinstance(st_fp, dict) and "segment_count" in st_fp else (
                        fp_in if isinstance(fp_in, dict) else {}
                    )
                    seg_count = int(finite_cfg.get("segment_count") or 1)
                    if seg_count >= 2:
                        unpacked = _unpack_latent_tensors(sampled_in)
                        if unpacked is not None:
                            v, a, low, _, sampled_frames = unpacked
                            written_after = int(st.get("written_frames") or written_before)
                            overlaps = finite_cfg.get("segment_overlaps") or [
                                finite_cfg.get("overlap_frames", 0)
                            ] * seg_count
                            if idx == 0:
                                trim_head = ext_trimmed or int(state_in.get("external_overlap") or 0)
                            else:
                                trim_head = int(overlaps[idx]) if idx < len(overlaps) else int(
                                    finite_cfg.get("overlap_frames") or 0
                                )
                            prev_segs.append(
                                {
                                    "video": _to_cpu_fp16(v),
                                    "audio": _to_cpu_fp16(a) if a is not None else None,
                                    "low": _to_cpu_fp16(low) if low is not None else None,
                                    "sampled_frames": int(sampled_frames),
                                    "trim_head": int(trim_head),
                                    "out_start": int(written_before),
                                    "out_end": int(written_after),
                                }
                            )
                            st["_h3_multi_seg_latents"] = prev_segs
                return res

            arch_cls.execute = _wrapped_arch

        if out_cls is not None:
            orig_out = out_cls.execute

            @classmethod
            def _wrapped_out(cls, *args, **kwargs):
                state_in = kwargs.get("state") if "state" in kwargs else (args[0] if len(args) > 0 else None)
                res = orig_out(*args, **kwargs)
                segs = state_in.get("_h3_multi_seg_latents") if isinstance(state_in, dict) else None
                trim_meta = state_in.get("_h3_bridge_trimmed_meta") if isinstance(state_in, dict) else None
                if (isinstance(segs, list) and len(segs) >= 2) or isinstance(trim_meta, dict):
                    out_args = _get_node_output_args(res)
                    if out_args and isinstance(out_args[0], dict):
                        patched_lat = dict(out_args[0])
                        if isinstance(segs, list) and len(segs) >= 2:
                            patched_lat["_h3_multi_seg_archive"] = segs
                        if isinstance(trim_meta, dict):
                            patched_lat["_h3_bridge_trimmed_meta"] = trim_meta
                        if hasattr(res, "args"):
                            return type(res)(patched_lat, *out_args[1:])
                        return (patched_lat, *out_args[1:])
                return res

            out_cls.execute = _wrapped_out

        _DIRECTOR_HOOK_INSTALLED = True
        return True


# ---------------------------------------------------------------------------
# ComfyUI Native Nodes (MIT)
# ---------------------------------------------------------------------------

class MiniMaxH3Archive17F:
    """Archive full AV + SelfLift latents for 17-frame lossless rollback (wire between Sampler and SaveVideo)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "latent": ("LATENT",),
            }
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "archive_info")
    FUNCTION = "archive"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    def archive(self, video, latent):
        key, n = save_full_archive(video, latent)
        trim_meta = latent.get("_h3_bridge_trimmed_meta") if isinstance(latent, dict) else None
        if key and isinstance(trim_meta, dict):
            sampled = int(trim_meta.get("sampled_frames") or n)
            info = (
                f"Archived bridge_trimmed {n}f ({key[:12]}) | preserved full {sampled}f bridge latent "
                "(export-only clip; use full_spliced/bridge_only for further 17f rollback)"
            )
        elif key:
            max_steps = max(0, (n - 22) // 17)
            info = f"Archived {n}f ({key[:12]}) | max rollback steps: {max_steps} (-{max_steps * 17}f)"
        else:
            info = f"Archive skipped (frames={n})"
        return (video, info)


def _resolve_latest_archived_clip() -> Path | None:
    """Return the most recently saved full-archived MP4 (falling back to newest cut cache)."""
    labels = list_archived_history_clips()
    with _STREAM_INDEX_LOCK:
        mapping = dict(_HISTORY_LABEL_TO_PATH)
    for prefix in ("[Full ", "[Cut Cache "):
        for lbl in labels:
            if lbl.startswith(prefix):
                p = mapping.get(lbl)
                if p and os.path.isfile(p):
                    return Path(p)
    return None


class MiniMaxH3Rollback17F:
    """Pre-wired switchable 17-frame lossless rollback node (`enable = False` skips cleanly without disconnecting).

    Supports three input sources (priority: wired `video` > `video_path_override` > `history_clip` dropdown).
    Matches full archives (`<stream_sha>.pt`) AND remux-proof cut caches (`cut_stream_<stream_sha>.pt` /
    `cut_<file_sha>.pt`) regardless of when the clip was generated or whether `SaveVideo` remuxed it.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enable": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "OFF (default): skips rollback & preview SaveVideo cleanly without disconnecting any wires. ON: rolls back the selected/latest clip by steps*17 frames and feeds lossless rollback_latent into Shot 2.",
                    },
                ),
                "rollback_steps": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": 20,
                        "step": 1,
                        "tooltip": "Each step rolls back 17 frames (0 = keep full/cut clip without trimming).",
                    },
                ),
                "history_clip": (
                    list_archived_history_clips(),
                    {
                        "default": _LATEST_ARCHIVED_CLIP,
                        "tooltip": "Pick '(latest archived shot)' for your most recent shot, any archived [Full]/[Cut Cache] clip from output/ & input/, or '(use wired video input)'.",
                    },
                ),
            },
            "optional": {
                "video": ("VIDEO", {"lazy": True}),
                "video_path_override": ("STRING", {"default": "", "multiline": False}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("VIDEO", "LATENT", "STRING")
    RETURN_NAMES = ("video", "rollback_latent", "info")
    FUNCTION = "rollback"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    @classmethod
    def VALIDATE_INPUTS(cls, history_clip=None):
        # Allow freshly generated archived clips picked via the visual gallery without forcing a page refresh.
        return True

    @classmethod
    def IS_CHANGED(
        cls,
        enable: bool = False,
        rollback_steps: int = 1,
        history_clip: str = _LATEST_ARCHIVED_CLIP,
        video=None,
        video_path_override: str = "",
        prompt=None,
        unique_id=None,
    ):
        if not enable:
            return (False,)
        ov = (video_path_override or "").strip().strip('"').strip("'")
        if ov and os.path.isfile(ov):
            st = os.stat(ov)
            return (True, int(rollback_steps), ov, st.st_size, st.st_mtime_ns)
        if history_clip == _LATEST_ARCHIVED_CLIP:
            latest = _resolve_latest_archived_clip()
            if latest is not None:
                st = latest.stat()
                return (True, int(rollback_steps), str(latest), st.st_size, st.st_mtime_ns)
        return (True, int(rollback_steps), history_clip, ov)

    def check_lazy_status(
        self,
        enable: bool = False,
        rollback_steps: int = 1,
        history_clip: str = _LATEST_ARCHIVED_CLIP,
        video=None,
        video_path_override: str = "",
        prompt=None,
        unique_id=None,
    ):
        if not enable:
            return []
        has_video_link = bool(
            prompt
            and unique_id is not None
            and "video" in (prompt.get(str(unique_id), {}).get("inputs") or {})
        )
        if video is None and has_video_link:
            return ["video"]
        return []

    def _resolve_source(self, video: Any, history_clip: str, video_path_override: str) -> tuple[Path, Any]:
        from comfy_api.latest import InputImpl

        if video is not None:
            src = video.get_stream_source() if hasattr(video, "get_stream_source") else None
            if isinstance(src, (str, Path)) and os.path.isfile(str(src)):
                return Path(src), video
        ov = (video_path_override or "").strip().strip('"').strip("'")
        if ov:
            p = Path(ov)
            if not p.is_file():
                raise ValueError(f"video_path_override not found: {p}")
            return p, InputImpl.VideoFromFile(str(p))
        if history_clip == _LATEST_ARCHIVED_CLIP:
            latest = _resolve_latest_archived_clip()
            if latest is not None:
                return latest, InputImpl.VideoFromFile(str(latest))
            raise ValueError(
                "No archived MiniMax H3 shot found yet in output/ or input/. "
                "Generate Shot 1 first (with enable=False) so MiniMaxH3Archive17F archives it."
            )
        if history_clip and history_clip != _USE_WIRED_VIDEO:
            with _STREAM_INDEX_LOCK:
                mapped = _HISTORY_LABEL_TO_PATH.get(history_clip)
            if not mapped:
                list_archived_history_clips()
                with _STREAM_INDEX_LOCK:
                    mapped = _HISTORY_LABEL_TO_PATH.get(history_clip)
            if mapped and os.path.isfile(mapped):
                return Path(mapped), InputImpl.VideoFromFile(mapped)
            raise ValueError(f"Selected history_clip not found on disk: {history_clip}")
        raise ValueError(
            "No video provided: pick a clip from `history_clip`, wire a `video` input, or set `video_path_override`."
        )

    def rollback(
        self,
        enable: bool = False,
        rollback_steps: int = 1,
        history_clip: str = _LATEST_ARCHIVED_CLIP,
        video=None,
        video_path_override: str = "",
        prompt=None,
        unique_id=None,
    ):
        if not enable:
            # Block downstream preview SaveVideo silently while passing None to RollbackContinuePlan (no-op passthrough).
            return (_execution_blocker(None), None, "Rollback disabled (enable=False)")

        from comfy_api.latest import InputImpl

        src, video_obj = self._resolve_source(video, history_clip, video_path_override)
        steps = int(rollback_steps)
        key, n, w, h = stream_identity(src)
        cache_path = archive_root() / f"{key}.pt"

        # 1. Check if this is an already-cut clip (survives SaveVideo remuxing via cut_stream_<key>.pt!)
        if not cache_path.is_file():
            cut_payload, cut_pt = _find_cut_payload(src, stream_key=key)
            if cut_payload is not None:
                if steps == 0:
                    latent_out = payload_to_comfy_latent(cut_payload)
                    keep = int(cut_payload.get("keep_frames") or n)
                    return (
                        _execution_blocker(None),
                        latent_out,
                        f"Loaded historical cut cache ({cut_pt.name}, {keep}f {w}x{h}) -> lossless C1 ready (no duplicate copy saved)",
                    )
                # Cascading rollback: trace cut back to its original full archive if still present
                orig_key = cut_payload.get("source_stream_key")
                prev_steps = int(cut_payload.get("rollback_steps") or 0)
                orig_cache = archive_root() / f"{orig_key}.pt" if orig_key else None
                if orig_cache is not None and orig_cache.is_file():
                    total_steps = prev_steps + steps
                    orig_data = torch.load(orig_cache, map_location="cpu", weights_only=True)
                    orig_n = int(orig_data["count"])
                    out_dir = Path(folder_paths.get_temp_directory()) / "h3_rollback_17f"
                    out_mp4 = out_dir / f"{orig_key[:12]}_rb{total_steps}.mp4"
                    # Trim further from the already-cut MP4 using the exact total_steps latent window
                    payload = slice_rollback_window(orig_data, total_steps)
                    keep = int(payload["keep_frames"])
                    out_mp4.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(src),
                            "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
                            "-metadata", f"comment={TAG}{orig_key}:{total_steps}",
                            "-vf", f"trim=end_frame={keep}",
                            "-af", f"atrim=end={keep / H3_FPS:.9f}",
                            "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-threads", "4",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                            "-movflags", "+faststart", str(out_mp4),
                        ],
                        check=True,
                        timeout=120,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    out_skey, _, _, _ = stream_identity(out_mp4)
                    payload = dict(payload)
                    payload["source_stream_key"] = orig_key
                    payload["rollback_steps"] = total_steps
                    new_cut_pt = archive_root() / f"cut_{sha256_file(out_mp4)}.pt"
                    _write_cache_atomic(new_cut_pt, payload)
                    _write_cache_atomic(archive_root() / f"cut_stream_{out_skey}.pt", payload)
                    latent_out = payload_to_comfy_latent(payload)
                    info = f"Cascaded rollback +{steps} (total -{total_steps * 17}f): {orig_n}f -> {keep}f ({w}x{h}) | {new_cut_pt.name}"
                    return (InputImpl.VideoFromFile(str(out_mp4)), latent_out, info)
                raise ValueError(
                    f"Loaded cut clip ({cut_pt.name}) cannot roll back further because original archive is absent; set rollback_steps=0 to reuse its lossless latent."
                )
            raise ValueError(
                f"No full-latent archive or cut cache found for {src.name} ({key[:12]}). "
                "Generate clips with MiniMaxH3Archive17F connected so their latents are stored in user/h3_full_latents/."
            )

        if steps == 0:
            data = torch.load(cache_path, map_location="cpu", weights_only=True)
            payload = slice_rollback_window(data, 0)
            latent_out = payload_to_comfy_latent(payload)
            return (
                _execution_blocker(None),
                latent_out,
                f"0 steps rollback: kept {n}f ({w}x{h}) | 22f lossless tail latent ready (no duplicate copy saved)",
            )

        out_dir = Path(folder_paths.get_temp_directory()) / "h3_rollback_17f"
        out_mp4 = out_dir / f"{key[:12]}_rb{steps}.mp4"
        cut_mp4, cut_pt, payload = render_rollback_cut(src, cache_path, n, steps, out_mp4)
        latent_out = payload_to_comfy_latent(payload)
        keep = int(payload["keep_frames"])
        info = f"Rolled back {steps} step(s) (-{steps * 17}f): {n}f -> {keep}f ({w}x{h}) | {cut_pt.name}"
        return (InputImpl.VideoFromFile(str(cut_mp4)), latent_out, info)


class MiniMaxH3RollbackContinuePlan:
    """Inject a `MiniMaxH3Rollback17F` latent into unmodified TimelineDirector's `Segment Plan`."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "finite_plan": ("MINIMAX_H3_FINITE_SEGMENT_PLAN",),
                "enable": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "When ON and rollback_latent is enabled/connected, injects lossless C1 continuation into the Director plan. Turn OFF to run an independent shot even while rollback preview is ON.",
                    },
                ),
            },
            "optional": {
                "rollback_latent": ("LATENT", {"lazy": True}),
                "overlap_frames": ("INT", {"default": 22, "min": 22, "max": 22, "step": 1}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("MINIMAX_H3_FINITE_SEGMENT_PLAN",)
    RETURN_NAMES = ("finite_plan",)
    FUNCTION = "inject"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    def check_lazy_status(
        self,
        finite_plan=None,
        enable: bool = True,
        rollback_latent=None,
        overlap_frames: int = 22,
        prompt=None,
        unique_id=None,
    ):
        if not enable:
            return []
        has_link = bool(
            prompt
            and unique_id is not None
            and "rollback_latent" in (prompt.get(str(unique_id), {}).get("inputs") or {})
        )
        if rollback_latent is None and has_link:
            return ["rollback_latent"]
        return []

    def inject(
        self,
        finite_plan,
        enable: bool = True,
        rollback_latent=None,
        overlap_frames: int = 22,
        prompt=None,
        unique_id=None,
    ):
        # Always install non-invasive TimelineDirector hooks (strict only when injecting rollback_latent)
        # so multi-segment runs automatically accumulate full per-segment latents for Archive17F.
        _install_timeline_director_hooks(strict=bool(enable and rollback_latent is not None))
        if not enable or rollback_latent is None:
            return (finite_plan,)
        patched = dict(finite_plan)
        patched["_h3_rollback_prev_latent"] = rollback_latent
        patched["_h3_rollback_overlap"] = int(overlap_frames)
        return (patched,)


# ---------------------------------------------------------------------------
# Optional HTTP endpoint `POST /h3-canvas/rollback` (external frontend compatibility)
# ---------------------------------------------------------------------------

def exact_cut_cache_path(video: Any) -> str | None:
    """Return cached 17f rollback `.pt` path for an exported/trimmed H3 MP4 (file or stream hash)."""
    src = _extract_video_path(video)
    if src is None:
        return None
    try:
        import av

        with av.open(str(src)) as c:
            tag = c.metadata.get("comment", "")
    except Exception:
        tag = ""
    if not tag.startswith(TAG):
        return None
    by_file = archive_root() / f"cut_{sha256_file(src)}.pt"
    if by_file.is_file():
        logger.info("[H3 Rollback17F] Exact cut cache HIT (file): %s", by_file.name)
        return str(by_file)
    try:
        skey, _, _, _ = stream_identity(src)
        by_stream = archive_root() / f"cut_stream_{skey}.pt"
        if by_stream.is_file():
            logger.info("[H3 Rollback17F] Exact cut cache HIT (stream): %s", by_stream.name)
            return str(by_stream)
    except Exception:
        pass
    raise ValueError("H3 cut cache missing or clip modified; re-export rollback cut from original clip")


def _locate_output_mp4(sha: str, size: int) -> tuple[Path, Path, int]:
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha) or type(size) is not int or not 0 < size <= 512 * (1024 ** 2):
        raise ValueError("Invalid video sha256 or size > 512 MiB")
    out_root = Path(folder_paths.get_output_directory())
    ic_dir = out_root / "infinite_canvas"
    candidates: list[Path] = []
    if ic_dir.is_dir():
        candidates.extend(ic_dir.rglob("*.mp4"))
    if out_root.is_dir():
        candidates.extend(out_root.glob("*.mp4"))
    seen: set[Path] = set()
    for p in candidates:
        if p in seen or p.is_symlink() or not p.is_file():
            continue
        seen.add(p)
        if p.stat().st_size != size or sha256_file(p) != sha:
            continue
        key, n, _, _ = stream_identity(p)
        cache = archive_root() / f"{key}.pt"
        if cache.is_file():
            return p, cache, n
        raise ValueError("Archive .pt missing for this clip; generate with MiniMaxH3Archive17F or MiniMaxH3TailLatentCache enabled")
    raise ValueError("Original clip not found in ComfyUI output directory")


def _resolve_safe_media_file(root_name: str, subpath: str) -> Path | None:
    """Resolve an MP4 strictly inside ComfyUI output/ or input/ (blocks path traversal)."""
    if root_name == "output":
        base = Path(folder_paths.get_output_directory()).resolve()
    elif root_name == "input":
        base = Path(folder_paths.get_input_directory()).resolve()
    else:
        return None
    if not subpath or "\x00" in subpath:
        return None
    try:
        candidate = (base / subpath).resolve()
    except OSError:
        return None
    if not candidate.is_relative_to(base):
        return None
    if candidate.is_symlink() or not candidate.is_file() or candidate.suffix.lower() != ".mp4":
        return None
    return candidate


def _unique_export_path(out_dir: Path, base_stem: str, suffix: str) -> Path:
    """Create a collision-free MP4 path inside out_dir (never overwrites existing exports)."""
    clean_stem = re.sub(r"_+$", "", base_stem) or "clip"
    cand = out_dir / f"{clean_stem}{suffix}.mp4"
    idx = 2
    while cand.exists():
        cand = out_dir / f"{clean_stem}{suffix}_{idx}.mp4"
        idx += 1
    return cand


def export_rollback_cut_to_output(src: Path, steps: int) -> dict[str, Any]:
    """Export a 17f-aligned trimmed MP4 directly into `output/h3_director_cuts/` (with lossless cut cache)."""
    if type(steps) is not int or steps < 1 or steps > 20:
        raise ValueError("rollback_steps must be an integer between 1 and 20 to export a trimmed clip")

    key, n, w, h = stream_identity(src)
    out_root = Path(folder_paths.get_output_directory()).resolve()
    cuts_dir = out_root / "h3_director_cuts"
    cuts_dir.mkdir(parents=True, exist_ok=True)

    cache_path = archive_root() / f"{key}.pt"
    if cache_path.is_file():
        keep = n - steps * 17
        if keep < 22:
            raise ValueError(f"Rollback leaves {keep} frames (< 22 min); max steps={(n - 22) // 17}")
        out_mp4 = _unique_export_path(cuts_dir, src.stem, f"_rb{steps}_{keep}f")
        cut_mp4, cut_pt, payload = render_rollback_cut(src, cache_path, n, steps, out_mp4)
        total_steps = steps
        orig_n = n
    else:
        cut_payload, _ = _find_cut_payload(src, stream_key=key)
        if cut_payload is None:
            raise ValueError(f"No full-latent archive or cut cache found for {src.name}")
        orig_key = cut_payload.get("source_stream_key")
        prev_steps = int(cut_payload.get("rollback_steps") or 0)
        orig_cache = archive_root() / f"{orig_key}.pt" if orig_key else None
        if orig_cache is None or not orig_cache.is_file():
            raise ValueError("Original full archive is missing; cannot trim this cut clip further")
        total_steps = prev_steps + steps
        orig_data = torch.load(orig_cache, map_location="cpu", weights_only=True)
        orig_n = int(orig_data["count"])
        payload = slice_rollback_window(orig_data, total_steps)
        keep = int(payload["keep_frames"])
        base_stem = re.sub(r"_rb\d+_\d+f(?:_\d+)?$", "", src.stem)
        out_mp4 = _unique_export_path(cuts_dir, base_stem, f"_rb{total_steps}_{keep}f")
        subprocess.run(
            [
                "ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(src),
                "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
                "-metadata", f"comment={TAG}{orig_key}:{total_steps}",
                "-vf", f"trim=end_frame={keep}",
                "-af", f"atrim=end={keep / H3_FPS:.9f}",
                "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-threads", "4",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(out_mp4),
            ],
            check=True,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out_skey, _, _, _ = stream_identity(out_mp4)
        payload = dict(payload)
        payload["source_stream_key"] = orig_key
        payload["rollback_steps"] = total_steps
        cut_pt = archive_root() / f"cut_{sha256_file(out_mp4)}.pt"
        _write_cache_atomic(cut_pt, payload)
        _write_cache_atomic(archive_root() / f"cut_stream_{out_skey}.pt", payload)
        cut_mp4 = out_mp4

    subpath = cut_mp4.resolve().relative_to(out_root).as_posix()
    rel_path = f"output/{subpath}"
    label = f"[Cut Cache | {keep}f] {rel_path}"
    return {
        "ok": True,
        "label": label,
        "root": "output",
        "subpath": subpath,
        "rel_path": rel_path,
        "filename": cut_mp4.name,
        "orig_frames": int(orig_n),
        "keep_frames": int(keep),
        "steps": int(total_steps),
        "duration_s": round(float(keep) / float(H3_FPS), 3),
        "width": int(w),
        "height": int(h),
        "cut_cache": cut_pt.name,
        "media_url": f"/h3-rollback/media?root=output&subpath={quote(subpath)}",
        "download_url": f"/h3-rollback/media?root=output&subpath={quote(subpath)}&download=1",
    }


def register_http_rollback_route() -> None:
    """Register rollback & visual history picker HTTP endpoints (guarded against duplicate registration)."""
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    server = getattr(PromptServer, "instance", None)
    if server is None:
        return
    existing_paths = {getattr(route, "path", None) for route in getattr(server.routes, "_items", ())}

    if "/h3-rollback/clips" not in existing_paths:
        async def _handle_list_clips(request):
            items = await asyncio.to_thread(scan_archived_history_items, 200)
            public_items = [{k: v for k, v in it.items() if k != "abs_path"} for it in items]
            return web.json_response(
                {
                    "latest_option": _LATEST_ARCHIVED_CLIP,
                    "wired_option": _USE_WIRED_VIDEO,
                    "clips": public_items,
                }
            )

        server.routes.get("/h3-rollback/clips")(_handle_list_clips)

    if "/h3-rollback/media" not in existing_paths:
        async def _handle_media(request):
            root_name = request.query.get("root", "")
            subpath = request.query.get("subpath", "")
            target = _resolve_safe_media_file(root_name, subpath)
            if target is None:
                raise web.HTTPNotFound(text="Video clip not found")
            headers = None
            if request.query.get("download") in ("1", "true"):
                safe_name = re.sub(r'[^A-Za-z0-9._-]', "_", target.name)
                headers = {"Content-Disposition": f'attachment; filename="{safe_name}"'}
            return web.FileResponse(target, headers=headers)

        server.routes.get("/h3-rollback/media")(_handle_media)

    if "/h3-rollback/export" not in existing_paths:
        async def _handle_export(request):
            if request.remote not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                raise web.HTTPForbidden()
            try:
                body = await request.json()
                root_name = str(body.get("root") or "")
                subpath = str(body.get("subpath") or "")
                steps = body.get("steps")
                if not isinstance(steps, int):
                    raise ValueError("steps must be an integer")
                target = _resolve_safe_media_file(root_name, subpath)
                if target is None:
                    raise ValueError("Source MP4 clip not found inside ComfyUI output/ or input/")
                async with _HTTP_BUSY:
                    result = await asyncio.to_thread(export_rollback_cut_to_output, target, steps)
                return web.json_response(result)
            except ValueError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)
            except Exception:
                logger.exception("[H3 Rollback17F] Direct cut export failed")
                return web.json_response({"ok": False, "error": "Export failed; check ComfyUI logs"}, status=500)

        server.routes.post("/h3-rollback/export")(_handle_export)

    if "/h3-canvas/rollback" in existing_paths:
        return

    async def _handle(request):
        if request.remote not in ("127.0.0.1", "::1", "::ffff:127.0.0.1") or urlsplit(
            request.headers.get("Origin", "")
        ).hostname not in ("127.0.0.1", "localhost", "::1"):
            raise web.HTTPForbidden()
        if request.content_type != "application/json" or (request.content_length or 9999) > 1024:
            raise web.HTTPBadRequest()
        try:
            args = await request.json()
            if not isinstance(args, dict) or type(args.get("steps")) is not int:
                raise ValueError("Invalid rollback steps")
            async with _HTTP_BUSY:
                path, cache, n = await asyncio.to_thread(_locate_output_mp4, args.get("sha"), args.get("size"))
                if args["steps"] == 0:
                    return web.json_response({"frames": n, "maxSteps": max(0, (n - 22) // 17)})
                with tempfile.TemporaryDirectory() as td:
                    out_mp4, _, _ = await asyncio.to_thread(
                        render_rollback_cut, path, cache, n, args["steps"], Path(td) / "cut.mp4"
                    )
                    return web.Response(body=out_mp4.read_bytes(), content_type="video/mp4")
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception:
            logger.exception("[H3 Rollback17F] HTTP rollback failed")
            return web.json_response({"error": "Rollback failed; check ComfyUI logs and FFmpeg"}, status=500)

    server.routes.post("/h3-canvas/rollback")(_handle)
