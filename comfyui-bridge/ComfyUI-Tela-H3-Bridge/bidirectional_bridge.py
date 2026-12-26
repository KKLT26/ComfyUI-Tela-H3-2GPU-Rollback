"""Bidirectional Pure-Latent Shot Bridging & Unified Continue/Bridge Node for MiniMax H3.

Zero VAE decode/re-encode round trip:
- **Direct Continuation / 17f Rollback (`continue_17f`)**: slices exact 5-token phase-aligned
  tail latents (`22f / 39f / 5f`, including audio + SelfLift low-res carry) from Shot A
  (with optional `N * 17f` lossless rollback) and injects directly into TimelineDirector.
- **Bidirectional Pure-Latent Bridge (`bidirectional_bridge`)**: locks Shot A's tail raw latents
  at the start and Shot B's head raw latents at the end of a phase-aligned H3 bridge latent with
  dual-end `noise_mask` (`mask=0` -> VISUAL_COND_TIMESTEP=0.999 / AUDIO_COND_TIMESTEP=1.0), then
  splices `A_prefix + sampled_bridge + B_suffix` directly in pure latent space for one-shot decode
  (`PSNR = inf dB` on A and B regions; zero VAE round-trip).

H3 5-token temporal phase invariant:
  FRAME_PER_TOKEN = (1, 4, 4, 4, 4) -> 17 frames per 5 tokens; valid aligned lengths satisfy
  `(T - 2) % 5 == 0` (e.g. 2 tok=5f, 7 tok=22f, 12 tok=39f, 17 tok=56f, 22 tok=73f, 27 tok=90f,
  32 tok=107f, 37 tok=124f). When both `total_t` and `anchor_t` satisfy `(t - 2) % 5 == 0`:
    - `T_a - anchor_t` is a multiple of 5 -> A's tail anchor starts at phase 0 (mod 5).
    - `total_t - anchor_t` is a multiple of 5 -> B's head anchor lands at phase 0 (mod 5).
    - `A[:-anchor_t] + bridge + B[anchor_t:]` preserves exact mod-5 phase across every token!
"""

from __future__ import annotations

import copy
import logging
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger("ComfyUI-Tela-H3-Bridge")

H3_FPS = 24
H3_AUDIO_RATE_HZ = 40
H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

MODE_OFF = "off (正常生成新镜头)"
MODE_CONTINUE = "continue_17f (直接续接 / 17帧回退)"
MODE_BRIDGE = "bidirectional_bridge (前后纯潜空间拼接 A→B)"

BRIDGE_OUTPUT_FULL = "full_spliced (一步出全片: A前+过渡+B后)"
BRIDGE_OUTPUT_ONLY = "bridge_only (仅过渡段·含双端锚点)"
BRIDGE_OUTPUT_TRIM = "bridge_trimmed (仅纯中间段·去双端锚点)"

BRIDGE_DUR_FOLLOW = "follow_planner (跟随导演台时长)"
_CLIP_B_NONE = "(none - only for A->B bridge)"

_BRIDGE_LENGTH_MAP = {
    "73f (22 tok, ~3.0s)": 22,
    "56f (17 tok, ~2.3s)": 17,
    "90f (27 tok, ~3.75s)": 27,
    "107f (32 tok, ~4.5s)": 32,
    "124f (37 tok, ~5.2s)": 37,
    "39f (12 tok, ~1.6s)": 12,
}

_UNIFIED_BRIDGE_DURATIONS = [
    BRIDGE_DUR_FOLLOW,
    "73f (22 tok, ~3.0s)",
    "90f (27 tok, ~3.75s)",
    "107f (32 tok, ~4.5s)",
    "124f (37 tok, ~5.2s)",
    "56f (17 tok, ~2.3s)",
    "39f (12 tok, ~1.6s)",
]

_ANCHOR_LENGTH_MAP = {
    "22f (7 tok, recommended)": 7,
    "39f (12 tok, long-context)": 12,
    "5f (2 tok, compact)": 2,
}

_BRIDGE_OUTPUT_TO_KEY = {
    BRIDGE_OUTPUT_FULL: "full_spliced",
    BRIDGE_OUTPUT_ONLY: "bridge_only",
    BRIDGE_OUTPUT_TRIM: "bridge_trimmed",
    "full_spliced": "full_spliced",
    "bridge_only": "bridge_only",
    "bridge_trimmed": "bridge_trimmed",
}


def h3_tokens_to_frames(tokens: int) -> int:
    """Exact H3 video frame count for `tokens` latent steps."""
    if tokens <= 0:
        return 0
    return sum(H3_FRAME_PER_TOKEN[i % 5] for i in range(tokens))


def h3_frames_to_tokens(frames: int) -> int:
    """Convert an H3-aligned frame count (`5 + 17*k`) to latent tokens (`2 + 5*k`)."""
    f = int(frames)
    if f < 5 or (f - 5) % 17 != 0:
        raise ValueError(f"Frame count {f} is not H3 17-frame aligned (`5 + 17*n` required).")
    return 2 + ((f - 5) // 17) * 5


def h3_frames_to_audio_tokens(frames: int) -> int:
    """Exact H3 40 Hz audio latent length matching `frames` at 24 fps."""
    return int(round(frames * H3_AUDIO_RATE_HZ / float(H3_FPS)))


def _unpack_comfy_latent(latent_dict: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not isinstance(latent_dict, dict) or "samples" not in latent_dict:
        raise ValueError("Expected ComfyUI LATENT dict with 'samples'")
    samples = latent_dict["samples"]
    if getattr(samples, "is_nested", False):
        parts = samples.unbind()
        if len(parts) < 1:
            raise ValueError("Empty NestedTensor in LATENT['samples']")
        video = parts[0]
        audio = parts[1] if len(parts) >= 2 else None
    else:
        video = samples
        audio = None
    if not isinstance(video, torch.Tensor) or video.ndim != 5 or int(video.shape[1]) != 24:
        raise ValueError(
            f"Expected 5D MiniMax H3 video latent [B, 24, T, H, W], got "
            f"{None if not isinstance(video, torch.Tensor) else tuple(video.shape)}"
        )
    v = video[:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
    a = None
    if isinstance(audio, torch.Tensor) and audio.numel() > 0:
        a = audio[:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
    return v, a


def _align_trimmed_head_single_segment(
    v: torch.Tensor,
    a: torch.Tensor | None,
    count_frames: int | None,
    *,
    role: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Align a single-segment continued shot whose opening overlap was trimmed from its MP4."""
    t = int(v.shape[2])
    if t < 7 or (t - 2) % 5 != 0 or not count_frames:
        return v, a
    sampled_frames = h3_tokens_to_frames(t)
    trim_head = sampled_frames - int(count_frames)
    if trim_head <= 0:
        return v, a
    # Drop the largest 5-token (17f) prefix inside the trimmed overlap so the remaining tensor
    # preserves exact `(T - 2) % 5 == 0` phase alignment without resurrecting prior-shot frames.
    skip_tok = (trim_head // 17) * 5
    if skip_tok <= 0 or t - skip_tok < 2:
        return v, a
    new_t = t - skip_tok
    v_aligned = v[:, :, skip_tok:].contiguous()
    a_aligned = a
    if a is not None:
        target_a = h3_frames_to_audio_tokens(h3_tokens_to_frames(new_t))
        if int(a.shape[-1]) > target_a:
            a_aligned = a[..., int(a.shape[-1]) - target_a :].contiguous()
    logger.info(
        "[H3 BidirBridge] Aligned continued Shot %s archive (%df sampled / %df MP4) by skipping %d head tok -> %d tok (%df)",
        role,
        sampled_frames,
        int(count_frames),
        skip_tok,
        new_t,
        h3_tokens_to_frames(new_t),
    )
    return v_aligned, a_aligned


def _load_archive_latent(archive_path: str | Path, *, role: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load raw H3 video (+ optional audio) latent from a `.pt` archive or archived MP4."""
    raw = str(archive_path or "").strip()
    if not raw:
        raise ValueError(f"Empty archive path for Shot {role}")
    p = Path(raw)
    if not p.is_file():
        raise FileNotFoundError(f"Shot {role} archive/video file not found: {p}")

    pt_path = p
    if p.suffix.lower() != ".pt":
        from .rollback_17f import resolve_archive_for_video

        found = resolve_archive_for_video(p)
        if found is None or not found.is_file():
            raise FileNotFoundError(
                f"No lossless H3 full-latent `.pt` archive found for Shot {role} video: {p}. "
                "Save the shot with `MiniMaxH3Archive17F` or pass the `.pt` archive / LATENT directly."
            )
        pt_path = found

    data = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid archive payload in {pt_path}")

    if data.get("format") == "h3_bridge_trimmed_v1":
        raise ValueError(
            f"Shot {role} ({pt_path.name}) is a bridge_trimmed export-only middle transition "
            f"({int(data.get('count') or 0)}f from {int(data.get('sampled_frames') or 0)}f bridge; "
            f"head -{int(data.get('trim_head') or 0)}f / tail -{int(data.get('trim_tail') or 0)}f) "
            "and is not 5-token phase-aligned for further bridging. "
            "Use bridge_output='full_spliced' or 'bridge_only' if you plan to chain clips."
        )

    # Direct cut payload (`video_latent` / `audio_latent`): try tracing back to full archive first
    # so `full_spliced` recovers full A_prefix / B_suffix with exact rollback trim applied!
    if "video_latent" in data:
        orig_key = data.get("source_stream_key")
        prev_steps = int(data.get("rollback_steps") or 0)
        if orig_key:
            from .rollback_17f import archive_root

            orig_pt = archive_root() / f"{orig_key}.pt"
            if orig_pt.is_file():
                v_full, a_full = _load_archive_latent(orig_pt, role=role)
                if prev_steps > 0:
                    trim_tok = 5 * prev_steps
                    if int(v_full.shape[2]) - trim_tok >= 2:
                        new_t = int(v_full.shape[2]) - trim_tok
                        v_full = v_full[:, :, :new_t].contiguous()
                        if a_full is not None:
                            a_keep = h3_frames_to_audio_tokens(h3_tokens_to_frames(new_t))
                            a_full = a_full[..., : min(int(a_full.shape[-1]), a_keep)].contiguous()
                return v_full, a_full

        v = data["video_latent"][:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
        a_raw = data.get("audio_latent")
        a = a_raw[:1].detach().to(device="cpu", dtype=torch.float32).contiguous() if isinstance(a_raw, torch.Tensor) else None
        return v, a

    # Multi-segment archive (`h3_multi_seg_v1`)
    if data.get("format") == "h3_multi_seg_v1" or isinstance(data.get("segments"), list):
        segs = data.get("segments") or []
        if not segs:
            raise ValueError(f"Empty segments list in archive {pt_path}")
        if len(segs) == 1:
            s0 = segs[0]
            v = s0["video"][:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
            a_raw = s0.get("audio")
            a = a_raw[:1].detach().to(device="cpu", dtype=torch.float32).contiguous() if isinstance(a_raw, torch.Tensor) else None
            return v, a

        # Try exact phase-aligned stitch across contiguous overlap segments; otherwise pick boundary segment.
        can_stitch = True
        for seg in segs[1:]:
            th = int(seg.get("trim_head") or 0)
            if th < 5 or (th - 5) % 17 != 0:
                can_stitch = False
                break
        if can_stitch:
            v_cur = segs[0]["video"][:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
            a_cur = segs[0].get("audio")
            a_cur = a_cur[:1].detach().to(device="cpu", dtype=torch.float32).contiguous() if isinstance(a_cur, torch.Tensor) else None
            for seg in segs[1:]:
                th = int(seg.get("trim_head") or 0)
                ov_tok = 2 + ((th - 5) // 17) * 5
                v_next = seg["video"][:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
                if ov_tok >= int(v_cur.shape[2]) or ov_tok >= int(v_next.shape[2]):
                    can_stitch = False
                    break
                v_cur = torch.cat([v_cur[:, :, :-ov_tok], v_next], dim=2)
                a_next = seg.get("audio")
                if a_cur is not None and isinstance(a_next, torch.Tensor):
                    a_ov = min(h3_frames_to_audio_tokens(th), int(a_cur.shape[-1]), int(a_next.shape[-1]))
                    a_next_c = a_next[:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
                    a_cur = torch.cat([a_cur[..., :-a_ov], a_next_c], dim=-1) if a_ov > 0 else torch.cat([a_cur, a_next_c], dim=-1)
                else:
                    a_cur = None
            if can_stitch:
                return v_cur.contiguous(), (a_cur.contiguous() if a_cur is not None else None)

        chosen = segs[-1] if role == "A" else segs[0]
        v = chosen["video"][:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
        a_raw = chosen.get("audio")
        a = a_raw[:1].detach().to(device="cpu", dtype=torch.float32).contiguous() if isinstance(a_raw, torch.Tensor) else None
        return v, a

    # Legacy single-segment archive (`video` / `audio`)
    if "video" in data:
        v = data["video"][:1].detach().to(device="cpu", dtype=torch.float32).contiguous()
        a_raw = data.get("audio")
        a = a_raw[:1].detach().to(device="cpu", dtype=torch.float32).contiguous() if isinstance(a_raw, torch.Tensor) else None
        return _align_trimmed_head_single_segment(v, a, data.get("count"), role=role)

    raise ValueError(f"Unrecognized H3 archive format in {pt_path}")


def _resolve_shot_latent(
    latent_in: dict[str, Any] | None,
    archive_path: str | Path,
    role: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if latent_in is not None:
        return _unpack_comfy_latent(latent_in)
    if str(archive_path or "").strip():
        return _load_archive_latent(archive_path, role=role)
    raise ValueError(
        f"Shot {role} input missing: connect `latent_{role.lower()}` or specify `archive_{role.lower()}_path`."
    )


def _pack_av_latent(video: torch.Tensor, audio: torch.Tensor | None) -> Any:
    if audio is not None:
        from comfy.nested_tensor import NestedTensor

        return NestedTensor((video, audio))
    return video


def build_bridge_plan_and_latent(
    v_a: torch.Tensor,
    a_a: torch.Tensor | None,
    v_b: torch.Tensor,
    a_b: torch.Tensor | None,
    *,
    total_t: int,
    anchor_t: int,
    include_audio: bool = True,
    soft_audio_boundary: bool = True,
    soft_video_edge_tokens: int = 0,
    trim_a_steps_17f: int = 0,
    trim_b_steps_17f: int = 0,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Core dual-end pure-latent bridge builder shared by standalone Prepare and unified Continue/Bridge."""
    total_t = int(total_t)
    anchor_t = int(anchor_t)
    if total_t < 7 or (total_t - 2) % 5 != 0:
        raise ValueError(f"Bridge token length {total_t} is not H3 5-token phase-aligned (`(T - 2) % 5 == 0`).")
    if anchor_t < 2 or (anchor_t - 2) % 5 != 0:
        raise ValueError(f"Anchor token length {anchor_t} is not H3 5-token phase-aligned (`(T - 2) % 5 == 0`).")

    mid_t = total_t - 2 * anchor_t
    if mid_t < 3:
        min_tok = 2 * anchor_t + 3
        while (min_tok - 2) % 5 != 0:
            min_tok += 1
        raise ValueError(
            f"Bridge duration {h3_tokens_to_frames(total_t)}f ({total_t} tok) is too short for "
            f"dual {h3_tokens_to_frames(anchor_t)}f ({anchor_t} tok) anchors: "
            f"select at least {h3_tokens_to_frames(min_tok)}f ({min_tok} tok) or switch anchor_length to 22f/5f."
        )

    if v_a.shape[3:] != v_b.shape[3:]:
        raise ValueError(
            f"Spatial resolution mismatch between Shot A {tuple(v_a.shape[3:])} ({int(v_a.shape[4])*16}x{int(v_a.shape[3])*16}) "
            f"and Shot B {tuple(v_b.shape[3:])} ({int(v_b.shape[4])*16}x{int(v_b.shape[3])*16}) — "
            "both shots must share the same resolution."
        )

    t_a_orig = int(v_a.shape[2])
    t_b_orig = int(v_b.shape[2])
    a_end = t_a_orig - 5 * int(trim_a_steps_17f)
    b_start = 5 * int(trim_b_steps_17f)

    if a_end < anchor_t:
        raise ValueError(
            f"Shot A length after trim ({a_end} tok = {h3_tokens_to_frames(a_end)}f) "
            f"is shorter than anchor_length ({anchor_t} tok = {h3_tokens_to_frames(anchor_t)}f)."
        )
    if t_b_orig - b_start < anchor_t:
        raise ValueError(
            f"Shot B remaining length after trim ({t_b_orig - b_start} tok) "
            f"is shorter than anchor_length ({anchor_t} tok = {h3_tokens_to_frames(anchor_t)}f)."
        )
    if (a_end - anchor_t) % 5 != 0:
        raise ValueError(
            f"Shot A length ({a_end} tok) is not H3 5-token phase-aligned (`(T - 2) % 5 == 0` required for lossless splice)."
        )
    if (t_b_orig - b_start - anchor_t) % 5 != 0:
        raise ValueError(
            f"Shot B length ({t_b_orig - b_start} tok) is not H3 5-token phase-aligned (`(T - 2) % 5 == 0` required for lossless splice)."
        )

    _, _, _, lat_h, lat_w = v_a.shape
    bridge_frames = h3_tokens_to_frames(total_t)
    anchor_frames = h3_tokens_to_frames(anchor_t)
    a_prefix_t = a_end - anchor_t
    a_prefix_frames = h3_tokens_to_frames(a_prefix_t)
    b_suffix_t = t_b_orig - (b_start + anchor_t)
    b_suffix_frames = h3_tokens_to_frames(b_suffix_t) if b_suffix_t > 0 else 0

    # Build video bridge latent + dual-end locked noise_mask
    v_bridge = torch.zeros((1, 24, total_t, lat_h, lat_w), dtype=torch.float32)
    v_a_anchor = v_a[:, :, a_prefix_t:a_end].clone()
    v_b_anchor = v_b[:, :, b_start : b_start + anchor_t].clone()
    v_bridge[:, :, :anchor_t] = v_a_anchor
    v_bridge[:, :, total_t - anchor_t :] = v_b_anchor

    v_mask = torch.ones((1, 1, total_t, 1, 1), dtype=torch.float32)
    v_mask[:, :, :anchor_t] = 0.0
    v_mask[:, :, total_t - anchor_t :] = 0.0
    if int(soft_video_edge_tokens) == 1 and anchor_t >= 2:
        v_mask[:, :, anchor_t - 1] = 0.5
        v_mask[:, :, total_t - anchor_t] = 0.5

    # Build audio bridge latent + dual-end locked audio mask (when available & enabled)
    use_audio = bool(include_audio and (a_a is not None or a_b is not None))
    a_bridge = None
    a_mask = None
    a_prefix_audio = None
    b_suffix_audio = None
    a_anchor_audio = None
    b_anchor_audio = None
    audio_total_t = 0
    audio_anchor_t = 0

    if use_audio:
        audio_total_t = h3_frames_to_audio_tokens(bridge_frames)
        audio_anchor_t = h3_frames_to_audio_tokens(anchor_frames)
        ref_a = a_a if a_a is not None else a_b
        assert ref_a is not None
        a_ch = int(ref_a.shape[1])
        a_st = int(ref_a.shape[2])
        a_bridge = torch.zeros((1, a_ch, a_st, audio_total_t), dtype=torch.float32)
        a_mask = torch.ones((1, 1, a_st, audio_total_t), dtype=torch.float32)

        if a_a is not None:
            a_end_tok = min(int(a_a.shape[-1]), h3_frames_to_audio_tokens(h3_tokens_to_frames(a_end)))
            a_pre_tok = max(0, a_end_tok - audio_anchor_t)
            a_anc_len = a_end_tok - a_pre_tok
            if a_anc_len > 0:
                a_anchor_audio = a_a[..., a_pre_tok:a_end_tok].clone()
                a_bridge[..., :a_anc_len] = a_anchor_audio
                a_mask[..., :a_anc_len] = 0.0
                if soft_audio_boundary:
                    rel = min(4, max(1, a_anc_len // 4))
                    idx = torch.arange(1, rel + 1, dtype=torch.float32)
                    a_mask[..., a_anc_len - rel : a_anc_len] = (
                        0.5 - 0.5 * torch.cos(math.pi * idx / float(rel + 1))
                    ).reshape(1, 1, 1, rel)
            a_prefix_audio = a_a[..., :a_pre_tok].clone()
        else:
            a_prefix_audio = torch.zeros((1, a_ch, a_st, h3_frames_to_audio_tokens(a_prefix_frames)), dtype=torch.float32)

        if a_b is not None:
            b_start_tok = min(int(a_b.shape[-1]), h3_frames_to_audio_tokens(h3_tokens_to_frames(b_start)))
            b_anc_end = min(int(a_b.shape[-1]), b_start_tok + audio_anchor_t)
            b_anc_len = b_anc_end - b_start_tok
            if b_anc_len > 0:
                b_anchor_audio = a_b[..., b_start_tok:b_anc_end].clone()
                a_bridge[..., audio_total_t - b_anc_len :] = b_anchor_audio
                a_mask[..., audio_total_t - b_anc_len :] = 0.0
                if soft_audio_boundary:
                    rel = min(4, max(1, b_anc_len // 4))
                    idx = torch.arange(rel, 0, -1, dtype=torch.float32)
                    a_mask[..., audio_total_t - b_anc_len : audio_total_t - b_anc_len + rel] = (
                        0.5 - 0.5 * torch.cos(math.pi * idx / float(rel + 1))
                    ).reshape(1, 1, 1, rel)
            b_suffix_audio = a_b[..., b_anc_end:].clone()
        else:
            b_suffix_audio = torch.zeros((1, a_ch, a_st, h3_frames_to_audio_tokens(b_suffix_frames)), dtype=torch.float32)

    bridge_latent: dict[str, Any] = {
        "samples": _pack_av_latent(v_bridge, a_bridge),
        "noise_mask": _pack_av_latent(v_mask, a_mask),
    }

    bridge_plan: dict[str, Any] = {
        "format": "h3_bidir_bridge_v1",
        "total_t": total_t,
        "anchor_t": anchor_t,
        "mid_t": mid_t,
        "bridge_frames": bridge_frames,
        "anchor_frames": anchor_frames,
        "mid_frames": bridge_frames - 2 * anchor_frames,
        "lat_h": lat_h,
        "lat_w": lat_w,
        "a_prefix_video": v_a[:, :, :a_prefix_t].clone(),
        "b_suffix_video": v_b[:, :, b_start + anchor_t :].clone(),
        "a_anchor_video": v_a_anchor,
        "b_anchor_video": v_b_anchor,
        "has_audio": use_audio,
        "audio_total_t": audio_total_t,
        "audio_anchor_t": audio_anchor_t,
        "a_prefix_audio": a_prefix_audio,
        "b_suffix_audio": b_suffix_audio,
        "a_anchor_audio": a_anchor_audio,
        "b_anchor_audio": b_anchor_audio,
        "a_prefix_frames": a_prefix_frames,
        "b_suffix_frames": b_suffix_frames,
    }

    full_t = a_prefix_t + total_t + b_suffix_t
    full_frames = h3_tokens_to_frames(full_t)
    info = (
        f"Bidirectional Pure-Latent Bridge Ready: "
        f"bridge={bridge_frames}f ({total_t} tok = {anchor_t} head + {mid_t} free + {anchor_t} tail) | "
        f"anchor={anchor_frames}f/side | full_spliced={full_frames}f ({full_t} tok) | "
        f"audio={'ON (' + str(audio_total_t) + ' tok)' if use_audio else 'OFF'} | "
        f"res={lat_w * 16}x{lat_h * 16}"
    )
    return bridge_latent, bridge_plan, info


def build_bridge_latent_on_target(
    target_latent: dict[str, Any],
    bidir_spec: dict[str, Any],
) -> dict[str, Any]:
    """Overlay dual-end locked bridge anchors + noise_mask onto TimelineDirector's `target_latent`.

    Preserves `target_latent`'s exact device, dtype, and AV NestedTensor structure so BOTH 1-pass
    `SamplerCustomAdvanced` and 2-pass `MiniMaxH3TimelineSelfLiftSampler` run natively without errors.
    """
    bridge_latent = bidir_spec["bridge_latent"]
    bridge_plan = bidir_spec["bridge_plan"]

    tgt_samples = target_latent["samples"]
    tgt_is_nested = bool(getattr(tgt_samples, "is_nested", False))
    tgt_parts = tgt_samples.unbind() if tgt_is_nested else (tgt_samples,)
    tgt_v = tgt_parts[0]
    tgt_a = tgt_parts[1] if len(tgt_parts) >= 2 else None

    src_samples = bridge_latent["samples"]
    src_mask = bridge_latent["noise_mask"]
    src_parts = src_samples.unbind() if getattr(src_samples, "is_nested", False) else (src_samples,)
    src_mask_parts = src_mask.unbind() if getattr(src_mask, "is_nested", False) else (src_mask,)

    src_v = src_parts[0]
    src_vm = src_mask_parts[0]
    src_a = src_parts[1] if len(src_parts) >= 2 else None
    src_am = src_mask_parts[1] if len(src_mask_parts) >= 2 else None

    expected_v_tail = (int(bridge_plan["total_t"]), int(bridge_plan["lat_h"]), int(bridge_plan["lat_w"]))
    actual_v_tail = (int(tgt_v.shape[2]), int(tgt_v.shape[3]), int(tgt_v.shape[4]))
    if actual_v_tail != expected_v_tail:
        raise ValueError(
            f"Director target_latent video shape (T,H,W)={actual_v_tail} does not match "
            f"Bidirectional Bridge plan {expected_v_tail}."
        )

    out_v = src_v.to(device=tgt_v.device, dtype=tgt_v.dtype).expand(tgt_v.shape[0], -1, -1, -1, -1).clone()
    out_vm = src_vm.to(device=tgt_v.device, dtype=torch.float32).expand(tgt_v.shape[0], 1, -1, 1, 1).clone()

    out = dict(target_latent)
    if tgt_is_nested and tgt_a is not None:
        if src_a is not None and src_am is not None and tuple(src_a.shape[1:]) == tuple(tgt_a.shape[1:]):
            out_a = src_a.to(device=tgt_a.device, dtype=tgt_a.dtype).expand(tgt_a.shape[0], -1, -1, -1).clone()
            out_am = src_am.to(device=tgt_a.device, dtype=torch.float32).expand(tgt_a.shape[0], 1, -1, -1).clone()
        else:
            # Audio bridging disabled or audio latent absent on archives: keep unlocked fresh audio generation
            out_a = tgt_a.clone()
            out_am = torch.ones(
                (tgt_a.shape[0], 1, tgt_a.shape[2], tgt_a.shape[3]),
                device=tgt_a.device,
                dtype=torch.float32,
            )
        from comfy.nested_tensor import NestedTensor

        out["samples"] = NestedTensor((out_v, out_a))
        out["noise_mask"] = NestedTensor((out_vm, out_am))
    else:
        out["samples"] = out_v
        out["noise_mask"] = out_vm
    return out


def splice_bidirectional_bridge_latent(
    bridge_plan: dict[str, Any],
    sampled_bridge_latent: dict[str, Any],
    *,
    enforce_locked_anchors: bool = True,
    audio_crossfade_tokens: int = 4,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Pure-latent splice `A_prefix + sampled_bridge + B_suffix` returning `(full_lat, bridge_only_lat, meta)`."""
    if not isinstance(bridge_plan, dict) or bridge_plan.get("format") != "h3_bidir_bridge_v1":
        raise ValueError("Invalid H3_BRIDGE_PLAN input (expected output from MiniMaxH3BidirectionalBridgePrepare).")

    v_bridge, a_bridge = _unpack_comfy_latent(sampled_bridge_latent)
    total_t = int(bridge_plan["total_t"])
    anchor_t = int(bridge_plan["anchor_t"])
    lat_h = int(bridge_plan["lat_h"])
    lat_w = int(bridge_plan["lat_w"])

    if tuple(v_bridge.shape) != (1, 24, total_t, lat_h, lat_w):
        raise ValueError(
            f"Sampled bridge video latent shape {tuple(v_bridge.shape)} does not match "
            f"bridge_plan expected (1, 24, {total_t}, {lat_h}, {lat_w})."
        )

    v_bridge_clean = v_bridge.clone()
    if enforce_locked_anchors:
        v_bridge_clean[:, :, :anchor_t] = bridge_plan["a_anchor_video"]
        v_bridge_clean[:, :, total_t - anchor_t :] = bridge_plan["b_anchor_video"]

    v_parts: list[torch.Tensor] = []
    a_pre_v = bridge_plan["a_prefix_video"]
    b_suf_v = bridge_plan["b_suffix_video"]
    if int(a_pre_v.shape[2]) > 0:
        v_parts.append(a_pre_v)
    v_parts.append(v_bridge_clean)
    if int(b_suf_v.shape[2]) > 0:
        v_parts.append(b_suf_v)
    full_video = torch.cat(v_parts, dim=2).contiguous()
    full_t = int(full_video.shape[2])
    full_frames = h3_tokens_to_frames(full_t)

    full_audio = None
    a_bridge_only = a_bridge.clone() if a_bridge is not None else None
    a_bridge_clean = a_bridge.clone() if a_bridge is not None else None
    if a_bridge_clean is not None:
        if bridge_plan.get("has_audio"):
            a_pre_a = bridge_plan.get("a_prefix_audio")
            b_suf_a = bridge_plan.get("b_suffix_audio")
            a_anc = bridge_plan.get("a_anchor_audio")
            b_anc = bridge_plan.get("b_anchor_audio")
            cf = max(0, int(audio_crossfade_tokens))

            if a_pre_a is not None and int(a_pre_a.shape[-1]) > 0:
                if a_anc is not None and cf > 0:
                    eff_cf = min(cf, int(a_anc.shape[-1]), int(a_bridge_clean.shape[-1]))
                    idx = torch.arange(1, eff_cf + 1, dtype=torch.float32)
                    w_br = (0.5 - 0.5 * torch.cos(math.pi * idx / float(eff_cf + 1))).reshape(1, 1, 1, eff_cf)
                    a_bridge_clean[..., :eff_cf] = a_anc[..., :eff_cf] * (1.0 - w_br) + a_bridge_clean[..., :eff_cf] * w_br
                left_cat = torch.cat([a_pre_a, a_bridge_clean], dim=-1)
            else:
                left_cat = a_bridge_clean

            if b_suf_a is not None and int(b_suf_a.shape[-1]) > 0:
                if b_anc is not None and cf > 0:
                    eff_cf = min(cf, int(b_anc.shape[-1]), int(left_cat.shape[-1]))
                    idx = torch.arange(1, eff_cf + 1, dtype=torch.float32)
                    w_b = (0.5 - 0.5 * torch.cos(math.pi * idx / float(eff_cf + 1))).reshape(1, 1, 1, eff_cf)
                    left_cat[..., -eff_cf:] = left_cat[..., -eff_cf:] * (1.0 - w_b) + b_anc[..., -eff_cf:] * w_b
                full_audio = torch.cat([left_cat, b_suf_a], dim=-1).contiguous()
            else:
                full_audio = left_cat.contiguous()
        else:
            # Audio bridging disabled: pad silent audio around sampled bridge so full_spliced still decodes cleanly
            a_pre_t = h3_frames_to_audio_tokens(int(bridge_plan["a_prefix_frames"]))
            b_suf_t = h3_frames_to_audio_tokens(int(bridge_plan["b_suffix_frames"]))
            parts_a = []
            if a_pre_t > 0:
                parts_a.append(torch.zeros((*a_bridge_clean.shape[:3], a_pre_t), dtype=a_bridge_clean.dtype))
            parts_a.append(a_bridge_clean)
            if b_suf_t > 0:
                parts_a.append(torch.zeros((*a_bridge_clean.shape[:3], b_suf_t), dtype=a_bridge_clean.dtype))
            full_audio = torch.cat(parts_a, dim=-1).contiguous()

        target_a_t = h3_frames_to_audio_tokens(full_frames)
        cur_a_t = int(full_audio.shape[-1])
        if cur_a_t > target_a_t:
            full_audio = full_audio[..., :target_a_t].contiguous()
        elif cur_a_t < target_a_t:
            pad = torch.zeros(
                (full_audio.shape[0], full_audio.shape[1], full_audio.shape[2], target_a_t - cur_a_t),
                dtype=full_audio.dtype,
            )
            full_audio = torch.cat([full_audio, pad], dim=-1).contiguous()

    full_spliced_latent = {"samples": _pack_av_latent(full_video, full_audio)}
    bridge_only_latent = {
        "samples": _pack_av_latent(
            v_bridge_clean.contiguous(),
            a_bridge_only.contiguous() if a_bridge_only is not None else None,
        )
    }

    info = (
        f"Spliced Pure-Latent Timeline: "
        f"A_prefix({bridge_plan['a_prefix_frames']}f) + Bridge({bridge_plan['bridge_frames']}f) + "
        f"B_suffix({bridge_plan['b_suffix_frames']}f) = {full_frames}f ({full_t} video tok"
        + (f", {int(full_audio.shape[-1])} audio tok)" if full_audio is not None else ", video-only)")
    )
    meta = {
        "full_t": full_t,
        "full_frames": full_frames,
        "bridge_frames": int(bridge_plan["bridge_frames"]),
        "anchor_frames": int(bridge_plan["anchor_frames"]),
        "info": info,
    }
    return full_spliced_latent, bridge_only_latent, meta


def _sync_finite_plan_for_bridge(
    finite_plan: dict[str, Any] | None,
    *,
    shot_w: int,
    shot_h: int,
    bridge_duration: str,
) -> tuple[dict[str, Any] | None, int]:
    """Resolve bridge token length and sync copied `finite_plan` resolution & duration for A->B bridge."""
    if bridge_duration != BRIDGE_DUR_FOLLOW:
        explicit_t = _BRIDGE_LENGTH_MAP.get(bridge_duration)
        if explicit_t is None:
            raise ValueError(f"Unsupported bridge_duration: {bridge_duration!r}")
    else:
        explicit_t = None

    if finite_plan is None:
        return None, (explicit_t if explicit_t is not None else 22)

    patched = copy.deepcopy(finite_plan)
    ptype = patched.get("type")

    if ptype == "MINIMAX_H3_TIMELINE_PLAN":
        tl = patched.setdefault("timeline", {})
        seg_cfg = tl.get("segmentConfig") or {}
        seg_count = int(seg_cfg.get("count") or 0)
        segs = seg_cfg.get("segments") or []
        if seg_count >= 2:
            raise ValueError(
                f"Bidirectional A->B bridge requires a single bridge segment in MiniMaxH3TimelinePlanner "
                f"(got segmentConfig.count={seg_count}). Set Segments to 1 (or 0) before running A->B bridge."
            )
        if explicit_t is not None:
            total_t = explicit_t
            bridge_frames = h3_tokens_to_frames(total_t)
            patched["length"] = bridge_frames
            patched["generation_seconds"] = bridge_frames / float(H3_FPS)
            tl.setdefault("selection", {})["duration"] = bridge_frames / float(H3_FPS)
            if seg_count == 1 and segs:
                segs[0]["startFrame"] = 0
                segs[0]["endFrame"] = bridge_frames
        else:
            if seg_count == 1 and segs:
                bridge_frames = int(segs[0].get("endFrame", 0)) - int(segs[0].get("startFrame", 0))
            else:
                bridge_frames = int(patched.get("length") or 73)
            total_t = h3_frames_to_tokens(bridge_frames)

        orig_w, orig_h = int(patched.get("width") or 0), int(patched.get("height") or 0)
        if (orig_w, orig_h) != (shot_w, shot_h):
            logger.info(
                "[H3 BidirBridge] Auto-synced planner resolution %dx%d -> %dx%d to match Shot A & B latents",
                orig_w,
                orig_h,
                shot_w,
                shot_h,
            )
        patched["width"] = int(shot_w)
        patched["height"] = int(shot_h)
        return patched, total_t

    if ptype == "minimax_h3_finite_segment_plan":
        seg_count = int(patched.get("segment_count") or 1)
        if seg_count >= 2:
            raise ValueError(
                f"Bidirectional A->B bridge requires a single segment plan (got segment_count={seg_count})."
            )
        seg_plans = patched.get("segment_plans") or []
        src_plan = patched.get("source_plan") if isinstance(patched.get("source_plan"), dict) else None
        if explicit_t is not None:
            total_t = explicit_t
            bridge_frames = h3_tokens_to_frames(total_t)
            patched["segment_lengths"] = [bridge_frames]
            patched["target_output_frames"] = bridge_frames
            patched["segment_overlaps"] = [0]
            patched["overlap_frames"] = 0
            for sp in ([src_plan] if src_plan is not None else []) + list(seg_plans):
                if isinstance(sp, dict):
                    sp["length"] = bridge_frames
                    sp["generation_seconds"] = bridge_frames / float(H3_FPS)
                    if isinstance(sp.get("timeline"), dict):
                        sp["timeline"].setdefault("selection", {})["duration"] = bridge_frames / float(H3_FPS)
        else:
            lengths = patched.get("segment_lengths") or []
            bridge_frames = int(lengths[0]) if lengths else int(patched.get("target_output_frames") or 73)
            total_t = h3_frames_to_tokens(bridge_frames)

        for sp in ([src_plan] if src_plan is not None else []) + list(seg_plans):
            if isinstance(sp, dict):
                sp["width"] = int(shot_w)
                sp["height"] = int(shot_h)
        return patched, total_t

    # Unknown custom dict: return copied dict with explicit or default 73f
    return patched, (explicit_t if explicit_t is not None else 22)


def _list_clips_for_b() -> list[str]:
    from .rollback_17f import list_archived_history_clips

    return [_CLIP_B_NONE] + list_archived_history_clips()


# ---------------------------------------------------------------------------
# Unified Single Node: Direct Continuation / 17f Rollback + A->B Pure-Latent Bridge
# ---------------------------------------------------------------------------

class MiniMaxH3LatentContinueBridge:
    """All-in-one MiniMax H3 continuation & bidirectional pure-latent bridge node for TimelineDirector.

    Drop a single node between `MiniMaxH3TimelinePlanner` (`Segment Plan`) and
    `MiniMaxH3FiniteSegmentVideoSampler` (`finite_plan`):
    - `off`: normal fresh generation (0 overhead, skips preview SaveVideo cleanly).
    - `continue_17f`: direct continuation (`trim_a_steps_17f=0`) or 17f-aligned lossless rollback
      (`trim_a_steps_17f>=1`), supporting `22f / 39f / 5f` tail anchors + SelfLift carry.
    - `bidirectional_bridge`: dual-end pure-latent A->B transition locking Shot A's tail and Shot B's
      head in pure latent space, then one-shot splicing `A_prefix + bridge + B_suffix` (`PSNR = inf`
      on A & B, zero VAE round-trip, compatible with 1-pass & 2-pass SelfLift and 2-GPU Tela VAE!).
    """

    @classmethod
    def INPUT_TYPES(cls):
        from .rollback_17f import _LATEST_ARCHIVED_CLIP, list_archived_history_clips

        return {
            "required": {
                "mode": (
                    [MODE_OFF, MODE_CONTINUE, MODE_BRIDGE],
                    {
                        "default": MODE_OFF,
                        "tooltip": (
                            "off: 正常生成新镜头（透传不干预）；"
                            "continue_17f: 直接续接 / 17帧无损回退（仅用镜头 A）；"
                            "bidirectional_bridge: 前后纯潜空间拼接（锁定镜头 A 尾 + 镜头 B 头，零 VAE 二次编码）。"
                        ),
                    },
                ),
                "clip_a": (
                    list_archived_history_clips(),
                    {
                        "default": _LATEST_ARCHIVED_CLIP,
                        "tooltip": "前段镜头 A（直接续接时=被续接镜头；前后拼接时=前段镜头 A）。可用节点内置图库弹窗选片。",
                    },
                ),
                "trim_a_steps_17f": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 20,
                        "step": 1,
                        "tooltip": "镜头 A 尾部回退步数（每步退 17 帧）：0 = 不裁剪直接续接/取末尾；≥1 = 往前退 N×17 帧。",
                    },
                ),
                "clip_b": (
                    _list_clips_for_b(),
                    {
                        "default": _CLIP_B_NONE,
                        "tooltip": "后段镜头 B（仅在 bidirectional_bridge 前后拼接模式使用）。可用节点内置图库弹窗选片。",
                    },
                ),
                "trim_b_steps_17f": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 20,
                        "step": 1,
                        "tooltip": "镜头 B 开头跳过步数（每步跳过 17 帧；仅 bidirectional_bridge 模式使用）。",
                    },
                ),
                "anchor_length": (
                    list(_ANCHOR_LENGTH_MAP.keys()),
                    {
                        "default": "22f (7 tok, recommended)",
                        "tooltip": (
                            "锁定潜空间锚点长度：22f (7 tok) 为 H3 推荐默认（~0.92s 动作/音频惯性）；"
                            "39f (12 tok) 为长上下文（前后拼接需桥接时长 ≥90f，推荐 107f/124f）；5f (2 tok) 为紧凑锚点。"
                        ),
                    },
                ),
                "bridge_output": (
                    [BRIDGE_OUTPUT_FULL, BRIDGE_OUTPUT_ONLY, BRIDGE_OUTPUT_TRIM],
                    {
                        "default": BRIDGE_OUTPUT_FULL,
                        "tooltip": (
                            "仅前后拼接生效：full_spliced = 一步纯潜空间拼合 A前+过渡+B后 并一次性解码（可继续归档/续接）；"
                            "bridge_only = 仅输出过渡段（含双端锚点，可继续归档/续接）；"
                            "bridge_trimmed = 仅导出纯中间过渡段（供外部剪辑软件使用，不参与二次 17f 回退续接）。"
                        ),
                    },
                ),
                "bridge_duration": (
                    _UNIFIED_BRIDGE_DURATIONS,
                    {
                        "default": BRIDGE_DUR_FOLLOW,
                        "tooltip": "仅前后拼接生效：follow_planner = 直接使用导演台设定时长；也可在此强制指定 5-token 对齐桥接时长。",
                    },
                ),
            },
            "optional": {
                "finite_plan": ("MINIMAX_H3_FINITE_SEGMENT_PLAN",),
                "video_a": ("VIDEO", {"lazy": True}),
                "video_b": ("VIDEO", {"lazy": True}),
                "latent_a": ("LATENT", {"lazy": True}),
                "latent_b": ("LATENT", {"lazy": True}),
                "path_a_override": ("STRING", {"default": "", "multiline": False}),
                "path_b_override": ("STRING", {"default": "", "multiline": False}),
                "include_audio": ("BOOLEAN", {"default": True}),
                "soft_audio_boundary": ("BOOLEAN", {"default": True}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("MINIMAX_H3_FINITE_SEGMENT_PLAN", "VIDEO", "LATENT", "STRING")
    RETURN_NAMES = ("finite_plan", "cut_preview_video", "latent_out", "info")
    FUNCTION = "apply"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    @classmethod
    def VALIDATE_INPUTS(cls, clip_a=None, clip_b=None, **kwargs):
        # Allow freshly archived clips chosen via visual modal without forcing browser refresh.
        return True

    @classmethod
    def _stat_sig_for_clip(cls, clip_val: str, override_val: str) -> tuple[Any, ...]:
        from .rollback_17f import (
            _HISTORY_LABEL_TO_PATH,
            _LATEST_ARCHIVED_CLIP,
            _STREAM_INDEX_LOCK,
            _resolve_latest_archived_clip,
            list_archived_history_clips,
        )

        ov = (override_val or "").strip().strip('"').strip("'")
        if ov and os.path.isfile(ov):
            st = os.stat(ov)
            return ("ov", ov, st.st_size, st.st_mtime_ns)
        if clip_val == _LATEST_ARCHIVED_CLIP:
            latest = _resolve_latest_archived_clip()
            if latest is not None:
                st = latest.stat()
                return ("latest", str(latest), st.st_size, st.st_mtime_ns)
            return ("latest", None)
        if clip_val and clip_val not in (_CLIP_B_NONE, "(use wired video input)"):
            with _STREAM_INDEX_LOCK:
                mapped = _HISTORY_LABEL_TO_PATH.get(clip_val)
            if not mapped:
                list_archived_history_clips()
                with _STREAM_INDEX_LOCK:
                    mapped = _HISTORY_LABEL_TO_PATH.get(clip_val)
            if mapped and os.path.isfile(mapped):
                st = os.stat(mapped)
                return ("clip", mapped, st.st_size, st.st_mtime_ns)
        return ("raw", clip_val, ov)

    @classmethod
    def IS_CHANGED(
        cls,
        mode: str = MODE_OFF,
        clip_a: str = "(latest archived shot)",
        trim_a_steps_17f: int = 0,
        clip_b: str = _CLIP_B_NONE,
        trim_b_steps_17f: int = 0,
        anchor_length: str = "22f (7 tok, recommended)",
        bridge_output: str = BRIDGE_OUTPUT_FULL,
        bridge_duration: str = BRIDGE_DUR_FOLLOW,
        finite_plan=None,
        video_a=None,
        video_b=None,
        latent_a=None,
        latent_b=None,
        path_a_override: str = "",
        path_b_override: str = "",
        include_audio: bool = True,
        soft_audio_boundary: bool = True,
        prompt=None,
        unique_id=None,
    ):
        if mode == MODE_OFF:
            return (MODE_OFF,)
        sig_a = cls._stat_sig_for_clip(clip_a, path_a_override)
        if mode == MODE_CONTINUE:
            return (mode, sig_a, int(trim_a_steps_17f), anchor_length)
        sig_b = cls._stat_sig_for_clip(clip_b, path_b_override)
        return (
            mode,
            sig_a,
            int(trim_a_steps_17f),
            sig_b,
            int(trim_b_steps_17f),
            anchor_length,
            bridge_output,
            bridge_duration,
            bool(include_audio),
            bool(soft_audio_boundary),
        )

    def check_lazy_status(
        self,
        mode: str = MODE_OFF,
        clip_a: str = "(latest archived shot)",
        trim_a_steps_17f: int = 0,
        clip_b: str = _CLIP_B_NONE,
        trim_b_steps_17f: int = 0,
        anchor_length: str = "22f (7 tok, recommended)",
        bridge_output: str = BRIDGE_OUTPUT_FULL,
        bridge_duration: str = BRIDGE_DUR_FOLLOW,
        finite_plan=None,
        video_a=None,
        video_b=None,
        latent_a=None,
        latent_b=None,
        path_a_override: str = "",
        path_b_override: str = "",
        include_audio: bool = True,
        soft_audio_boundary: bool = True,
        prompt=None,
        unique_id=None,
    ):
        if mode == MODE_OFF:
            return []
        inputs = (prompt.get(str(unique_id), {}).get("inputs") or {}) if (prompt and unique_id is not None) else {}
        needed: list[str] = []
        if latent_a is None and "latent_a" in inputs:
            needed.append("latent_a")
        elif video_a is None and "video_a" in inputs:
            needed.append("video_a")
        if mode == MODE_BRIDGE:
            if latent_b is None and "latent_b" in inputs:
                needed.append("latent_b")
            elif video_b is None and "video_b" in inputs:
                needed.append("video_b")
        return needed

    @staticmethod
    def _resolve_clip_path(
        *,
        video_in: Any,
        clip_label: str,
        path_override: str,
        role: str,
    ) -> Path:
        from .rollback_17f import (
            _HISTORY_LABEL_TO_PATH,
            _LATEST_ARCHIVED_CLIP,
            _STREAM_INDEX_LOCK,
            _USE_WIRED_VIDEO,
            _resolve_latest_archived_clip,
            list_archived_history_clips,
        )

        if video_in is not None:
            src = video_in.get_stream_source() if hasattr(video_in, "get_stream_source") else None
            if isinstance(src, (str, Path)) and os.path.isfile(str(src)):
                return Path(src)
        ov = (path_override or "").strip().strip('"').strip("'")
        if ov:
            p = Path(ov)
            if not p.is_file():
                raise ValueError(f"Shot {role} path_override not found: {p}")
            return p
        if clip_label == _LATEST_ARCHIVED_CLIP:
            latest = _resolve_latest_archived_clip()
            if latest is not None:
                return latest
            raise ValueError(
                f"No archived MiniMax H3 shot found yet for Shot {role}. "
                "Generate a shot first (mode=off) with MiniMaxH3Archive17F connected."
            )
        if clip_label and clip_label not in (_USE_WIRED_VIDEO, _CLIP_B_NONE):
            with _STREAM_INDEX_LOCK:
                mapped = _HISTORY_LABEL_TO_PATH.get(clip_label)
            if not mapped:
                list_archived_history_clips()
                with _STREAM_INDEX_LOCK:
                    mapped = _HISTORY_LABEL_TO_PATH.get(clip_label)
            if mapped and os.path.isfile(mapped):
                return Path(mapped)
            raise ValueError(f"Selected Shot {role} clip not found on disk: {clip_label}")
        if role == "B":
            raise ValueError(
                "前后拼接模式需要同时选择后段镜头 B：请在节点上点击「🎬 选镜头 B」、"
                "在 clip_b 下拉选择归档视频，或连接 video_b / latent_b / path_b_override。"
            )
        raise ValueError(
            "未指定镜头 A：请在节点上点击「🎬 选镜头 A」、在 clip_a 下拉选择归档视频，"
            "或连接 video_a / latent_a / path_a_override。"
        )

    def _run_continue_mode(
        self,
        *,
        finite_plan: dict[str, Any] | None,
        clip_a: str,
        trim_a_steps_17f: int,
        anchor_t: int,
        video_a: Any,
        latent_a: dict[str, Any] | None,
        path_a_override: str,
    ):
        import folder_paths
        from .rollback_17f import (
            TAG,
            _execution_blocker,
            _find_cut_payload,
            _write_cache_atomic,
            archive_root,
            payload_to_comfy_latent,
            render_rollback_cut,
            sha256_file,
            slice_rollback_window,
            stream_identity,
        )

        anchor_frames = h3_tokens_to_frames(anchor_t)
        steps = int(trim_a_steps_17f)

        # Direct raw LATENT A continuation path (when user wires `latent_a` directly)
        if latent_a is not None:
            v_a, a_a = _unpack_comfy_latent(latent_a)
            low_a = latent_a.get("selflift_low_resolution_carry")
            if isinstance(low_a, dict):
                low_a = low_a.get("samples")
            t_a = int(v_a.shape[2])
            end = t_a - 5 * steps
            if end < anchor_t or (end - 2) % 5 != 0:
                raise ValueError(
                    f"Shot A latent ({t_a} tok) cannot trim {steps} steps with {anchor_frames}f ({anchor_t} tok) anchor."
                )
            keep_frames = h3_tokens_to_frames(end)
            ae = h3_frames_to_audio_tokens(keep_frames)
            a_anc_t = h3_frames_to_audio_tokens(anchor_frames)
            payload = {
                "video_latent": v_a[:, :, end - anchor_t : end].clone(),
                "audio_latent": a_a[..., max(0, ae - a_anc_t) : ae].clone() if a_a is not None else None,
                "selflift_low_resolution_carry": (
                    low_a[:1, :, end - anchor_t : end].detach().cpu().clone()
                    if isinstance(low_a, torch.Tensor) and int(low_a.shape[2]) == t_a
                    else None
                ),
                "keep_frames": keep_frames,
            }
            latent_out = payload_to_comfy_latent(payload)
            patched_fp = finite_plan
            if finite_plan is not None:
                patched_fp = dict(finite_plan)
                patched_fp["_h3_rollback_prev_latent"] = latent_out
                patched_fp["_h3_rollback_overlap"] = anchor_frames
            info = (
                f"Direct continuation from wired latent_a: kept {keep_frames}f (-{steps * 17}f) | "
                f"{anchor_frames}f ({anchor_t} tok) lossless tail anchor ready"
            )
            return (patched_fp, _execution_blocker(None), latent_out, info)

        src = self._resolve_clip_path(
            video_in=video_a,
            clip_label=clip_a,
            path_override=path_a_override,
            role="A",
        )
        # Allow direct .pt archive path via path_a_override
        if src.suffix.lower() == ".pt":
            data = torch.load(src, map_location="cpu", weights_only=True)
            if "video_latent" in data:
                if steps > 0:
                    raise ValueError("Cut cache .pt cannot roll back further without its full archive; set trim_a_steps_17f=0.")
                if int(data["video_latent"].shape[2]) < anchor_t:
                    raise ValueError(
                        f"Cut cache {src.name} only holds {int(data['video_latent'].shape[2])} tok; "
                        f"choose a smaller anchor_length or select the original [Full] archive."
                    )
                payload = dict(data)
                if int(data["video_latent"].shape[2]) > anchor_t:
                    payload["video_latent"] = data["video_latent"][:, :, -anchor_t:].clone()
                    a_anc_t = h3_frames_to_audio_tokens(anchor_frames)
                    if isinstance(data.get("audio_latent"), torch.Tensor):
                        payload["audio_latent"] = data["audio_latent"][..., -a_anc_t:].clone()
                    if isinstance(data.get("selflift_low_resolution_carry"), torch.Tensor):
                        payload["selflift_low_resolution_carry"] = data["selflift_low_resolution_carry"][:, :, -anchor_t:].clone()
                keep = int(data.get("keep_frames") or anchor_frames)
            else:
                payload = slice_rollback_window(data, steps, anchor_tokens=anchor_t)
                keep = int(payload["keep_frames"])
            latent_out = payload_to_comfy_latent(payload)
            patched_fp = finite_plan
            if finite_plan is not None:
                patched_fp = dict(finite_plan)
                patched_fp["_h3_rollback_prev_latent"] = latent_out
                patched_fp["_h3_rollback_overlap"] = anchor_frames
            info = f"Loaded archive {src.name}: kept {keep}f (-{steps * 17}f) | {anchor_frames}f lossless tail anchor ready"
            return (patched_fp, _execution_blocker(None), latent_out, info)

        key, n, w, h = stream_identity(src)
        cache_path = archive_root() / f"{key}.pt"
        cut_video_out: Any = _execution_blocker(None)

        if not cache_path.is_file():
            cut_payload, cut_pt = _find_cut_payload(src, stream_key=key)
            if cut_payload is None:
                raise ValueError(
                    f"No full-latent archive or cut cache found for {src.name} ({key[:12]}). "
                    "Generate clips with MiniMaxH3Archive17F connected so their latents are stored in user/h3_full_latents/."
                )
            orig_key = cut_payload.get("source_stream_key")
            prev_steps = int(cut_payload.get("rollback_steps") or 0)
            orig_cache = archive_root() / f"{orig_key}.pt" if orig_key else None

            if steps == 0:
                if int(cut_payload["video_latent"].shape[2]) < anchor_t:
                    if orig_cache is not None and orig_cache.is_file():
                        orig_data = torch.load(orig_cache, map_location="cpu", weights_only=True)
                        cut_payload = slice_rollback_window(orig_data, prev_steps, anchor_tokens=anchor_t)
                    else:
                        raise ValueError(
                            f"Cut cache {cut_pt.name} only stores {int(cut_payload['video_latent'].shape[2])} tok "
                            f"(< {anchor_t} tok for {anchor_frames}f anchor). Switch anchor_length to 22f or pick the [Full] archive."
                        )
                elif int(cut_payload["video_latent"].shape[2]) > anchor_t:
                    cut_payload = dict(cut_payload)
                    cut_payload["video_latent"] = cut_payload["video_latent"][:, :, -anchor_t:].clone()
                    a_anc_t = h3_frames_to_audio_tokens(anchor_frames)
                    if isinstance(cut_payload.get("audio_latent"), torch.Tensor):
                        cut_payload["audio_latent"] = cut_payload["audio_latent"][..., -a_anc_t:].clone()
                    if isinstance(cut_payload.get("selflift_low_resolution_carry"), torch.Tensor):
                        cut_payload["selflift_low_resolution_carry"] = cut_payload["selflift_low_resolution_carry"][:, :, -anchor_t:].clone()
                latent_out = payload_to_comfy_latent(cut_payload)
                keep = int(cut_payload.get("keep_frames") or n)
                info = f"Loaded cut cache ({cut_pt.name}, {keep}f {w}x{h}) -> {anchor_frames}f lossless continuation ready"
            else:
                if orig_cache is None or not orig_cache.is_file():
                    raise ValueError(
                        f"Loaded cut clip ({cut_pt.name}) cannot roll back further because original archive is absent; "
                        "set trim_a_steps_17f=0 to reuse its lossless latent."
                    )
                from comfy_api.latest import InputImpl

                total_steps = prev_steps + steps
                orig_data = torch.load(orig_cache, map_location="cpu", weights_only=True)
                orig_n = int(orig_data["count"])
                payload = slice_rollback_window(orig_data, total_steps, anchor_tokens=anchor_t)
                keep = int(payload["keep_frames"])
                out_dir = Path(folder_paths.get_temp_directory()) / "h3_rollback_17f"
                out_mp4 = out_dir / f"{orig_key[:12]}_rb{total_steps}.mp4"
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
                cut_video_out = InputImpl.VideoFromFile(str(out_mp4))
                info = (
                    f"Cascaded rollback +{steps} (total -{total_steps * 17}f): {orig_n}f -> {keep}f ({w}x{h}) | "
                    f"{anchor_frames}f anchor ready"
                )
        elif steps == 0:
            data = torch.load(cache_path, map_location="cpu", weights_only=True)
            payload = slice_rollback_window(data, 0, anchor_tokens=anchor_t)
            latent_out = payload_to_comfy_latent(payload)
            info = f"Direct continue (0 rollback): kept {n}f ({w}x{h}) | {anchor_frames}f ({anchor_t} tok) lossless tail anchor ready"
        else:
            from comfy_api.latest import InputImpl

            out_dir = Path(folder_paths.get_temp_directory()) / "h3_rollback_17f"
            out_mp4 = out_dir / f"{key[:12]}_rb{steps}.mp4"
            cut_mp4, cut_pt, payload = render_rollback_cut(
                src, cache_path, n, steps, out_mp4, anchor_tokens=anchor_t
            )
            latent_out = payload_to_comfy_latent(payload)
            keep = int(payload["keep_frames"])
            cut_video_out = InputImpl.VideoFromFile(str(cut_mp4))
            info = (
                f"Rolled back {steps} step(s) (-{steps * 17}f): {n}f -> {keep}f ({w}x{h}) | "
                f"{anchor_frames}f anchor ready | {cut_pt.name}"
            )

        patched_fp = finite_plan
        if finite_plan is not None:
            patched_fp = dict(finite_plan)
            patched_fp["_h3_rollback_prev_latent"] = latent_out
            patched_fp["_h3_rollback_overlap"] = anchor_frames
        return (patched_fp, cut_video_out, latent_out, info)

    def _run_bridge_mode(
        self,
        *,
        finite_plan: dict[str, Any] | None,
        clip_a: str,
        trim_a_steps_17f: int,
        clip_b: str,
        trim_b_steps_17f: int,
        anchor_t: int,
        bridge_output: str,
        bridge_duration: str,
        video_a: Any,
        video_b: Any,
        latent_a: dict[str, Any] | None,
        latent_b: dict[str, Any] | None,
        path_a_override: str,
        path_b_override: str,
        include_audio: bool,
        soft_audio_boundary: bool,
    ):
        from .rollback_17f import _execution_blocker

        if latent_a is not None:
            v_a, a_a = _unpack_comfy_latent(latent_a)
        else:
            src_a = self._resolve_clip_path(
                video_in=video_a, clip_label=clip_a, path_override=path_a_override, role="A"
            )
            v_a, a_a = _load_archive_latent(src_a, role="A")

        if latent_b is not None:
            v_b, a_b = _unpack_comfy_latent(latent_b)
        else:
            src_b = self._resolve_clip_path(
                video_in=video_b, clip_label=clip_b, path_override=path_b_override, role="B"
            )
            v_b, a_b = _load_archive_latent(src_b, role="B")

        if v_a.shape[3:] != v_b.shape[3:]:
            raise ValueError(
                f"镜头 A ({int(v_a.shape[4])*16}x{int(v_a.shape[3])*16}) 与 "
                f"镜头 B ({int(v_b.shape[4])*16}x{int(v_b.shape[3])*16}) 分辨率不一致，无法纯潜空间拼接。"
            )

        shot_w = int(v_a.shape[4]) * 16
        shot_h = int(v_a.shape[3]) * 16
        patched_fp, total_t = _sync_finite_plan_for_bridge(
            finite_plan, shot_w=shot_w, shot_h=shot_h, bridge_duration=bridge_duration
        )

        bridge_latent, bridge_plan, info = build_bridge_plan_and_latent(
            v_a,
            a_a,
            v_b,
            a_b,
            total_t=total_t,
            anchor_t=anchor_t,
            include_audio=bool(include_audio),
            soft_audio_boundary=bool(soft_audio_boundary),
            soft_video_edge_tokens=0,
            trim_a_steps_17f=int(trim_a_steps_17f),
            trim_b_steps_17f=int(trim_b_steps_17f),
        )

        output_mode = _BRIDGE_OUTPUT_TO_KEY.get(bridge_output, "full_spliced")
        if patched_fp is not None:
            patched_fp["_h3_bidir_bridge_spec"] = {
                "bridge_latent": bridge_latent,
                "bridge_plan": bridge_plan,
                "output_mode": output_mode,
                "anchor_frames": int(bridge_plan["anchor_frames"]),
                "enforce_locked_anchors": True,
                "audio_crossfade_tokens": 4 if soft_audio_boundary else 0,
                "include_audio": bool(include_audio),
            }

        info = f"[{output_mode}] {info}"
        logger.info("[H3 ContinueBridge] %s", info)
        return (patched_fp, _execution_blocker(None), bridge_latent, info)

    def apply(
        self,
        mode: str = MODE_OFF,
        clip_a: str = "(latest archived shot)",
        trim_a_steps_17f: int = 0,
        clip_b: str = _CLIP_B_NONE,
        trim_b_steps_17f: int = 0,
        anchor_length: str = "22f (7 tok, recommended)",
        bridge_output: str = BRIDGE_OUTPUT_FULL,
        bridge_duration: str = BRIDGE_DUR_FOLLOW,
        finite_plan=None,
        video_a=None,
        video_b=None,
        latent_a=None,
        latent_b=None,
        path_a_override: str = "",
        path_b_override: str = "",
        include_audio: bool = True,
        soft_audio_boundary: bool = True,
        prompt=None,
        unique_id=None,
    ):
        from .rollback_17f import _execution_blocker, _install_timeline_director_hooks

        # Always install non-invasive TimelineDirector hooks (strict only when injecting into a finite_plan).
        _install_timeline_director_hooks(strict=bool(mode != MODE_OFF and finite_plan is not None))

        if mode == MODE_OFF:
            return (finite_plan, _execution_blocker(None), None, "Normal fresh generation (mode=off)")

        anchor_t = _ANCHOR_LENGTH_MAP.get(anchor_length)
        if anchor_t is None:
            raise ValueError(f"Unsupported anchor_length: {anchor_length!r}")

        if mode == MODE_CONTINUE:
            return self._run_continue_mode(
                finite_plan=finite_plan,
                clip_a=clip_a,
                trim_a_steps_17f=trim_a_steps_17f,
                anchor_t=anchor_t,
                video_a=video_a,
                latent_a=latent_a,
                path_a_override=path_a_override,
            )

        if mode == MODE_BRIDGE:
            return self._run_bridge_mode(
                finite_plan=finite_plan,
                clip_a=clip_a,
                trim_a_steps_17f=trim_a_steps_17f,
                clip_b=clip_b,
                trim_b_steps_17f=trim_b_steps_17f,
                anchor_t=anchor_t,
                bridge_output=bridge_output,
                bridge_duration=bridge_duration,
                video_a=video_a,
                video_b=video_b,
                latent_a=latent_a,
                latent_b=latent_b,
                path_a_override=path_a_override,
                path_b_override=path_b_override,
                include_audio=include_audio,
                soft_audio_boundary=soft_audio_boundary,
            )

        raise ValueError(f"Unsupported mode: {mode!r}")


# ---------------------------------------------------------------------------
# Standalone Low-Level Nodes (for custom KSampler / non-Director workflows)
# ---------------------------------------------------------------------------

class MiniMaxH3BidirectionalBridgePrepare:
    """Prepare a phase-aligned H3 bridge LATENT locking Shot A's tail and Shot B's head in pure latent space.

    Works with standard ComfyUI KSampler / SamplerCustomAdvanced on both Tela 2-GPU (TP2/SP2)
    and native ComfyUI MiniMax H3 models, with zero VAE decode/re-encode round trips.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bridge_duration": (
                    list(_BRIDGE_LENGTH_MAP.keys()),
                    {
                        "default": "73f (22 tok, ~3.0s)",
                        "tooltip": "Total bridge latent length (5-token / 17-frame phase-aligned). Must leave at least 3 free tokens (~12f) between the two anchors.",
                    },
                ),
                "anchor_length": (
                    list(_ANCHOR_LENGTH_MAP.keys()),
                    {
                        "default": "22f (7 tok, recommended)",
                        "tooltip": (
                            "Locked raw-latent anchor length on EACH end (Shot A tail + Shot B head): "
                            "22f (7 tok) is the recommended H3 default (~0.92s motion/audio inertia; pairs best with 73f/90f bridge); "
                            "5f (2 tok) is compact; 39f (12 tok) gives ~1.63s long context (requires >= 90f, best with 107f/124f bridge)."
                        ),
                    },
                ),
                "include_audio": ("BOOLEAN", {"default": True}),
                "soft_audio_boundary": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Apply a gentle 4-token cosine release at the inner edges of both locked audio anchors to prevent clicks/pops.",
                    },
                ),
                "soft_video_edge_tokens": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 1,
                        "tooltip": "0 (recommended): keep both anchors 100% locked for lossless pure-latent splice. 1: allow 50% denoise on the single innermost anchor token for freer motion transition.",
                    },
                ),
                "trim_a_steps_17f": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 20,
                        "tooltip": "Optional rollback of Shot A's tail by N x 17 frames before taking the head anchor.",
                    },
                ),
                "trim_b_steps_17f": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 20,
                        "tooltip": "Optional skip of Shot B's opening by M x 17 frames before taking the tail anchor.",
                    },
                ),
            },
            "optional": {
                "latent_a": ("LATENT",),
                "latent_b": ("LATENT",),
                "archive_a_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional fallback if latent_a is unconnected: path to `.pt` archive or archived MP4 from MiniMaxH3Archive17F.",
                    },
                ),
                "archive_b_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional fallback if latent_b is unconnected: path to `.pt` archive or archived MP4 from MiniMaxH3Archive17F.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("LATENT", "H3_BRIDGE_PLAN", "STRING")
    RETURN_NAMES = ("bridge_latent", "bridge_plan", "info")
    FUNCTION = "prepare"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    def prepare(
        self,
        bridge_duration: str = "73f (22 tok, ~3.0s)",
        anchor_length: str = "22f (7 tok, recommended)",
        include_audio: bool = True,
        soft_audio_boundary: bool = True,
        soft_video_edge_tokens: int = 0,
        trim_a_steps_17f: int = 0,
        trim_b_steps_17f: int = 0,
        latent_a: dict[str, Any] | None = None,
        latent_b: dict[str, Any] | None = None,
        archive_a_path: str = "",
        archive_b_path: str = "",
    ):
        total_t = _BRIDGE_LENGTH_MAP.get(bridge_duration)
        if total_t is None:
            raise ValueError(f"Unsupported bridge_duration: {bridge_duration!r}")
        anchor_t = _ANCHOR_LENGTH_MAP.get(anchor_length)
        if anchor_t is None:
            raise ValueError(f"Unsupported anchor_length: {anchor_length!r}")

        v_a, a_a = _resolve_shot_latent(latent_a, archive_a_path, "A")
        v_b, a_b = _resolve_shot_latent(latent_b, archive_b_path, "B")

        bridge_latent, bridge_plan, info = build_bridge_plan_and_latent(
            v_a,
            a_a,
            v_b,
            a_b,
            total_t=total_t,
            anchor_t=anchor_t,
            include_audio=include_audio,
            soft_audio_boundary=soft_audio_boundary,
            soft_video_edge_tokens=soft_video_edge_tokens,
            trim_a_steps_17f=trim_a_steps_17f,
            trim_b_steps_17f=trim_b_steps_17f,
        )
        logger.info("[H3 BidirBridge] %s", info)
        return (bridge_latent, bridge_plan, info)


class MiniMaxH3BidirectionalBridgeSplice:
    """Splice `A_prefix + sampled_bridge + B_suffix` directly in pure H3 latent space (zero VAE round-trip).

    Outputs both the full continuous spliced LATENT (for single-pass Video + Audio VAE decode)
    and the clean bridge-only LATENT (with `noise_mask` stripped) for transition preview.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bridge_plan": ("H3_BRIDGE_PLAN",),
                "sampled_bridge_latent": ("LATENT",),
            },
            "optional": {
                "enforce_locked_anchors": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Restore exact raw A/B anchor tokens onto the bridge head/tail before splicing (eliminates any minor sampler floating-point drift at the seam).",
                    },
                ),
                "audio_crossfade_tokens": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 16,
                        "tooltip": "Cosine crossfade length (in 40 Hz audio tokens, 4 tok = 100 ms) at the two audio splice seams.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("full_spliced_latent", "bridge_only_latent", "splice_info")
    FUNCTION = "splice"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    def splice(
        self,
        bridge_plan: dict[str, Any],
        sampled_bridge_latent: dict[str, Any],
        enforce_locked_anchors: bool = True,
        audio_crossfade_tokens: int = 4,
    ):
        full_spliced_latent, bridge_only_latent, meta = splice_bidirectional_bridge_latent(
            bridge_plan,
            sampled_bridge_latent,
            enforce_locked_anchors=enforce_locked_anchors,
            audio_crossfade_tokens=audio_crossfade_tokens,
        )
        info = meta["info"]
        logger.info("[H3 BidirBridge] %s", info)
        return (full_spliced_latent, bridge_only_latent, info)
