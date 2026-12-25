"""Bidirectional Pure-Latent Shot Bridging for MiniMax H3 (ComfyUI + Tela 2-GPU / Native).

Zero VAE decode/re-encode round trip: directly anchors Shot A's tail raw latents at the start
and Shot B's head raw latents at the end of a phase-aligned H3 bridge latent with dual-end
`noise_mask` locking (`mask=0` -> VISUAL_COND_TIMESTEP=0.999 / AUDIO_COND_TIMESTEP=1.0),
then splices `A_prefix + sampled_bridge + B_suffix` in pure latent space for one-shot decode.

H3 5-token temporal phase invariant:
  FRAME_PER_TOKEN = (1, 4, 4, 4, 4) -> 17 frames per 5 tokens; valid aligned lengths satisfy
  `(T - 2) % 5 == 0` (e.g. 2 tok=5f, 7 tok=22f, 12 tok=39f, 17 tok=56f, 22 tok=73f, 27 tok=90f,
  32 tok=107f, 37 tok=124f). When both `total_t` and `anchor_t` satisfy `(t - 2) % 5 == 0`:
    - `T_a - anchor_t` is a multiple of 5 -> A's tail anchor starts at phase 0 (mod 5).
    - `total_t - anchor_t` is a multiple of 5 -> B's head anchor lands at phase 0 (mod 5).
    - `A[:-anchor_t] + bridge + B[anchor_t:]` preserves exact mod-5 phase across every token!
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger("ComfyUI-Tela-H3-Bridge")

H3_FPS = 24
H3_AUDIO_RATE_HZ = 40
H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

_BRIDGE_LENGTH_MAP = {
    "73f (22 tok, ~3.0s)": 22,
    "56f (17 tok, ~2.3s)": 17,
    "90f (27 tok, ~3.75s)": 27,
    "107f (32 tok, ~4.5s)": 32,
    "124f (37 tok, ~5.2s)": 37,
    "39f (12 tok, ~1.6s)": 12,
}

_ANCHOR_LENGTH_MAP = {
    "22f (7 tok, recommended)": 7,
    "5f (2 tok, compact)": 2,
    "39f (12 tok, long-context)": 12,
}


def h3_tokens_to_frames(tokens: int) -> int:
    """Exact H3 video frame count for `tokens` latent steps."""
    if tokens <= 0:
        return 0
    return sum(H3_FRAME_PER_TOKEN[i % 5] for i in range(tokens))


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


def _load_archive_latent(archive_path: str, *, role: str) -> tuple[torch.Tensor, torch.Tensor | None]:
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

    # Direct cut payload (`video_latent` / `audio_latent`)
    if "video_latent" in data:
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
        return v, a

    raise ValueError(f"Unrecognized H3 archive format in {pt_path}")


def _resolve_shot_latent(
    latent_in: dict[str, Any] | None,
    archive_path: str,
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

        mid_t = total_t - 2 * anchor_t
        if mid_t < 3:
            min_tok = 2 * anchor_t + 3
            # Snap up to next valid (t - 2) % 5 == 0 length
            while (min_tok - 2) % 5 != 0:
                min_tok += 1
            raise ValueError(
                f"Bridge duration {h3_tokens_to_frames(total_t)}f ({total_t} tok) is too short for "
                f"dual {h3_tokens_to_frames(anchor_t)}f ({anchor_t} tok) anchors: "
                f"select at least {h3_tokens_to_frames(min_tok)}f ({min_tok} tok) or switch anchor_length to 22f/5f."
            )

        v_a, a_a = _resolve_shot_latent(latent_a, archive_a_path, "A")
        v_b, a_b = _resolve_shot_latent(latent_b, archive_b_path, "B")

        if v_a.shape[3:] != v_b.shape[3:]:
            raise ValueError(
                f"Spatial resolution mismatch between Shot A {tuple(v_a.shape[3:])} and Shot B {tuple(v_b.shape[3:])} "
                "(both shots must share the same latent H, W)."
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
                f"is shorter than anchor_length ({anchor_t} tok)."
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
        if bridge_plan.get("has_audio") and a_bridge_clean is not None:
            a_pre_a = bridge_plan.get("a_prefix_audio")
            b_suf_a = bridge_plan.get("b_suffix_audio")
            a_anc = bridge_plan.get("a_anchor_audio")
            b_anc = bridge_plan.get("b_anchor_audio")
            cf = max(0, int(audio_crossfade_tokens))

            # Blend A_prefix + a_bridge_clean cleanly without shortening total length
            if a_pre_a is not None and int(a_pre_a.shape[-1]) > 0:
                if a_anc is not None and cf > 0:
                    # Keep A's anchor onset crisp and crossfade into sampled bridge across `cf` tokens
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

            # Enforce exact 40 Hz audio length for full_frames (trim/pad by <=1 rounding token if needed)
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
        logger.info("[H3 BidirBridge] %s", info)
        return (full_spliced_latent, bridge_only_latent, info)
