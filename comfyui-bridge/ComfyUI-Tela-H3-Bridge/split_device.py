"""Heterogeneous Dual-GPU Split Mode helper node for ComfyUI-Tela-H3-Bridge.

Places Qwen3-VL (CLIP) and Video/Audio VAEs onto the secondary ("aux") GPU while
`TelaH3RemoteModelLoader` keeps MiniMax H3 DiT permanently resident on the primary
("dit") GPU — zero VRAM tug-of-war on mixed pairs such as RTX 4090 + RTX 3060 12GB,
RTX 5090 + RTX 3090, or RTX 3090 + RTX 2080 Ti.

Follows ComfyUI's native `nodes_multigpu.py` contract (`deepclone_multigpu` +
`register_load_device` on DynamicVRAM `CoreModelPatcher`, with safe fallback for
non-dynamic `ModelPatcher` and automatic pass-through on single-GPU systems).
"""

from __future__ import annotations

import logging
from typing import Any

import torch

import comfy.model_management

from . import tela_bridge as tb

logger = logging.getLogger("ComfyUI-Tela-H3-Bridge")


def _remember_base_devices(patcher) -> None:
    model = getattr(patcher, "model", None)
    if model is not None and not hasattr(model, "_tela_split_base_load_device"):
        model._tela_split_base_load_device = patcher.load_device
        model._tela_split_base_offload_device = patcher.offload_device


def _propagate_base_devices(src_model, dst_model) -> None:
    if src_model is None or dst_model is None:
        return
    if hasattr(src_model, "_tela_split_base_load_device") and not hasattr(dst_model, "_tela_split_base_load_device"):
        dst_model._tela_split_base_load_device = src_model._tela_split_base_load_device
        dst_model._tela_split_base_offload_device = src_model._tela_split_base_offload_device


def _is_dynamic_patcher(patcher) -> bool:
    fn = getattr(patcher, "is_dynamic", None)
    return bool(callable(fn) and fn())


def _retarget_patcher(patcher, target_load: torch.device, target_offload: torch.device):
    """Safely retarget a ComfyUI ModelPatcher / CoreModelPatcher onto `target_load`."""
    if getattr(patcher, "load_device", None) == target_load:
        patcher.offload_device = target_offload
        if hasattr(patcher, "register_load_device"):
            patcher.register_load_device(patcher.load_device)
        return patcher

    src_model = getattr(patcher, "model", None)
    # ComfyUI v0.49+ official multi-GPU path (DynamicVRAM safe)
    if hasattr(patcher, "deepclone_multigpu") and getattr(patcher, "cached_patcher_init", None) is not None:
        patcher = patcher.deepclone_multigpu(new_load_device=target_load)
        patcher.offload_device = target_offload
        _propagate_base_devices(src_model, getattr(patcher, "model", None))
        if hasattr(patcher, "register_load_device"):
            patcher.register_load_device(patcher.load_device)
        return patcher

    # Fallback path for older ComfyUI or loaders without cached_patcher_init
    if _is_dynamic_patcher(patcher):
        if hasattr(patcher, "detach"):
            patcher.detach(unpatch_all=False)
        patcher.load_device = target_load
        patcher.offload_device = target_offload
        if hasattr(patcher, "register_load_device"):
            patcher.register_load_device(target_load)
        return patcher

    if hasattr(patcher, "detach"):
        patcher.detach(unpatch_all=False)
    patcher.load_device = target_load
    patcher.offload_device = target_offload
    return patcher


def _apply_device_to_patcher(patcher, target_dev: torch.device | None, offload_override: torch.device | None = None):
    _remember_base_devices(patcher)
    model = getattr(patcher, "model", None)
    base_load = getattr(model, "_tela_split_base_load_device", patcher.load_device)
    base_offload = offload_override if offload_override is not None else getattr(
        model, "_tela_split_base_offload_device", patcher.offload_device
    )

    if target_dev is None:
        return _retarget_patcher(patcher, base_load, base_offload)

    if target_dev.type == "cpu":
        if _is_dynamic_patcher(patcher):
            patcher = patcher.clone(disable_dynamic=True)
        elif hasattr(patcher, "detach"):
            patcher.detach(unpatch_all=False)
        patcher.load_device = target_dev
        patcher.offload_device = target_dev
        return patcher

    return _retarget_patcher(patcher, target_dev, base_offload)


def _bind_clip(clip, target_dev: torch.device | None):
    if clip is None:
        return None
    cloned = clip.clone()
    try:
        cloned.patcher = _apply_device_to_patcher(cloned.patcher, target_dev)
        if hasattr(cloned.patcher, "model"):
            cloned.cond_stage_model = cloned.patcher.model
    except Exception as exc:
        logger.warning("[TelaSplit] Could not retarget CLIP to %s, passing through unchanged: %s", target_dev, exc)
    return cloned


def _bind_vae(vae, target_dev: torch.device | None):
    if vae is None:
        return None
    if target_dev is not None and target_dev.type == "cpu":
        logger.info("[TelaSplit] CPU is skipped for VAE (keeping default GPU device for fast decoding).")
        return vae.clone() if hasattr(vae, "clone") else vae
    cloned = vae.clone()
    try:
        offload_fn = getattr(comfy.model_management, "vae_offload_device", None)
        offload_dev = offload_fn() if callable(offload_fn) else getattr(cloned.patcher, "offload_device", torch.device("cpu"))
        cloned.patcher = _apply_device_to_patcher(cloned.patcher, target_dev, offload_override=offload_dev)
        if hasattr(cloned.patcher, "model"):
            cloned.first_stage_model = cloned.patcher.model
        cloned.device = cloned.patcher.load_device
        # Keep dtype compatible with target aux GPU (e.g. older Turing/Pascal aux card)
        vae_dtype_fn = getattr(comfy.model_management, "vae_dtype", None)
        working_dtypes = getattr(cloned, "working_dtypes", None)
        if callable(vae_dtype_fn) and working_dtypes is not None:
            cloned.vae_dtype = vae_dtype_fn(cloned.device, working_dtypes)
    except Exception as exc:
        logger.warning("[TelaSplit] Could not retarget VAE to %s, passing through unchanged: %s", target_dev, exc)
    return cloned


def _resolve_aux_device(aux_device: str) -> tuple[torch.device | None, str]:
    """Resolve user selection to a concrete torch.device (or None for passthrough/default)."""
    gpu_count = 0
    if torch.cuda.is_available():
        try:
            gpu_count = int(torch.cuda.device_count())
        except Exception:
            gpu_count = 0

    if aux_device == "default":
        return None, "default"
    if aux_device == "cpu (clip only)":
        return torch.device("cpu"), "cpu (clip only; VAE unchanged)"

    if aux_device == "auto (split aux)":
        if gpu_count < 2:
            logger.info("[TelaSplit] Single-GPU system detected; passing CLIP/VAE through unchanged.")
            return None, "single-gpu passthrough"
        plan = tb.get_active_split_plan()
        if plan is None:
            plan = tb._select_split_plan(log=False)
        if plan is None:
            return None, "default"
        dit_idx, aux_idx = plan
        if 0 <= aux_idx < gpu_count:
            try:
                name = torch.cuda.get_device_properties(aux_idx).name
            except Exception:
                name = f"GPU{aux_idx}"
            return torch.device(f"cuda:{aux_idx}"), f"cuda:{aux_idx} ({name}, dit=cuda:{dit_idx})"
        return None, "default"

    if aux_device.startswith("gpu:") or aux_device.startswith("cuda:"):
        idx_str = aux_device.split(":", 1)[1].strip()
        if idx_str.isdigit():
            idx = int(idx_str)
            if 0 <= idx < gpu_count:
                try:
                    name = torch.cuda.get_device_properties(idx).name
                except Exception:
                    name = f"GPU{idx}"
                return torch.device(f"cuda:{idx}"), f"cuda:{idx} ({name})"
            logger.info(
                "[TelaSplit] Requested aux_device=%r not available (gpu_count=%d); passing CLIP/VAE through unchanged.",
                aux_device,
                gpu_count,
            )
            return None, f"passthrough ({aux_device} unavailable)"

    return None, "default"


class TelaH3SplitDeviceBind:
    """Bind Qwen3-VL (CLIP) and Video/Audio VAEs to the secondary GPU for Heterogeneous Split Mode.

    - Place between `CLIPLoader` / `VAELoader` and downstream Director Planner/Sampler nodes.
    - When `aux_device = auto (split aux)`, automatically routes CLIP & VAEs to the non-DiT GPU
      selected by `TelaH3RemoteModelLoader` (e.g., RTX 3060 12GB while RTX 4090 runs Tela DiT).
    - Safe on single-GPU machines: automatically passes CLIP/VAEs through unchanged with zero errors.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aux_device": (
                    ["auto (split aux)", "gpu:1", "gpu:0", "default", "cpu (clip only)"],
                    {
                        "default": "auto (split aux)",
                        "tooltip": "Target device for Qwen3-VL (CLIP) and Video/Audio VAEs. 'auto (split aux)' picks the secondary GPU automatically and passes through safely on 1-GPU systems.",
                    },
                ),
            },
            "optional": {
                "clip": ("CLIP",),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
                "backend_info": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional link from TelaH3RemoteModelLoader.active_backend to guarantee split GPU selection runs first.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("CLIP", "VAE", "VAE", "STRING")
    RETURN_NAMES = ("clip", "video_vae", "audio_vae", "aux_device_info")
    FUNCTION = "bind"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    def bind(
        self,
        aux_device: str = "auto (split aux)",
        clip: Any = None,
        video_vae: Any = None,
        audio_vae: Any = None,
        backend_info: str | None = None,
    ):
        del backend_info
        target_dev, desc = _resolve_aux_device(aux_device)
        if target_dev is None and aux_device != "default":
            return (clip, video_vae, audio_vae, desc)

        out_clip = _bind_clip(clip, target_dev)
        out_vvae = _bind_vae(video_vae, target_dev)
        out_avae = _bind_vae(audio_vae, target_dev)

        bound_parts = []
        if out_clip is not None:
            bound_parts.append(f"CLIP->{getattr(out_clip.patcher, 'load_device', '?')}")
        if out_vvae is not None:
            bound_parts.append(f"VideoVAE->{getattr(out_vvae, 'device', '?')}")
        if out_avae is not None:
            bound_parts.append(f"AudioVAE->{getattr(out_avae, 'device', '?')}")
        summary = f"{desc} [{', '.join(bound_parts)}]" if bound_parts else desc
        logger.info("[TelaSplit] Bound auxiliary models: %s", summary)
        return (out_clip, out_vvae, out_avae, summary)
