"""Heterogeneous Dual-GPU Split Mode helper node for ComfyUI-Tela-H3-Bridge.

Places Qwen3-VL (CLIP) and Video/Audio VAEs onto the secondary ("aux") GPU ONLY when
`TelaH3RemoteModelLoader` emits an active Split Mode `TELA_DEVICE_PLAN` (or when the user
explicitly picks a concrete GPU / CPU override). Under Single-GPU, 2-GPU TP, Native, or
unconnected plans, `auto (split aux)` passes CLIP and VAEs through untouched with zero
global state and zero unintended secondary-GPU VRAM pressure.

Follows ComfyUI's native `nodes_multigpu.py` contract (`deepclone_multigpu` +
`register_load_device` on DynamicVRAM `CoreModelPatcher`, with safe fallback for
non-dynamic `ModelPatcher` and automatic pass-through on single-GPU systems).
"""

from __future__ import annotations

import logging
import re
from typing import Any

import torch

import comfy.model_management

logger = logging.getLogger("ComfyUI-Tela-H3-Bridge")

_SPLIT_LABEL_RE = re.compile(r"SPLIT\(dit=GPU(\d+),aux=GPU(\d+)")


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


def _plan_from_inputs(device_plan: dict[str, Any] | None, backend_info: str | None) -> dict[str, Any] | None:
    if isinstance(device_plan, dict) and "mode" in device_plan:
        return device_plan
    if isinstance(backend_info, str) and backend_info.strip():
        m = _SPLIT_LABEL_RE.search(backend_info)
        if m:
            return {"mode": "split", "dit_gpu": int(m.group(1)), "aux_gpu": int(m.group(2))}
        low = backend_info.lower()
        if low.startswith("native"):
            return {"mode": "native", "dit_gpu": None, "aux_gpu": None}
        if "tp=2" in low:
            return {"mode": "tp", "dit_gpu": 0, "aux_gpu": None}
        if "tp=1" in low:
            return {"mode": "single", "dit_gpu": 0, "aux_gpu": None}
    return None


def _resolve_aux_device(
    aux_device: str,
    device_plan: dict[str, Any] | None = None,
    backend_info: str | None = None,
) -> tuple[torch.device | None, str, bool]:
    """Resolve user selection to `(target_device, description, should_apply)`.

    `should_apply=False` means strict passthrough (do not clone/retarget CLIP or VAEs).
    """
    gpu_count = 0
    if torch.cuda.is_available():
        try:
            gpu_count = int(torch.cuda.device_count())
        except Exception:
            gpu_count = 0

    if aux_device == "default":
        return None, "default", True
    if aux_device == "cpu (clip only)":
        return torch.device("cpu"), "cpu (clip only; VAE unchanged)", True

    if aux_device == "auto (split aux)":
        if gpu_count < 2:
            logger.info("[TelaSplit] Single-GPU system detected; passing CLIP/VAE through unchanged.")
            return None, "passthrough (single-gpu)", False

        plan = _plan_from_inputs(device_plan, backend_info)
        if plan is None:
            logger.warning(
                "[TelaSplit] aux_device='auto (split aux)' received no TELA_DEVICE_PLAN "
                "(wire TelaH3RemoteModelLoader.device_plan); passing CLIP/VAE through unchanged."
            )
            return None, "passthrough (no device_plan wired)", False

        mode = str(plan.get("mode") or "").lower()
        if mode != "split":
            logger.info(
                "[TelaSplit] Active backend mode=%r (not 'split'); passing CLIP/VAE through unchanged.",
                mode or "unknown",
            )
            return None, f"passthrough (backend mode={mode or 'unknown'})", False

        aux_idx = plan.get("aux_gpu")
        dit_idx = plan.get("dit_gpu")
        if aux_idx is None or not isinstance(aux_idx, int) or not (0 <= aux_idx < gpu_count):
            logger.warning(
                "[TelaSplit] Split plan aux_gpu=%r is unavailable (gpu_count=%d); passing through unchanged.",
                aux_idx,
                gpu_count,
            )
            return None, f"passthrough (aux_gpu={aux_idx} unavailable)", False
        if dit_idx is not None and aux_idx == dit_idx:
            logger.info("[TelaSplit] Split plan aux_gpu == dit_gpu (%d); passing through unchanged.", aux_idx)
            return None, f"passthrough (aux_gpu==dit_gpu={aux_idx})", False

        try:
            name = torch.cuda.get_device_properties(aux_idx).name
        except Exception:
            name = f"GPU{aux_idx}"
        return torch.device(f"cuda:{aux_idx}"), f"cuda:{aux_idx} ({name}, dit=cuda:{dit_idx})", True

    if aux_device.startswith("gpu:") or aux_device.startswith("cuda:"):
        idx_str = aux_device.split(":", 1)[1].strip()
        if idx_str.isdigit():
            idx = int(idx_str)
            if 0 <= idx < gpu_count:
                try:
                    name = torch.cuda.get_device_properties(idx).name
                except Exception:
                    name = f"GPU{idx}"
                return torch.device(f"cuda:{idx}"), f"cuda:{idx} ({name})", True
            logger.info(
                "[TelaSplit] Requested aux_device=%r not available (gpu_count=%d); passing CLIP/VAE through unchanged.",
                aux_device,
                gpu_count,
            )
            return None, f"passthrough ({aux_device} unavailable)", False

    return None, "passthrough", False


class TelaH3SplitDeviceBind:
    """Bind Qwen3-VL (CLIP) and Video/Audio VAEs to the secondary GPU for Heterogeneous Split Mode.

    - Place between `CLIPLoader` / `VAELoader` and downstream Director Planner/Sampler nodes,
      and wire `TelaH3RemoteModelLoader.device_plan` -> `device_plan`.
    - Under `aux_device = auto (split aux)`:
      * Active Split Mode -> routes CLIP & Video/Audio VAEs to `aux_gpu` (e.g. RTX 3060 12GB while RTX 4090 runs DiT).
      * Single-GPU / 2-GPU TP / Native / unconnected plan -> passes CLIP & VAEs through unchanged with zero overhead.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aux_device": (
                    ["auto (split aux)", "gpu:1", "gpu:0", "default", "cpu (clip only)"],
                    {
                        "default": "auto (split aux)",
                        "tooltip": (
                            "Target device for Qwen3-VL (CLIP) and Video/Audio VAEs. "
                            "'auto (split aux)' follows TelaH3RemoteModelLoader.device_plan: binds to aux_gpu only in Split Mode, "
                            "and passes through unchanged under Single-GPU, 2-GPU TP, or Native."
                        ),
                    },
                ),
            },
            "optional": {
                "clip": ("CLIP",),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
                "device_plan": (
                    "TELA_DEVICE_PLAN",
                    {
                        "tooltip": "Wire from TelaH3RemoteModelLoader.device_plan so this workflow uses its own isolated Split/TP/Single plan (zero global state).",
                    },
                ),
                "backend_info": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional fallback link from TelaH3RemoteModelLoader.active_backend if device_plan is not wired.",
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
        device_plan: dict[str, Any] | None = None,
        backend_info: str | None = None,
    ):
        def _revoke_split_isolation(reason: str) -> None:
            if isinstance(device_plan, dict):
                fn = device_plan.get("_set_split_isolation")
                if callable(fn):
                    fn(False)
                elif "split_isolated" in device_plan:
                    device_plan["split_isolated"] = False
            logger.warning(
                "[TelaSplit] Revoking Split VRAM isolation (%s); keeping safe /free guard active.",
                reason,
            )

        target_dev, desc, should_apply = _resolve_aux_device(
            aux_device, device_plan=device_plan, backend_info=backend_info
        )
        if not should_apply:
            if isinstance(device_plan, dict) and device_plan.get("split_isolated"):
                _revoke_split_isolation(desc)
            return (clip, video_vae, audio_vae, desc)

        out_clip = _bind_clip(clip, target_dev)
        out_vvae = _bind_vae(video_vae, target_dev)
        out_avae = _bind_vae(audio_vae, target_dev)

        # Verify actual post-bind device placement; if any retarget failed or landed on DiT GPU / CPU-only,
        # immediately revoke the upstream Loader's Split isolation flag so safe /free runs before OOM!
        bind_failed: list[str] = []
        dit_gpu = device_plan.get("dit_gpu") if isinstance(device_plan, dict) else None
        dit_str = f"cuda:{dit_gpu}" if isinstance(dit_gpu, int) else None
        if target_dev is None or getattr(target_dev, "type", "") == "cpu":
            if isinstance(device_plan, dict) and device_plan.get("split_isolated"):
                _revoke_split_isolation(f"aux_device={aux_device} does not isolate VAEs from DiT GPU")
        else:
            target_str = str(target_dev)
            if out_clip is not None:
                c_dev = str(getattr(getattr(out_clip, "patcher", None), "load_device", ""))
                if c_dev != target_str or (dit_str is not None and c_dev == dit_str):
                    bind_failed.append(f"CLIP={c_dev}")
            if out_vvae is not None:
                vv_dev = str(getattr(out_vvae, "device", ""))
                vv_pdev = str(getattr(getattr(out_vvae, "patcher", None), "load_device", vv_dev))
                if vv_dev != target_str or vv_pdev != target_str or (dit_str is not None and vv_dev == dit_str):
                    bind_failed.append(f"VideoVAE={vv_dev}")
            if out_avae is not None:
                av_dev = str(getattr(out_avae, "device", ""))
                av_pdev = str(getattr(getattr(out_avae, "patcher", None), "load_device", av_dev))
                if av_dev != target_str or av_pdev != target_str or (dit_str is not None and av_dev == dit_str):
                    bind_failed.append(f"AudioVAE={av_dev}")
            if bind_failed:
                _revoke_split_isolation(f"retarget to {target_str} incomplete ({', '.join(bind_failed)})")

        bound_parts = []
        if out_clip is not None:
            bound_parts.append(f"CLIP->{getattr(out_clip.patcher, 'load_device', '?')}")
        if out_vvae is not None:
            bound_parts.append(f"VideoVAE->{getattr(out_vvae, 'device', '?')}")
        if out_avae is not None:
            bound_parts.append(f"AudioVAE->{getattr(out_avae, 'device', '?')}")
        summary = f"{desc} [{', '.join(bound_parts)}]" if bound_parts else desc
        if bind_failed:
            summary += " [RETARGET FAILED -> safe /free active]"
        logger.info("[TelaSplit] Bound auxiliary models: %s", summary)
        return (out_clip, out_vvae, out_avae, summary)
