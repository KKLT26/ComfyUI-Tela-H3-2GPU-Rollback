"""Zero-VRAM MiniMax H3 DiT bridge to persistent `tela serve` (1-GPU & 2-GPU Zero-NCCL TP)."""

from __future__ import annotations

import atexit
import copy
import ctypes
import gc
import http.client
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load as st_load_bytes
from safetensors.torch import save as st_save_bytes

import comfy.ldm.common_dit
import comfy.ldm.minimax.model as h3_model
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.patcher_extension
import comfy.supported_models
import folder_paths

logger = logging.getLogger("ComfyUI-Tela-H3-Bridge")

_SEG_KIND_ID = {
    "text": 0,
    "cond": 1,
    "cond_audio": 2,
    "ref_img": 3,
    "ref_audio": 4,
    "audio": 5,
    "video": 6,
}

_ACTIVE_CLIENTS_LOCK = threading.Lock()
_ACTIVE_CLIENTS: dict[str, "TelaClient"] = {}
_ORIG_FREE_MEMORY = None
_FREE_MEMORY_HOOK_INSTALLED = False
_WIN_REQUIRED_DLLS = (
    "cublasLt64_13.dll",
    "MSVCP140.dll",
    "MSVCP140_ATOMIC_WAIT.dll",
    "VCRUNTIME140.dll",
    "VCRUNTIME140_1.dll",
)
_DLL_WARNED_KEYS: set[tuple[str, tuple[str, ...]]] = set()
_TELA_SUPPORTED_SM = {(7, 5), (8, 6), (8, 9), (12, 0)}
_SM_PERF_WEIGHT = {(12, 0): 3.0, (8, 9): 2.2, (8, 6): 1.6, (7, 5): 1.0}


class TelaClient:
    """Persistent HTTP keep-alive client for one `tela serve` instance."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 600.0,
        auto_free_vram: bool = True,
        initial_resident: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid tela_url: {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.auto_free_vram = bool(auto_free_vram)
        self._last_auto_free_vram = bool(auto_free_vram)
        self.is_resident = bool(initial_resident)
        self.gpu_indices: set[int] = {0}
        self.is_split_isolated: bool = False
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _get_conn(self, timeout_s: float | None = None) -> http.client.HTTPConnection:
        eff_timeout = float(self.timeout_s if timeout_s is None else timeout_s)
        if self._conn is None:
            if self.scheme == "https":
                self._conn = http.client.HTTPSConnection(self.host, self.port, timeout=eff_timeout)
            else:
                self._conn = http.client.HTTPConnection(self.host, self.port, timeout=eff_timeout)
        else:
            self._conn.timeout = eff_timeout
            sock = getattr(self._conn, "sock", None)
            if sock is not None:
                try:
                    sock.settimeout(eff_timeout)
                except Exception:
                    pass
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> tuple[int, bytes]:
        full_path = f"{self.base_path}{path}"
        hdrs = {"Connection": "keep-alive"}
        if headers:
            hdrs.update(headers)
        last_err: Exception | None = None
        for attempt in range(2):
            conn = self._get_conn(timeout_s=timeout_s)
            try:
                conn.request(method, full_path, body=body, headers=hdrs)
                resp = conn.getresponse()
                data = resp.read()
                return resp.status, data
            except (http.client.HTTPException, OSError) as exc:
                last_err = exc
                self._reset_conn()
                if attempt == 0:
                    continue
        raise RuntimeError(f"tela serve ({self.base_url}{path}) connection failed: {last_err}") from last_err

    def _request_raw(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> tuple[int, bytearray]:
        full_path = f"{self.base_path}{path}"
        hdrs = {"Connection": "keep-alive"}
        if headers:
            hdrs.update(headers)
        last_err: Exception | None = None
        for attempt in range(2):
            conn = self._get_conn(timeout_s=timeout_s)
            try:
                conn.request(method, full_path, body=body, headers=hdrs)
                resp = conn.getresponse()
                cl_raw = resp.getheader("Content-Length")
                if cl_raw is not None:
                    cl_s = cl_raw.strip()
                    if not cl_s.isascii() or not cl_s.isdecimal():
                        self._reset_conn()
                        raise http.client.HTTPException(f"invalid Content-Length header: {cl_raw!r}")
                    total = int(cl_s)
                    buf = bytearray(total)
                    pos = 0
                    mv = memoryview(buf)
                    try:
                        while pos < total:
                            n = resp.readinto(mv[pos:])
                            if not n:
                                break
                            pos += n
                    finally:
                        mv.release()
                    if pos != total:
                        self._reset_conn()
                        raise http.client.IncompleteRead(bytes(buf[: min(pos, 64)]), total - pos)
                    return resp.status, buf
                return resp.status, bytearray(resp.read())
            except (http.client.HTTPException, OSError) as exc:
                last_err = exc
                self._reset_conn()
                if attempt == 0:
                    continue
        raise RuntimeError(f"tela serve ({self.base_url}{path}) connection failed: {last_err}") from last_err

    def health(self, timeout_s: float | None = None) -> dict[str, Any]:
        with self._lock:
            status, data = self._request("GET", "/health", timeout_s=timeout_s)
        if status != 200:
            raise RuntimeError(f"tela serve /health returned HTTP {status}: {data[:256]!r}")
        return json.loads(data.decode("utf-8"))

    def free_vram(self, timeout_s: float | None = None) -> bool:
        with self._lock:
            try:
                status, data = self._request("POST", "/free", body=b"", timeout_s=timeout_s)
            except Exception as exc:
                logger.warning("[TelaBridge] POST /free to %s failed: %s", self.base_url, exc)
                return False
            if status == 200:
                self.is_resident = False
                try:
                    info = json.loads(data.decode("utf-8"))
                    logger.info(
                        "[TelaBridge] Parked tela serve VRAM (%s): free=%s MiB / total=%s MiB",
                        self.base_url,
                        info.get("vram_free_mb"),
                        info.get("vram_total_mb"),
                    )
                except Exception:
                    logger.info("[TelaBridge] Parked tela serve VRAM (%s)", self.base_url)
                return True
            logger.warning("[TelaBridge] POST /free returned HTTP %d: %s", status, data[:256])
            return False

    def eval_step(self, req_bytes: bytes, timeout_s: float | None = None, auto_free_vram: bool | None = None) -> bytes:
        with self._lock:
            if auto_free_vram is not None:
                self._last_auto_free_vram = bool(auto_free_vram)
            status, data = self._request(
                "POST",
                "/v1/h3/eval",
                body=req_bytes,
                headers={"Content-Type": "application/octet-stream"},
                timeout_s=timeout_s,
            )
            if status != 200:
                msg = data.decode("utf-8", errors="replace")[:512]
                raise RuntimeError(f"tela serve /v1/h3/eval HTTP {status}: {msg}")
            self.is_resident = True
            return data

    def vae_decode(self, req_bytes: bytes, timeout_s: float | None = None) -> bytes:
        with self._lock:
            status, data = self._request(
                "POST",
                "/v1/h3/vae_decode",
                body=req_bytes,
                headers={"Content-Type": "application/octet-stream"},
                timeout_s=timeout_s,
            )
            if status != 200:
                msg = data.decode("utf-8", errors="replace")[:512]
                raise RuntimeError(f"tela serve /v1/h3/vae_decode HTTP {status}: {msg}")
            return data

    def vae_decode_raw(self, req_bytes: bytes, timeout_s: float | None = None) -> bytearray:
        """Read /v1/h3/vae_decode response into one pre-allocated bytearray to reduce copies."""
        with self._lock:
            status, data = self._request_raw(
                "POST",
                "/v1/h3/vae_decode",
                body=req_bytes,
                headers={"Content-Type": "application/octet-stream"},
                timeout_s=timeout_s,
            )
            if status != 200:
                msg = bytes(data[:512]).decode("utf-8", errors="replace")
                raise RuntimeError(f"tela serve /v1/h3/vae_decode HTTP {status}: {msg}")
            return data


def _register_client(client: TelaClient, *, update_policy: bool = True) -> Any:
    """Share HTTP transport & server residency by URL while isolating per-loader policies.

    Shared per-URL state: HTTP keep-alive connection, `is_resident`, `free_vram()`, `eval_step()`.
    Per-loader isolated state: `is_split_isolated`, `timeout_s`, `auto_free_vram`, `gpu_indices`
    (so concurrent/cached workflows targeting the same URL never overwrite each other's isolation/timeout policy).
    """
    with _ACTIVE_CLIENTS_LOCK:
        shared = _ACTIVE_CLIENTS.get(client.base_url)
        if shared is None:
            shared = client
            shared._last_auto_free_vram = bool(getattr(client, "auto_free_vram", True))
            _ACTIVE_CLIENTS[client.base_url] = shared
        elif update_policy:
            shared._last_auto_free_vram = bool(getattr(client, "auto_free_vram", True))
            if getattr(client, "is_resident", False):
                shared.is_resident = True
    _install_free_memory_hook()

    class _PerLoaderTelaClient:
        def __init__(self, backend_client, timeout_s: float, auto_free_vram: bool):
            self._shared = backend_client
            self.base_url = backend_client.base_url
            self.timeout_s = float(timeout_s)
            self.auto_free_vram = bool(auto_free_vram)
            self.is_split_isolated: bool = False
            self._local_gpu_indices: set[int] | None = None

        @property
        def is_resident(self) -> bool:
            return bool(getattr(self._shared, "is_resident", True))

        @is_resident.setter
        def is_resident(self, val: bool) -> None:
            self._shared.is_resident = bool(val)

        @property
        def gpu_indices(self) -> set[int]:
            if self._local_gpu_indices is not None:
                return self._local_gpu_indices
            return getattr(self._shared, "gpu_indices", {0})

        @gpu_indices.setter
        def gpu_indices(self, val: set[int]) -> None:
            vals = set(val)
            self._local_gpu_indices = vals
            self._shared.gpu_indices = vals

        def health(self) -> dict[str, Any]:
            try:
                return self._shared.health(timeout_s=self.timeout_s)
            except TypeError:
                return self._shared.health()

        def free_vram(self) -> bool:
            try:
                return self._shared.free_vram(timeout_s=self.timeout_s)
            except TypeError:
                return self._shared.free_vram()

        def eval_step(self, req_bytes: bytes) -> bytes:
            try:
                return self._shared.eval_step(
                    req_bytes,
                    timeout_s=self.timeout_s,
                    auto_free_vram=self.auto_free_vram,
                )
            except TypeError:
                return self._shared.eval_step(req_bytes)

        def vae_decode(self, req_bytes: bytes) -> bytes:
            try:
                return self._shared.vae_decode(req_bytes, timeout_s=self.timeout_s)
            except TypeError:
                return self._shared.vae_decode(req_bytes)

        def vae_decode_raw(self, req_bytes: bytes) -> bytearray | bytes:
            fn = getattr(self._shared, "vae_decode_raw", None)
            if fn is not None:
                try:
                    return fn(req_bytes, timeout_s=self.timeout_s)
                except TypeError:
                    return fn(req_bytes)
            return self.vae_decode(req_bytes)

    return _PerLoaderTelaClient(
        shared,
        timeout_s=getattr(client, "timeout_s", 600.0),
        auto_free_vram=getattr(client, "auto_free_vram", True),
    )


def _install_free_memory_hook() -> None:
    global _ORIG_FREE_MEMORY, _FREE_MEMORY_HOOK_INSTALLED
    if _FREE_MEMORY_HOOK_INSTALLED:
        return
    _ORIG_FREE_MEMORY = comfy.model_management.free_memory

    # 4 GiB CUDA headroom floor prevents dynamic-VRAM thrashing on single-GPU while
    # allowing Dual-GPU TP (~10.5 GiB free on GPU 0) to stay resident without parking.
    _MIN_NON_TELA_FREE_BYTES = 4 * (1024 ** 3)

    def _wrapped_free_memory(
        memory_required,
        device,
        keep_loaded=[],
        for_dynamic=False,
        pins_required=0,
        ram_required=0,
    ):
        unloaded = _ORIG_FREE_MEMORY(
            memory_required,
            device,
            keep_loaded=keep_loaded,
            for_dynamic=for_dynamic,
            pins_required=pins_required,
            ram_required=ram_required,
        )
        if device is not None and getattr(device, "type", None) == "cuda":
            keep_models = {getattr(m, "model", m) for m in (keep_loaded or [])}
            keep_tela = any(isinstance(m, TelaRemoteModelPatcher) for m in keep_models)
            if not keep_tela:
                req_idx = device.index
                if req_idx is None:
                    try:
                        req_idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
                    except Exception:
                        req_idx = 0
                try:
                    real_free = torch.cuda.mem_get_info(device)[0]
                except Exception:
                    real_free = comfy.model_management.get_free_memory(device)
                target = max(int(memory_required), _MIN_NON_TELA_FREE_BYTES)
                if real_free < target:
                    with _ACTIVE_CLIENTS_LOCK:
                        clients = list(_ACTIVE_CLIENTS.values())
                    for cli in clients:
                        if getattr(cli, "_last_auto_free_vram", cli.auto_free_vram) and cli.is_resident and (req_idx in cli.gpu_indices):
                            logger.info(
                                "[TelaBridge] VRAM hook requesting /free on cuda:%d (req=%.0f MiB, real_free=%.0f MiB, target=%.0f MiB, for_dynamic=%s)",
                                req_idx,
                                float(memory_required) / (1024.0 ** 2),
                                float(real_free) / (1024.0 ** 2),
                                float(target) / (1024.0 ** 2),
                                bool(for_dynamic),
                            )
                            cli.free_vram()
                            comfy.model_management.soft_empty_cache()
                            try:
                                if torch.cuda.mem_get_info(device)[0] >= target:
                                    break
                            except Exception:
                                break
        return unloaded

    comfy.model_management.free_memory = _wrapped_free_memory
    _FREE_MEMORY_HOOK_INSTALLED = True


def _build_segments_table(
    layout: h3_model.PackedLayout,
    payload: dict[str, Any],
    latent_t: int,
    lat_h: int,
    lat_w: int,
) -> torch.Tensor:
    kf_video_shapes: list[tuple[int, int, int]] = []
    for kf in payload.get("keyframes") or ():
        vlat = kf.get("latent")
        if vlat is not None:
            kf_video_shapes.append((int(vlat.shape[2]), lat_h // 2, lat_w // 2))

    ref_img_shapes: list[tuple[int, int, int]] = []
    for blk in payload.get("refs") or ():
        kind = blk.get("kind")
        if kind == "image":
            ref_img_shapes.append((1, int(blk["latent_h"]) // 2, int(blk["latent_w"]) // 2))
        elif kind in ("video", "video_audio"):
            ref_img_shapes.append((int(blk["latent_t"]), int(blk["latent_h"]) // 2, int(blk["latent_w"]) // 2))

    kf_idx = 0
    ref_idx = 0
    rows: list[list[int]] = []
    for begin, end, kind in layout.segments:
        kind_id = _SEG_KIND_ID[kind]
        n = int(end - begin)
        if kind == "cond":
            if kf_idx >= len(kf_video_shapes):
                raise RuntimeError("TelaBridge: PackedLayout cond segments out of sync with keyframes")
            t, h, w = kf_video_shapes[kf_idx]
            kf_idx += 1
        elif kind == "ref_img":
            if ref_idx >= len(ref_img_shapes):
                raise RuntimeError("TelaBridge: PackedLayout ref_img segments out of sync with refs")
            t, h, w = ref_img_shapes[ref_idx]
            ref_idx += 1
        elif kind == "video":
            t, h, w = int(latent_t), int(lat_h // 2), int(lat_w // 2)
        else:
            t, h, w = 0, 0, 0
        if kind in ("cond", "ref_img", "video") and t * h * w != n:
            raise RuntimeError(f"TelaBridge: segment '{kind}' grid {t}x{h}x{w}={t * h * w} != {n} rows")
        rows.append([int(begin), int(end), kind_id, t, h, w])
    return torch.tensor(rows, dtype=torch.int32)


def _cond_video_rows_cpu(payload: dict[str, Any], patch_size=(1, 2, 2)) -> torch.Tensor | None:
    latents = payload.get("cond_video_latents") or []
    if not latents:
        return None
    aug = float(payload.get("visual_cond_noise_aug", h3_model.VISUAL_COND_TIMESTEP))
    seed = int(payload.get("seed", 0))
    rows = []
    for z in latents:
        r = h3_model.patchify_video(z.detach().to(device="cpu", dtype=torch.float32), patch_size)
        if aug < 1.0:
            gen = torch.Generator("cpu").manual_seed(seed)
            noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
            r = aug * r + (1.0 - aug) * noise
        rows.append(r)
    return torch.cat(rows, dim=0).contiguous()


def _cond_audio_rows_cpu(payload: dict[str, Any]) -> torch.Tensor | None:
    latents = payload.get("cond_audio_latents") or []
    if not latents:
        return None
    aug = float(payload.get("audio_cond_noise_aug", h3_model.AUDIO_COND_TIMESTEP))
    seed = int(payload.get("seed", 0)) + 1
    rows = []
    for z in latents:
        r = h3_model.pack_audio(z.detach().to(device="cpu", dtype=torch.float32))
        if aug < 1.0:
            gen = torch.Generator("cpu").manual_seed(seed)
            noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
            r = aug * r + (1.0 - aug) * noise
        rows.append(r)
    return torch.cat(rows, dim=0).contiguous()


class TelaRemoteMiniMaxH3Model(nn.Module):
    """Zero-VRAM MiniMax H3 diffusion_model delegating _forward to `tela serve`."""

    def __init__(
        self,
        hidden_size: int = 5376,
        latents_dim: int = 24,
        audio_latents_dim: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        sigma_shift_video: float = 12.0,
        sigma_shift_audio: float = 3.0,
        dtype: torch.dtype | None = torch.bfloat16,
        device: Any = None,
        operations: Any = None,
        **kwargs: Any,
    ):
        super().__init__()
        self.dtype = dtype if dtype is not None else torch.bfloat16
        self.hidden_size = hidden_size
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.text_dim = text_dim
        self.sigma_shift_video = float(sigma_shift_video)
        self.sigma_shift_audio = float(sigma_shift_audio)
        self._tela_dummy = nn.Parameter(torch.zeros(1, dtype=self.dtype), requires_grad=False)
        self._tela_client: TelaClient | None = None
        self._tela_spark: str = "on"
        self._cond_cache_key: tuple[Any, ...] | None = None
        self._cond_cache_val: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None)
        self._last_pass1_sig: tuple[int, int, int, float, float] | None = None
        self._active_pass2_skip_dense: bool = False

    def preprocess_text_embeds(self, text_states: torch.Tensor) -> torch.Tensor:
        return text_states

    def _get_cond_rows(self, payload: dict[str, Any]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        cv_list = payload.get("cond_video_latents") or []
        ca_list = payload.get("cond_audio_latents") or []
        key = (
            tuple((id(z), tuple(z.shape)) for z in cv_list),
            tuple((id(z), tuple(z.shape)) for z in ca_list),
            float(payload.get("visual_cond_noise_aug", h3_model.VISUAL_COND_TIMESTEP)),
            float(payload.get("audio_cond_noise_aug", h3_model.AUDIO_COND_TIMESTEP)),
            int(payload.get("seed", 0)),
        )
        if self._cond_cache_key == key:
            return self._cond_cache_val
        val = (_cond_video_rows_cpu(payload, self.patch_size), _cond_audio_rows_cpu(payload))
        self._cond_cache_key = key
        self._cond_cache_val = val
        return val

    def forward(
        self,
        x,
        timestep,
        context,
        transformer_options={},
        minimax_payload=None,
        denoise_mask=None,
        audio_denoise_mask=None,
        **kwargs,
    ):
        scale = float((minimax_payload or {}).get("audio_scale", 1.0))
        audio_src = x[1]
        if scale != 1.0:
            shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
            shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
            sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
            sigma_a = h3_model.time_shift_sigma(sigma_v, shift_v, shift_a)
            carry = (sigma_a / sigma_v).to(audio_src.dtype)
            x = [x[0], audio_src * carry]

        out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(
                comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options
            ),
        ).execute(
            x,
            timestep,
            context,
            transformer_options,
            minimax_payload=minimax_payload,
            denoise_mask=denoise_mask,
            audio_denoise_mask=audio_denoise_mask,
            **kwargs,
        )

        if denoise_mask is not None:
            out[0] = out[0] * denoise_mask
        if audio_denoise_mask is not None:
            out[1] = out[1] * audio_denoise_mask

        if scale != 1.0:
            out[1] = (
                (1.0 - scale) * (audio_src * carry)
                + (1.0 + (scale - 1.0) * sigma_a).to(out[1].dtype) * out[1]
            )
        return out

    def _forward(
        self,
        x,
        timestep,
        context,
        transformer_options={},
        minimax_payload=None,
        denoise_mask=None,
        audio_denoise_mask=None,
        **kwargs,
    ):
        if self._tela_client is None:
            raise RuntimeError("TelaRemoteMiniMaxH3Model has no TelaClient attached")

        video_x, audio_x = x[0], x[1]
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x_pad = comfy.ldm.common_dit.pad_to_patch_size(video_x, self.patch_size)
        if video_x_pad.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")

        payload = minimax_payload or {}
        device = video_x.device
        latent_t, lat_h, lat_w = video_x_pad.shape[2], video_x_pad.shape[3], video_x_pad.shape[4]
        audio_t = int(audio_x.shape[-1]) if audio_x is not None else 0
        text_len = int(context.shape[1])

        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = h3_model.PackedLayout(
                text_len,
                latent_t,
                lat_h,
                lat_w,
                audio_t,
                keyframes=payload.get("keyframes"),
                refs=payload.get("refs"),
            )
        transformer_options["minimax_h3_layout"] = layout

        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
        sigma_v = float((timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6).item())

        sample_sigmas = transformer_options.get("sample_sigmas")
        if sample_sigmas is not None and sample_sigmas.numel() >= 2:
            ss = sample_sigmas.detach().float().cpu()
            step_idx = int((ss - sigma_v).abs().argmin().item())
            total_steps = max(1, int(ss.numel()) - 1)
            step_idx = min(step_idx, total_steps - 1)
            sigma_next = float(ss[min(step_idx + 1, int(ss.numel()) - 1)].item())
            pass_start_sigma = float(ss[0].item())
            pass_end_sigma = float(ss[-1].item())
        else:
            step_idx = 0
            total_steps = 1
            sigma_next = 0.0
            pass_start_sigma = sigma_v
            pass_end_sigma = 0.0

        t_v = 1.0 - sigma_v
        t_a = 1.0 - float(h3_model.time_shift_sigma(sigma_v, shift_v, shift_a))
        t_pin_v = max(t_v, h3_model.VISUAL_COND_TIMESTEP)
        t_pin_a = max(t_a, h3_model.AUDIO_COND_TIMESTEP)

        video_rows_t = None
        if denoise_mask is not None:
            m = h3_model.mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
            if m is not None:
                video_rows_t = (1.0 - m * sigma_v).clamp(max=t_pin_v).detach().cpu().contiguous()

        audio_rows_t = None
        if audio_denoise_mask is not None and audio_x is not None and audio_t > 0:
            am = audio_denoise_mask[0, 0].to(torch.float32)
            a_streams = int(audio_x.shape[2])
            if am.ndim == 2 and tuple(am.shape) != (a_streams, audio_t):
                am = am.expand(a_streams, audio_t)
            m = am.reshape(-1)
            if not bool((m >= 1.0 - 1e-3).all()):
                sigma_a = 1.0 - t_a
                audio_rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a).detach().cpu().contiguous()

        text_tags = payload.get("text_token_tags")
        if text_tags is not None:
            tags_u8 = text_tags.detach().to(device="cpu", dtype=torch.uint8).reshape(-1)[:text_len].contiguous()
            if tags_u8.numel() < text_len:
                pad = torch.ones(text_len - tags_u8.numel(), dtype=torch.uint8)
                tags_u8 = torch.cat([tags_u8, pad], dim=0).contiguous()
        else:
            tags_u8 = torch.ones(text_len, dtype=torch.uint8)

        segments = _build_segments_table(layout, payload, latent_t, lat_h, lat_w)
        positions = layout.position_ids.detach().to(device="cpu", dtype=torch.float64).contiguous()
        cond_video, cond_audio = self._get_cond_rows(payload)

        tensors: dict[str, torch.Tensor] = {
            "video_x": video_x_pad[0].detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "text": context[0].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "segments": segments,
            "positions": positions,
            "tags": tags_u8,
        }
        if audio_x is not None and audio_t > 0:
            tensors["audio_x"] = audio_x[0].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if cond_video is not None and cond_video.numel() > 0:
            tensors["cond_video"] = cond_video
        if cond_audio is not None and cond_audio.numel() > 0:
            tensors["cond_audio"] = cond_audio
        if video_rows_t is not None and video_rows_t.numel() > 0:
            tensors["video_rows_t"] = video_rows_t
        if audio_rows_t is not None and audio_rows_t.numel() > 0:
            tensors["audio_rows_t"] = audio_rows_t

        metadata = {
            "sigma_v": f"{sigma_v:.8g}",
            "sigma_next": f"{sigma_next:.8g}",
            "shift_v": f"{shift_v:.8g}",
            "shift_a": f"{shift_a:.8g}",
            "visual_aug": f"{float(payload.get('visual_cond_noise_aug', h3_model.VISUAL_COND_TIMESTEP)):.8g}",
            "audio_aug": f"{float(payload.get('audio_cond_noise_aug', h3_model.AUDIO_COND_TIMESTEP)):.8g}",
            "step_idx": str(step_idx),
            "total_steps": str(total_steps),
            "spark": self._tela_spark,
        }
        # Opt-in experimental switch (DEFAULT OFF): skip Spark step-0 dense warmup ONLY for
        # SelfLift Pass 2 (same duration, spatially upscaled from a preceding Pass 1 that ended
        # at matching mid-trajectory sigma < 0.95). Never affects default behavior, spark=off, or
        # standalone low-denoise img2vid passes.
        skip_dense_env = os.environ.get("TELA_SPARK_PASS2_SKIP_DENSE", "").strip().lower() in (
            "1",
            "true",
            "on",
            "yes",
        )
        if step_idx == 0:
            self._active_pass2_skip_dense = False
            if (
                skip_dense_env
                and self._tela_spark != "off"
                and pass_start_sigma < 0.95
                and self._last_pass1_sig is not None
            ):
                p1_t, p1_h, p1_w, p1_end_sigma, p1_ts = self._last_pass1_sig
                if (
                    p1_t == latent_t
                    and (lat_h > p1_h or lat_w > p1_w)
                    and (lat_h * lat_w > p1_h * p1_w)
                    and abs(pass_start_sigma - p1_end_sigma) <= 0.02
                    and (time.monotonic() - p1_ts) <= 600.0
                ):
                    self._active_pass2_skip_dense = True
                    logger.info(
                        "[TelaBridge] Experimental TELA_SPARK_PASS2_SKIP_DENSE=1 active for SelfLift Pass 2 "
                        "(shape=%dx%dx%d, prev=%dx%dx%d, start_sigma=%.4f)",
                        latent_t,
                        lat_h,
                        lat_w,
                        p1_t,
                        p1_h,
                        p1_w,
                        pass_start_sigma,
                    )
        if self._active_pass2_skip_dense and skip_dense_env and self._tela_spark != "off":
            metadata["spark_warmup"] = "0"

        if self._tela_client.auto_free_vram and not self._tela_client.is_resident and not self._tela_client.is_split_isolated:
            for tela_dev_idx in sorted(self._tela_client.gpu_indices):
                need_pre_evict = True
                if torch.cuda.is_available():
                    try:
                        free_b, total_b = torch.cuda.mem_get_info(tela_dev_idx)
                        need_pre_evict = (total_b - free_b) > (2 * (1024 ** 3))
                    except Exception:
                        need_pre_evict = True
                if need_pre_evict:
                    _evict_comfy_vram_for_tela(torch.device(f"cuda:{tela_dev_idx}") if torch.cuda.is_available() else None)

        t0 = time.perf_counter()
        req_bytes = st_save_bytes(tensors, metadata=metadata)
        resp_bytes = self._tela_client.eval_step(req_bytes)
        resp_meta = _parse_safetensors_meta(resp_bytes)
        resp = st_load_bytes(resp_bytes)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        tp_world_m = str(resp_meta.get("tp_world", "1"))
        tp_mode_m = str(resp_meta.get("tp_mode", "") or ("single" if tp_world_m == "1" else "tp2"))
        parallel_m = str(resp_meta.get("parallel_mode") or "").strip().lower()
        label_m = "SP" if parallel_m == "sp2" else "TP"
        tp_devs_m = str(resp_meta.get("tp_devs", ""))
        res0_m = str(resp_meta.get("resident_blocks", "?"))
        res1_m = str(resp_meta.get("peer_resident_blocks", ""))
        attn_m = str(resp_meta.get("attn_mode", ""))
        if tp_world_m != "1" and tp_devs_m:
            tp_tag = f"{label_m}={tp_world_m}({tp_mode_m},{tp_devs_m})"
            res_tag = f"{res0_m}+{res1_m}" if (res1_m and res1_m != "-1") else res0_m
        else:
            tp_tag = f"{label_m}={tp_world_m}({tp_mode_m})"
            res_tag = res0_m

        logger.info(
            "[TelaBridge] step=%d/%d %s sigma=%.4f->%.4f shape=%dx%dx%d rows=%d wall=%.1fms (prep=%sms ref=%sms eval=%sms res=%s%s)",
            step_idx + 1,
            total_steps,
            tp_tag,
            sigma_v,
            sigma_next,
            latent_t,
            lat_h,
            lat_w,
            layout.seq_len,
            wall_ms,
            resp_meta.get("prepare_ms", "?"),
            resp_meta.get("refiner_ms", "?"),
            resp_meta.get("eval_ms", "?"),
            res_tag,
            f" attn={attn_m}" if attn_m else "",
        )

        if step_idx >= total_steps - 1:
            if pass_start_sigma >= 0.95 and pass_end_sigma > 0.05:
                self._last_pass1_sig = (latent_t, lat_h, lat_w, pass_end_sigma, time.monotonic())
            else:
                self._last_pass1_sig = None
            self._active_pass2_skip_dense = False

        v_out = resp["video_out"].unsqueeze(0)[:, :, :orig_t, :orig_h, :orig_w].to(device=device, dtype=video_x.dtype)
        if audio_x is not None and audio_t > 0:
            a_out = resp["audio_out"].unsqueeze(0).to(device=device, dtype=audio_x.dtype)
        else:
            a_out = torch.zeros_like(audio_x) if audio_x is not None else None
        return [v_out, a_out]


def _parse_safetensors_meta(data: bytes) -> dict[str, Any]:
    try:
        if len(data) < 10:
            return {}
        hdr_len = struct.unpack("<Q", data[:8])[0]
        if 8 + hdr_len > len(data):
            return {}
        hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
        meta = hdr.get("__metadata__")
        return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def _evict_comfy_vram_for_tela(device_to=None, keep_patcher=None) -> None:
    """Release ComfyUI loaded models, aimdo DynamicVRAM cast buffers, and CUDA cache before tela unparks."""
    if device_to is None:
        try:
            device_to = comfy.model_management.get_torch_device()
        except Exception:
            device_to = None
    keep = [
        m
        for m in comfy.model_management.current_loaded_models
        if (keep_patcher is not None and (m.model is keep_patcher or keep_patcher.is_clone(m.model)))
        or isinstance(m.model, TelaRemoteModelPatcher)
    ]
    fn = _ORIG_FREE_MEMORY or comfy.model_management.free_memory
    if device_to is not None and getattr(device_to, "type", None) == "cuda":
        fn(1 << 40, device_to, keep_loaded=keep)
    else:
        comfy.model_management.unload_all_models()
    reset_fn = getattr(comfy.model_management, "reset_cast_buffers", None)
    if callable(reset_fn):
        try:
            reset_fn()
        except Exception as exc:
            logger.debug("[TelaBridge] reset_cast_buffers skipped: %s", exc)
    gc.collect()
    comfy.model_management.soft_empty_cache()
    if torch.cuda.is_available():
        try:
            dev_idx = device_to.index if (device_to is not None and getattr(device_to, "type", None) == "cuda" and device_to.index is not None) else torch.cuda.current_device()
            free_b, total_b = torch.cuda.mem_get_info(dev_idx)
            logger.info(
                "[TelaBridge] Evicted ComfyUI VRAM/aimdo buffers before Tela eval: free=%d/%d MiB",
                int(free_b // (1024 * 1024)),
                int(total_b // (1024 * 1024)),
            )
        except Exception:
            pass


class TelaRemoteModelPatcher(comfy.model_patcher.ModelPatcher):
    """Zero-VRAM ModelPatcher coordinating ComfyUI VRAM eviction and tela serve /free."""

    def _get_client(self) -> TelaClient | None:
        dm = getattr(self.model, "diffusion_model", None)
        return getattr(dm, "_tela_client", None)

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        return 0

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        cli = self._get_client()
        if (
            cli is not None
            and cli.auto_free_vram
            and not cli.is_split_isolated
            and device_to is not None
            and getattr(device_to, "type", None) == "cuda"
        ):
            dev_idx = device_to.index if device_to.index is not None else (
                int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
            )
            if dev_idx in cli.gpu_indices:
                need_evict = not cli.is_resident
                if not need_evict:
                    try:
                        need_evict = comfy.model_management.get_free_memory(device_to) < (2 * (1024 ** 3))
                    except Exception:
                        need_evict = True
                if need_evict:
                    _evict_comfy_vram_for_tela(device_to, keep_patcher=self)
        return super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)

    def detach(self, unpatch_all=True):
        out = super().detach(unpatch_all=unpatch_all)
        if unpatch_all:
            cli = self._get_client()
            if cli is not None and cli.auto_free_vram and cli.is_resident and not cli.is_split_isolated:
                cli.free_vram()
        return out


_MANAGED_SERVERS_LOCK = threading.Lock()
_MANAGED_SERVERS: dict[str, dict[str, Any]] = {}
_ATEXIT_REGISTERED = False


def _is_tela_ready(tela_url: str, timeout_s: float = 0.6) -> bool:
    """Fast non-throwing health probe for `backend='auto'` lazy switching."""
    try:
        parsed = urllib.parse.urlparse(tela_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parsed.hostname, port, timeout=timeout_s)
        try:
            conn.request("GET", f"{base_path}/health")
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 200:
                return bool(json.loads(raw.decode("utf-8")).get("ready", False))
        finally:
            conn.close()
    except Exception:
        return False
    return False


def _find_tela_binary() -> Path | None:
    exe_name = "tela.exe" if os.name == "nt" else "tela"
    plugin_dir = Path(__file__).resolve().parent
    cands: list[Path] = []
    env_bin = os.environ.get("TELA_EXE", "").strip().strip('"')
    if env_bin:
        cands.append(Path(env_bin))
    cands.extend(
        [
            plugin_dir / "bin" / exe_name,
            plugin_dir / exe_name,
            Path(folder_paths.base_path) / "tela" / exe_name,
        ]
    )
    for c in cands:
        if c.is_file():
            return c.resolve()
    return None


def _check_windows_runtime_dlls(exe_path: Path, env: dict[str, str] | None = None) -> list[str]:
    """Return missing Windows runtime DLLs required by prebuilt `tela.exe`."""
    if os.name != "nt":
        return []
    if os.environ.get("TELA_SKIP_DLL_CHECK", "").strip().lower() in ("1", "true", "on", "yes"):
        return []
    eff_env = env if env is not None else _build_tela_child_env(exe_path)
    search_dirs: list[Path] = [exe_path.parent]
    for raw_dir in eff_env.get("PATH", "").split(os.pathsep):
        d = raw_dir.strip().strip('"')
        if d:
            search_dirs.append(Path(d))
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    search_dirs.append(sys_root / "System32")

    unique_dirs: list[Path] = []
    seen: set[str] = set()
    for d in search_dirs:
        key = str(d).lower()
        if key not in seen and d.is_dir():
            seen.add(key)
            unique_dirs.append(d)

    missing: list[str] = []
    for dll in _WIN_REQUIRED_DLLS:
        if not any((d / dll).is_file() for d in unique_dirs):
            missing.append(dll)
    return missing


def _format_missing_dll_hint(missing: list[str], exe_path: Path) -> str:
    hints: list[str] = []
    if any(d.lower().startswith("cublaslt64_13") for d in missing):
        hints.append(
            "CUDA 13 runtime (`cublasLt64_13.dll`) is required by prebuilt `tela.exe`: "
            "use PyTorch `cu130+` in ComfyUI, install `nvidia-cublas` (CUDA 13), or install NVIDIA CUDA Toolkit 13.x "
            "(and set `CUDA_PATH` / `CUDA_BIN_DIR`)."
        )
    if any(d.lower().startswith(("msvcp140", "vcruntime140")) for d in missing):
        hints.append("Install Microsoft Visual C++ 2015-2022 Redistributable (x64).")
    detail = " ".join(hints)
    return f"Prebuilt `{exe_path.name}` cannot launch because required Windows DLL(s) are missing: {', '.join(missing)}. {detail}"


def _can_auto_launch_tela(tela_url: str, auto_launch: bool) -> bool:
    """Return True if `tela_url` points to localhost, `tela` binary exists, and Windows runtime DLLs are present."""
    if not auto_launch:
        return False
    parsed = urllib.parse.urlparse(tela_url.rstrip("/"))
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return False
    exe = _find_tela_binary()
    if exe is None:
        return False
    missing = _check_windows_runtime_dlls(exe)
    if missing:
        warn_key = (str(exe), tuple(missing))
        if warn_key not in _DLL_WARNED_KEYS:
            _DLL_WARNED_KEYS.add(warn_key)
            logger.warning(
                "[TelaBridge] %s Falling back to native ComfyUI when backend='auto'.",
                _format_missing_dll_hint(missing, exe),
            )
        return False
    return True


def _build_tela_child_env(exe_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    extra_dirs: list[str] = [str(exe_path.parent)]
    if os.name == "nt":
        try:
            torch_lib = Path(torch.__file__).resolve().parent / "lib"
            if torch_lib.is_dir():
                extra_dirs.append(str(torch_lib))
        except Exception:
            pass
        # Also pick up pip-installed CUDA 13 wheels (e.g. site-packages/nvidia/cublas/bin or nvidia/cu13/bin/x86_64)
        try:
            site_nvidia_roots = {
                Path(torch.__file__).resolve().parent.parent / "nvidia",
                Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",
            }
            for nv_root in site_nvidia_roots:
                if not nv_root.is_dir():
                    continue
                for pkg_dir in sorted(nv_root.iterdir()):
                    for sub in (pkg_dir / "bin" / "x86_64", pkg_dir / "bin", pkg_dir / "lib"):
                        if sub.is_dir():
                            extra_dirs.append(str(sub))
        except Exception:
            pass
        for key in ("CUDA_BIN_DIR", "CUDA_PATH", "CUDA_HOME"):
            val = env.get(key)
            if not val:
                continue
            p = Path(val)
            for cand in (p, p / "bin" / "x64", p / "bin"):
                if cand.is_dir():
                    extra_dirs.append(str(cand))
        cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if cuda_root.is_dir():
            for ver in sorted(cuda_root.iterdir(), reverse=True):
                for cand in (ver / "bin" / "x64", ver / "bin"):
                    if cand.is_dir():
                        extra_dirs.append(str(cand))
        env["PATH"] = os.pathsep.join(extra_dirs) + os.pathsep + env.get("PATH", "")
    return env


def _select_split_plan(log: bool = True) -> tuple[int, int] | None:
    """Choose `(dit_gpu, aux_gpu)` for Heterogeneous Split Mode without touching secondary GPU contexts.

    Prefers a Tela-supported GPU (`sm_75/86/89/120`) with >= 20 GiB VRAM and highest compute score
    for `dit_gpu`, and assigns the best remaining GPU as `aux_gpu` (Qwen3-VL + Video/Audio VAEs).
    """
    if not torch.cuda.is_available():
        return None
    try:
        gpu_count = int(torch.cuda.device_count())
    except Exception:
        return None
    if gpu_count < 2:
        return None

    infos: list[tuple[int, str, tuple[int, int], float, int]] = []
    for idx in range(gpu_count):
        try:
            p = torch.cuda.get_device_properties(idx)
            cc = (int(p.major), int(p.minor))
            vram = float(getattr(p, "total_memory", 0) or 0) / (1024.0 ** 3)
            sms = int(getattr(p, "multi_processor_count", 0) or 0)
            infos.append((idx, str(p.name), cc, vram, sms))
        except Exception as exc:
            if log:
                logger.warning("[TelaBridge] Split planner failed to query GPU %d: %s", idx, exc)
            return None

    def _dit_score(item: tuple[int, str, tuple[int, int], float, int]):
        idx, _name, cc, vram, sms = item
        supported = 1 if cc in _TELA_SUPPORTED_SM else 0
        weight = _SM_PERF_WEIGHT.get(cc, 0.8)
        return (supported, 1 if vram >= 20.0 else 0, 1 if vram >= 14.0 else 0, sms * weight, vram, -idx)

    ranked = sorted(infos, key=_dit_score, reverse=True)
    dit_item = ranked[0]
    if dit_item[2] not in _TELA_SUPPORTED_SM:
        if log:
            logger.warning("[TelaBridge] Split Mode: no Tela-supported GPU found among %d devices.", gpu_count)
        return None
    aux_item = ranked[1]
    if log:
        logger.info(
            "[TelaBridge] Split Mode plan: DiT -> GPU%d (%s, sm_%d%d, %.1f GiB) | Aux (Qwen3-VL/VAE) -> GPU%d (%s, sm_%d%d, %.1f GiB)",
            dit_item[0], dit_item[1], dit_item[2][0], dit_item[2][1], dit_item[3],
            aux_item[0], aux_item[1], aux_item[2][0], aux_item[2][1], aux_item[3],
        )
    return (dit_item[0], aux_item[0])


_WIN_HIDDEN_GPU_WARNED = False


def _warn_windows_hidden_gpus_once(visible_count: int) -> None:
    """Warn once on Windows when ComfyUI v0.49+ hides GPU 1+ via CUDA_VISIBLE_DEVICES=0."""
    global _WIN_HIDDEN_GPU_WARNED
    if _WIN_HIDDEN_GPU_WARNED or os.name != "nt" or visible_count != 1:
        return
    cvd = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if cvd not in ("0", "0,"):
        return
    _WIN_HIDDEN_GPU_WARNED = True
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-L"],
            text=True,
            timeout=3.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        phys_cnt = sum(1 for ln in out.splitlines() if ln.strip().startswith("GPU "))
    except Exception:
        return
    if phys_cnt >= 2:
        logger.warning(
            "[TelaBridge] Detected %d physical NVIDIA GPUs via nvidia-smi, but ComfyUI exposed only GPU 0 "
            "(CUDA_VISIBLE_DEVICES=%s). On Windows ComfyUI v0.49+, start ComfyUI with `--cuda-device all` "
            "to enable 2-GPU TP2/SP2/Split acceleration (skip if you already expose multiple GPUs via "
            "CUDA_VISIBLE_DEVICES or other launch flags).",
            phys_cnt,
            cvd,
        )


def _resolve_tp_topology_detail(tp_devices: str, log: bool = True) -> tuple[str, int, tuple[int, int] | None]:
    """Resolve `(resolved_tp, expected_tp_world, split_plan)` without allocating a CUDA context on GPU 1.

    - Under `tp_devices == 'auto'`:
      * 1 GPU -> single GPU `'0'`
      * 2 homogeneous Tela-compatible GPUs (same SM, VRAM >= 10 GiB & ratio >= 0.70, SM ratio >= 0.65) -> 2-GPU TP `'0,1'`
      * 2 heterogeneous GPUs -> Heterogeneous Split Mode `(dit_gpu, aux_gpu)` if a Tela-compatible GPU exists, else `'0'`
    - Under explicit `split (auto)` / `split (dit=0, aux=1)` / `split (dit=1, aux=0)`:
      * Uses dedicated `dit_gpu` for Tela DiT and `aux_gpu` for Qwen3-VL + VAEs (falls back to `'0'` on 1-GPU systems).
    """
    gpu_count = 0
    if torch.cuda.is_available():
        try:
            gpu_count = int(torch.cuda.device_count())
        except Exception:
            gpu_count = 0
    if log and gpu_count == 1:
        _warn_windows_hidden_gpus_once(gpu_count)

    def _inspect_pair(d0: int, d1: int) -> tuple[list[str], str]:
        reasons: list[str] = []
        summary = f"gpu={d0},{d1}"
        if not torch.cuda.is_available() or d0 < 0 or d1 < 0 or d0 >= gpu_count or d1 >= gpu_count:
            return reasons, summary
        try:
            p0 = torch.cuda.get_device_properties(d0)
            p1 = torch.cuda.get_device_properties(d1)
            cc0 = (int(p0.major), int(p0.minor))
            cc1 = (int(p1.major), int(p1.minor))
            vram0 = float(getattr(p0, "total_memory", 0) or 0) / (1024.0 ** 3)
            vram1 = float(getattr(p1, "total_memory", 0) or 0) / (1024.0 ** 3)
            sm0 = int(getattr(p0, "multi_processor_count", 0) or 0)
            sm1 = int(getattr(p1, "multi_processor_count", 0) or 0)
            summary = (
                f"GPU{d0}={p0.name} (sm_{cc0[0]}{cc0[1]}, {vram0:.1f} GiB, {sm0} SMs) vs "
                f"GPU{d1}={p1.name} (sm_{cc1[0]}{cc1[1]}, {vram1:.1f} GiB, {sm1} SMs)"
            )
            if cc0 != cc1:
                reasons.append(f"arch mismatch sm_{cc0[0]}{cc0[1]}!=sm_{cc1[0]}{cc1[1]}")
            if cc0 not in _TELA_SUPPORTED_SM or cc1 not in _TELA_SUPPORTED_SM:
                reasons.append("unsupported Tela SM architecture in pair")
            if vram0 > 0 and vram1 > 0:
                if min(vram0, vram1) < 10.0:
                    reasons.append(f"min VRAM {min(vram0, vram1):.1f} GiB < 10.0 GiB")
                ratio_v = min(vram0, vram1) / max(vram0, vram1)
                if ratio_v < 0.70:
                    reasons.append(f"VRAM ratio {ratio_v:.2f} < 0.70")
            if sm0 > 0 and sm1 > 0:
                ratio_s = min(sm0, sm1) / max(sm0, sm1)
                if ratio_s < 0.65:
                    reasons.append(f"SM count ratio {ratio_s:.2f} < 0.65")
        except Exception as exc:
            reasons.append(f"GPU property query failed: {exc}")
            if log:
                logger.warning("[TelaBridge] Failed to query GPU %d/%d properties: %s", d0, d1, exc)
        return reasons, summary

    low = (tp_devices or "auto").strip().lower()
    if low in ("split", "split (auto)"):
        if gpu_count < 2:
            if log:
                logger.info("[TelaBridge] tp_devices=%r requested on single-GPU system; using GPU 0.", tp_devices)
            return "0", 1, None
        plan = _select_split_plan(log=log)
        if plan is None:
            return "0", 1, None
        return str(plan[0]), 1, plan

    if low in ("split (dit=0, aux=1)", "split:0,1"):
        if gpu_count < 2:
            if log:
                logger.info("[TelaBridge] tp_devices=%r requested on single-GPU system; using GPU 0.", tp_devices)
            return "0", 1, None
        return "0", 1, (0, 1)

    if low in ("split (dit=1, aux=0)", "split:1,0"):
        if gpu_count < 2:
            if log:
                logger.info("[TelaBridge] tp_devices=%r requested on single-GPU system; using GPU 0.", tp_devices)
            return "0", 1, None
        return "1", 1, (1, 0)

    if low == "auto":
        if gpu_count < 2:
            return "0", 1, None
        reasons, summary = _inspect_pair(0, 1)
        if reasons:
            plan = _select_split_plan(log=False)
            if plan is not None:
                if log:
                    logger.warning(
                        "[TelaBridge] tp_devices='auto' detected heterogeneous/unbalanced GPUs (%s) [%s]. "
                        "Switching to Heterogeneous Split Mode: DiT on GPU %d, Aux (Qwen3-VL/VAE) on GPU %d. "
                        "Set tp_devices='0,1' explicitly to force 2-GPU TP.",
                        summary,
                        "; ".join(reasons),
                        plan[0],
                        plan[1],
                    )
                return str(plan[0]), 1, plan
            if log:
                logger.warning(
                    "[TelaBridge] tp_devices='auto' detected heterogeneous/unbalanced GPUs (%s) [%s]. "
                    "Falling back to single-GPU ('0') to avoid TP bottlenecks or arch mismatch. "
                    "Set tp_devices='0,1' explicitly to force 2-GPU TP.",
                    summary,
                    "; ".join(reasons),
                )
            return "0", 1, None
        if log:
            logger.info("[TelaBridge] tp_devices='auto' selected 2-GPU TP ('0,1'): %s", summary)
        return "0,1", 2, None

    if low == "emulate2":
        return "emulate2", 2, None

    if "," in tp_devices:
        parts = [p.strip() for p in tp_devices.split(",") if p.strip()]
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            d0, d1 = int(parts[0]), int(parts[1])
            if gpu_count >= 2:
                reasons, summary = _inspect_pair(d0, d1)
                if reasons and log:
                    logger.warning(
                        "[TelaBridge] Explicit tp_devices=%r spans heterogeneous GPUs (%s) [%s]; "
                        "per-layer AllReduce will wait for the slower GPU and mixed architectures are experimental.",
                        tp_devices,
                        summary,
                        "; ".join(reasons),
                    )
        return tp_devices, 2, None

    return tp_devices or "0", 1, None


def _resolve_tp_topology(tp_devices: str, log: bool = True) -> tuple[str, int]:
    """Backward-compatible wrapper returning `(resolved_tp, expected_tp_world)`."""
    resolved_tp, expected_world, _plan = _resolve_tp_topology_detail(tp_devices, log=log)
    return resolved_tp, expected_world


def _extract_upstream_model_and_loras(
    prompt: dict[str, Any] | None, unique_id: Any
) -> tuple[str | None, list[tuple[str, float, str | None]]]:
    """Walk upstream `native_model` graph without executing it to inherit UNETLoader + active LoRAs."""
    if not isinstance(prompt, dict) or unique_id is None:
        return None, []
    start = prompt.get(str(unique_id), {}).get("inputs", {}).get("native_model")
    cur_id = str(start[0]) if isinstance(start, list) and start else None
    checkpoint: str | None = None
    loras_rev: list[tuple[str, float, str | None]] = []
    visited: set[str] = set()

    while cur_id and cur_id not in visited:
        visited.add(cur_id)
        node = prompt.get(cur_id)
        if not isinstance(node, dict):
            break
        ctype = str(node.get("class_type") or "")
        inp = node.get("inputs") or {}

        if ctype in ("UNETLoader", "DiffusionModelLoader") and isinstance(inp.get("unet_name"), str):
            checkpoint = inp["unet_name"]
            break
        if ctype in ("LoraLoaderModelOnly", "LoraLoader", "MiniMaxH3LoraLoader"):
            lname = inp.get("lora_name")
            if isinstance(lname, str) and lname:
                strength = float(inp.get("strength_model", 1.0))
                amode = inp.get("apply_mode") if isinstance(inp.get("apply_mode"), str) else None
                if abs(strength) > 1e-6:
                    loras_rev.append((lname, strength, amode))

        nxt = inp.get("model")
        cur_id = str(nxt[0]) if isinstance(nxt, list) and nxt else None

    loras_rev.reverse()
    return checkpoint, loras_rev


def _stop_managed_server(base_url: str) -> None:
    entry = _MANAGED_SERVERS.pop(base_url, None)
    if not entry:
        return
    proc = entry.get("proc")
    if proc is not None and proc.poll() is None:
        logger.info("[TelaBridge] Stopping managed tela serve (%s)...", base_url)
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    log_f = entry.get("log_file")
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass


def _detect_host_ram_gib() -> float:
    """Return total physical system RAM in GiB (0.0 if unknown)."""
    try:
        if os.name == "nt":
            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatusEx()
            st.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullTotalPhys) / (1024.0 ** 3)
        else:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return float(line.split()[1]) / (1024.0 ** 2)
    except Exception:
        pass
    return 0.0


def _resolve_ram_budget_and_spill() -> tuple[str | None, str | None]:
    """Protect <=64 GiB hosts from dual-process RAM paging (tela + ComfyUI Qwen3-VL) without starving 64 GiB streaming.

    Tiered auto defaults when spill disk has >= 24 GiB free:
      - Host RAM > 72 GiB (96/128 GiB): unlimited (no `--ram-budget`).
      - 48 GiB <= Host RAM <= 72 GiB (64 GiB): `--ram-budget 12gb` — holds up to ~35 streamed DiT blocks
        in RAM (avoiding per-step NVMe thrashing during 10s high-res) while keeping headroom for Qwen3-VL + OS.
      - Host RAM < 48 GiB (<=32 GiB): `--ram-budget 4gb` — aggressively spills parked weights to NVMe.
    Override via `TELA_RAM_BUDGET` (`off`/`none`/`0`/`auto`/e.g. `8gb`/`16gb`) and `TELA_SPILL_DIR`.
    """
    env_budget = os.environ.get("TELA_RAM_BUDGET", "").strip()
    env_spill = os.environ.get("TELA_SPILL_DIR", "").strip().strip('"')
    low = env_budget.lower()
    if low in ("off", "none", "0"):
        return None, (env_spill or None)

    spill_dir = Path(env_spill) if env_spill else (Path(folder_paths.get_temp_directory()) / "tela_spill")
    if env_budget and low != "auto":
        try:
            spill_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return env_budget, str(spill_dir)

    ram_gib = _detect_host_ram_gib()
    if 0.0 < ram_gib <= 72.0:
        tier_budget = "12gb" if ram_gib >= 48.0 else "4gb"
        try:
            spill_dir.mkdir(parents=True, exist_ok=True)
            free_gib = shutil.disk_usage(str(spill_dir)).free / (1024.0 ** 3)
            if free_gib >= 24.0:
                logger.info(
                    "[TelaBridge] Host RAM %.1f GiB <= 72 GiB (spill disk %.1f GiB free): "
                    "enabling --ram-budget %s --spill-dir %s",
                    ram_gib,
                    free_gib,
                    tier_budget,
                    spill_dir,
                )
                return tier_budget, str(spill_dir)
        except Exception as exc:
            logger.warning("[TelaBridge] Could not prepare spill dir %s: %s", spill_dir, exc)
    return None, (env_spill or None)


def _shutdown_all_managed_servers() -> None:
    with _MANAGED_SERVERS_LOCK:
        for url in list(_MANAGED_SERVERS.keys()):
            _stop_managed_server(url)


def _comfy_default_gpu_index() -> int:
    try:
        d = comfy.model_management.get_torch_device()
        if getattr(d, "type", None) == "cuda":
            if d.index is not None:
                return int(d.index)
            if torch.cuda.is_available():
                return int(torch.cuda.current_device())
    except Exception:
        pass
    return 0


def _prompt_has_aux_device_binding(
    prompt: dict[str, Any] | None,
    dit_gpu: int | None = None,
    loader_id: Any = None,
) -> bool:
    """Return True ONLY when the active execution branch of `loader_id` genuinely binds ALL active
    CLIP + VAE loaders away from `dit_gpu`, with outputs consumed downstream and (under `auto`) wired
    to `loader_id`'s own `device_plan`.
    """
    if not isinstance(prompt, dict):
        return False
    dit_tags = {f"gpu:{dit_gpu}", f"cuda:{dit_gpu}"} if dit_gpu is not None else set()

    def _is_link(val: Any) -> bool:
        return isinstance(val, list) and len(val) >= 2 and isinstance(val[0], (str, int))

    nodes: dict[str, dict[str, Any]] = {str(k): v for k, v in prompt.items() if isinstance(v, dict)}
    if not nodes:
        return False

    # Build forward (src_id, src_slot) -> [(dst_id, inp_key)] and reverse dst_id -> [src_id] graphs
    consumers_of: dict[tuple[str, int], list[tuple[str, str]]] = {}
    upstream_of: dict[str, list[str]] = {nid: [] for nid in nodes}
    for nid, node in nodes.items():
        inp = node.get("inputs") or {}
        for ikey, val in inp.items():
            if _is_link(val):
                try:
                    sid, sslot = str(val[0]), int(val[1])
                except Exception:
                    continue
                consumers_of.setdefault((sid, sslot), []).append((nid, str(ikey)))
                upstream_of[nid].append(sid)

    # Scope analysis to the execution subgraph reachable from THIS loader's MODEL output (slot 0)
    loader_s = str(loader_id) if (loader_id is not None and str(loader_id) in nodes) else None
    if loader_s is not None:
        downstream: set[str] = set()
        queue: list[str] = [dst for dst, _ in consumers_of.get((loader_s, 0), [])]
        while queue:
            cur = queue.pop()
            if cur in downstream:
                continue
            downstream.add(cur)
            for (sid, _sslot), dsts in consumers_of.items():
                if sid == cur:
                    for nxt, _ in dsts:
                        if nxt not in downstream:
                            queue.append(nxt)
        if not downstream:
            return False
        active_nodes: set[str] = set(downstream)
        up_queue: list[str] = list(downstream)
        while up_queue:
            cur = up_queue.pop()
            for parent in upstream_of.get(cur, []):
                if parent in nodes and parent not in active_nodes:
                    active_nodes.add(parent)
                    up_queue.append(parent)
    else:
        active_nodes = set(nodes.keys())

    def _is_valid_split_binder(nid: str) -> bool:
        node = nodes.get(nid)
        if not node or str(node.get("class_type") or "") != "TelaH3SplitDeviceBind":
            return False
        inp = node.get("inputs") or {}
        aux = str(inp.get("aux_device") or "auto (split aux)").strip().lower()
        # cpu (clip only) leaves VAEs on dit_gpu; default / same-gpu do not isolate!
        if aux in ("default", "cpu", "cpu (clip only)") or aux in dit_tags:
            return False
        if aux == "auto (split aux)":
            plan_lnk = inp.get("device_plan")
            info_lnk = inp.get("backend_info")
            lnk = plan_lnk if _is_link(plan_lnk) else (info_lnk if _is_link(info_lnk) else None)
            if lnk is None:
                return False
            if loader_s is not None and str(lnk[0]) != loader_s:
                return False
        return True

    def _is_valid_stock_binder(nid: str, expected_type: str) -> bool:
        node = nodes.get(nid)
        if not node or str(node.get("class_type") or "") != expected_type:
            return False
        inp = node.get("inputs") or {}
        dev = str(inp.get("device") or "default").strip().lower()
        return dev not in ("default", "cpu") and dev not in dit_tags

    def _consumed_in_active(nid: str, slot: int) -> bool:
        return any(dst in active_nodes for dst, _ in consumers_of.get((nid, slot), []))

    # Every active VAELoader and CLIPLoader MUST route exclusively through a valid isolating binder!
    clip_loader_types = {"CLIPLoader", "DualCLIPLoader", "CLIPLoaderGGUF"}
    active_vae_loaders = [nid for nid in active_nodes if str(nodes[nid].get("class_type") or "") == "VAELoader"]
    active_clip_loaders = [nid for nid in active_nodes if str(nodes[nid].get("class_type") or "") in clip_loader_types]

    for vid in active_vae_loaders:
        out_edges = [(dst, ikey) for dst, ikey in consumers_of.get((vid, 0), []) if dst in active_nodes]
        if not out_edges:
            continue
        for dst, ikey in out_edges:
            ok_split = _is_valid_split_binder(dst) and ikey in ("video_vae", "audio_vae")
            ok_stock = _is_valid_stock_binder(dst, "SelectVAEDevice") and ikey == "vae"
            if not (ok_split or ok_stock):
                return False

    for cid in active_clip_loaders:
        out_edges = [(dst, ikey) for dst, ikey in consumers_of.get((cid, 0), []) if dst in active_nodes]
        if not out_edges:
            continue
        for dst, ikey in out_edges:
            ok_split = _is_valid_split_binder(dst) and ikey == "clip"
            ok_stock = _is_valid_stock_binder(dst, "SelectCLIPDevice") and ikey == "clip"
            if not (ok_split or ok_stock):
                return False

    # Verify positive evidence of bound & consumed CLIP and VAE(s) inside active_nodes
    bound_clip_cnt = 0
    bound_vae_cnt = 0
    for nid in active_nodes:
        if _is_valid_split_binder(nid):
            inp = nodes[nid].get("inputs") or {}
            if _is_link(inp.get("clip")) and _consumed_in_active(nid, 0):
                bound_clip_cnt += 1
            if _is_link(inp.get("video_vae")) and _consumed_in_active(nid, 1):
                bound_vae_cnt += 1
            if _is_link(inp.get("audio_vae")) and _consumed_in_active(nid, 2):
                bound_vae_cnt += 1
        elif _is_valid_stock_binder(nid, "SelectCLIPDevice"):
            inp = nodes[nid].get("inputs") or {}
            if _is_link(inp.get("clip")) and _consumed_in_active(nid, 0):
                bound_clip_cnt += 1
        elif _is_valid_stock_binder(nid, "SelectVAEDevice"):
            inp = nodes[nid].get("inputs") or {}
            if _is_link(inp.get("vae")) and _consumed_in_active(nid, 0):
                bound_vae_cnt += 1

    min_clips = max(1, len(active_clip_loaders))
    min_vaes = max(1, len(active_vae_loaders))
    return bool(bound_clip_cnt >= min_clips and bound_vae_cnt >= min_vaes)


def _resolve_managed_video_vae_decode(prompt: dict[str, Any] | None = None) -> str:
    """Resolve H3 Video VAE decode checkpoint via env, ComfyUI folder_paths (incl. extra_model_paths), or graph."""
    def _lookup_vae(name: str) -> str:
        raw = str(name or "").strip()
        if not raw:
            return ""
        get_full = getattr(folder_paths, "get_full_path", None)
        if callable(get_full):
            try:
                hit = get_full("vae", raw)
                if hit:
                    return str(hit)
            except Exception:
                pass
        if os.path.isfile(raw):
            return str(Path(raw).resolve())
        return ""

    env_raw = os.environ.get("TELA_VIDEO_VAE_DECODE", "").strip()
    if env_raw:
        return _lookup_vae(env_raw) or env_raw

    preferred_names = (
        "minimax_h3_video_vae_int8_convrot.safetensors",
        "minimax_h3_video_vae_fp16.safetensors",
    )
    for cand in preferred_names:
        hit = _lookup_vae(cand)
        if hit:
            return hit

    get_list = getattr(folder_paths, "get_filename_list", None)
    if callable(get_list):
        try:
            all_vaes = list(get_list("vae") or [])
        except Exception:
            all_vaes = []
        for pref in preferred_names:
            for rel in all_vaes:
                if Path(str(rel)).name.lower() == pref:
                    hit = _lookup_vae(str(rel))
                    if hit:
                        return hit

    if isinstance(prompt, dict):
        for node in prompt.values():
            if not isinstance(node, dict) or str(node.get("class_type") or "") != "TelaH3RemoteVAEProxy":
                continue
            cur_inp = node.get("inputs") or {}
            link = cur_inp.get("vae")
            seen: set[str] = set()
            for _ in range(8):
                if not (isinstance(link, (list, tuple)) and len(link) >= 1):
                    break
                src_id = str(link[0])
                if src_id in seen:
                    break
                seen.add(src_id)
                src_node = prompt.get(src_id)
                if not isinstance(src_node, dict):
                    break
                s_in = src_node.get("inputs") or {}
                vae_name = s_in.get("vae_name")
                if isinstance(vae_name, str) and vae_name.strip():
                    hit = _lookup_vae(vae_name)
                    if hit:
                        return hit
                    break
                next_link = None
                for k in ("vae", "video_vae", "value", "input"):
                    cand_link = s_in.get(k)
                    if isinstance(cand_link, (list, tuple)) and len(cand_link) >= 1:
                        next_link = cand_link
                        break
                link = next_link
    return ""


def _normalize_vram_budget(raw: str) -> str:
    value = raw.strip().lower()
    if value in ("", "off", "none", "auto", "0"):
        return value
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(gib|gb|g|mib|mb|m)", value)
    if m:
        gb = m[2].startswith("g")
        if 0 < float(m[1]) <= (1024 if gb else 1048576):
            return m[1] + ("gb" if gb else "mb")
    logger.warning("[TelaBridge] Ignoring invalid TELA_VRAM_BUDGET=%r", raw)
    return ""


def _resolve_parallel_mode(parallel_mode: str, resolved_tp: str, log: bool = True) -> str:
    """Resolve managed 2-GPU parallel mode: `'single'`, `'tp2'`, or `'sp2'`.

    Under `parallel_mode == 'auto'` on a physical 2-GPU pair (`',' in resolved_tp`):
    - Both GPUs >= 20 GiB total VRAM (e.g. 2x 2080 Ti 22GB / 3090 / 4090 / 5090) -> `'sp2'`
      (50/50 full block residency + 58% less PCIe activation traffic).
    - Either GPU < 20 GiB (e.g. 2x T4 15GB / 4060 Ti 16GB / 4080 16GB) -> `'tp2'`
      (50/50 full block residency via weight sharding).
    """
    if resolved_tp != "emulate2" and "," not in resolved_tp:
        return "single"

    raw = str(parallel_mode or "auto").strip().lower()
    if raw == "auto":
        env_pm = os.environ.get("TELA_PARALLEL_MODE", "").strip().lower()
        if env_pm in ("tp2", "tp", "sp2", "sp"):
            raw = env_pm
    if raw in ("sp2", "sp"):
        return "sp2"
    if raw in ("tp2", "tp"):
        return "tp2"

    if resolved_tp == "emulate2":
        return "tp2"

    parts = [p.strip() for p in resolved_tp.split(",") if p.strip()]
    if len(parts) == 2 and all(p.isdigit() for p in parts) and torch.cuda.is_available():
        try:
            d0, d1 = int(parts[0]), int(parts[1])
            cnt = int(torch.cuda.device_count())
            if 0 <= d0 < cnt and 0 <= d1 < cnt:
                v0 = float(getattr(torch.cuda.get_device_properties(d0), "total_memory", 0) or 0) / (1024.0 ** 3)
                v1 = float(getattr(torch.cuda.get_device_properties(d1), "total_memory", 0) or 0) / (1024.0 ** 3)
                if min(v0, v1) >= 20.0:
                    if log:
                        logger.info(
                            "[TelaBridge] parallel_mode='auto' selected SP2 (--sp-devices %s): "
                            "min VRAM %.1f GiB >= 20 GiB (50/50 resident + 58%% less PCIe traffic).",
                            resolved_tp,
                            min(v0, v1),
                        )
                    return "sp2"
                if log:
                    logger.info(
                        "[TelaBridge] parallel_mode='auto' selected TP2 (--tp-devices %s): "
                        "min VRAM %.1f GiB < 20 GiB (prioritizing 50/50 weight residency).",
                        resolved_tp,
                        min(v0, v1),
                    )
                return "tp2"
        except Exception as exc:
            if log:
                logger.warning("[TelaBridge] Failed to query VRAM for parallel_mode='auto' (%s); defaulting to TP2", exc)
    return "tp2"


def _ensure_managed_tela_serve(
    tela_url: str,
    tp_devices: str,
    lora_mode: str,
    spark: str,
    auto_free_vram: bool,
    prompt: dict[str, Any] | None,
    unique_id: Any,
    timeout_s: float = 600.0,
    parallel_mode: str = "auto",
) -> tuple[bool, str, int, tuple[int, int] | None]:
    """Silently launch `tela.exe serve` in the background (CREATE_NO_WINDOW) if not already running.

    Returns `(is_managed, resolved_tp, expected_tp_world, split_plan)`.
    """
    global _ATEXIT_REGISTERED
    base_url = tela_url.rstrip("/")
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8765
    is_local = host in ("127.0.0.1", "localhost", "::1")

    exe = _find_tela_binary()
    ckpt, loras = _extract_upstream_model_and_loras(prompt, unique_id)

    # Resolve GPU topology (homogeneous TP/SP vs heterogeneous Split Mode under auto)
    resolved_tp, expected_tp_world, split_plan = _resolve_tp_topology_detail(tp_devices, log=True)
    resolved_parallel = _resolve_parallel_mode(parallel_mode, resolved_tp, log=True)
    has_any_binder = isinstance(prompt, dict) and any(
        isinstance(v, dict) and str(v.get("class_type") or "") in ("TelaH3SplitDeviceBind", "SelectCLIPDevice", "SelectVAEDevice")
        for v in prompt.values()
    )
    split_isolated = bool(
        split_plan is not None
        and (
            _prompt_has_aux_device_binding(prompt, split_plan[0], loader_id=unique_id)
            if has_any_binder
            else (split_plan[0] != _comfy_default_gpu_index())
        )
    )
    if split_plan is not None and not split_isolated:
        logger.info(
            "[TelaBridge] Split Mode active (DiT=GPU%d, Aux=GPU%d), but ComfyUI default device is also GPU%d "
            "and no `TelaH3SplitDeviceBind` node was detected in graph. Keeping safe /free VRAM guard active; "
            "insert `TelaH3SplitDeviceBind` (or start ComfyUI with `--cuda-device %d`) for zero-eviction hot DiT!",
            split_plan[0],
            split_plan[1],
            _comfy_default_gpu_index(),
            split_plan[1],
        )
    host_bounce_env = os.environ.get("TELA_TP_HOST_BOUNCE", "").strip().lower() in ("1", "true", "on", "yes")
    tp_transport_env = os.environ.get("TELA_TP_TRANSPORT", "").strip().lower()
    if tp_transport_env not in ("", "auto", "p2p", "host_bounce", "host-bounce", "host_pipeline", "host-pipeline", "host_exchange", "host-exchange"):
        logger.warning("[TelaBridge] Ignoring unknown TELA_TP_TRANSPORT=%r", tp_transport_env)
        tp_transport_env = ""
    tp_chunk_mb_env = os.environ.get("TELA_TP_CHUNK_MB", "").strip()
    if tp_chunk_mb_env and (not tp_chunk_mb_env.isdigit() or not (1 <= int(tp_chunk_mb_env) <= 128)):
        logger.warning("[TelaBridge] Ignoring invalid TELA_TP_CHUNK_MB=%r (expected 1..128)", tp_chunk_mb_env)
        tp_chunk_mb_env = ""

    resolved_ckpt = ""
    if ckpt:
        resolved_ckpt = (
            folder_paths.get_full_path("diffusion_models", ckpt)
            or folder_paths.get_full_path("unet", ckpt)
            or ckpt
        )

    models_dir = str(Path(folder_paths.models_dir).resolve())
    resolved_video_vae_decode = _resolve_managed_video_vae_decode(prompt)
    ram_budget_arg, spill_dir_arg = _resolve_ram_budget_and_spill()
    vram_budget_env = _normalize_vram_budget(os.environ.get("TELA_VRAM_BUDGET", ""))

    fold_cache_env = os.environ.get("TELA_FOLD_CACHE", "").strip().lower()
    fold_cache_dir_env = os.environ.get("TELA_FOLD_CACHE_DIR", "").strip()
    env_startup_raw = os.environ.get("TELA_STARTUP_TIMEOUT_S", "").strip()
    try:
        startup_timeout_s = max(float(env_startup_raw), 30.0) if env_startup_raw else max(float(timeout_s), 600.0)
    except ValueError:
        logger.warning("[TelaBridge] Ignoring invalid TELA_STARTUP_TIMEOUT_S=%r", env_startup_raw)
        startup_timeout_s = max(float(timeout_s), 600.0)
    initial_free_timeout_s = max(min(float(timeout_s), 600.0), 300.0)

    def _build_lora_specs(cur_tp: str) -> list[str]:
        cur_tp2 = cur_tp in ("0,1", "emulate2") or ("," in cur_tp)
        specs: list[str] = []
        for lname, strength, explicit_mode in loras:
            if lora_mode == "fold_legacy":
                mode = "fold"
            elif lora_mode != "auto":
                mode = lora_mode
            elif explicit_mode in ("branch", "fold"):
                mode = explicit_mode
            else:
                mode = "branch" if cur_tp2 else "fold"
            resolved_lora = folder_paths.get_full_path("loras", lname) or lname
            specs.append(f"{resolved_lora}:{strength:g}:{mode}")
        return specs

    def _resolve_fp32_fold_env(cur_lora_specs: list[str]) -> str:
        if lora_mode == "fold_legacy":
            return "0"
        env_raw = os.environ.get("TELA_H3_INT8_FOLD_FP32", "").strip()
        has_fold = any(spec.endswith(":fold") for spec in cur_lora_specs)
        if lora_mode == "fold" or (lora_mode == "auto" and has_fold):
            return "0" if env_raw == "0" else "1"
        return "1" if env_raw == "1" else "0"

    def _make_cfg(cur_tp: str, cur_lora_specs: list[str], cur_parallel: str | None = None) -> tuple[Any, ...]:
        eff_par = cur_parallel if cur_parallel is not None else _resolve_parallel_mode(parallel_mode, cur_tp, log=False)
        return (
            str(exe) if exe else "",
            models_dir,
            resolved_ckpt,
            resolved_video_vae_decode,
            tuple(cur_lora_specs),
            cur_tp,
            eff_par,
            spark,
            ram_budget_arg or "",
            spill_dir_arg or "",
            vram_budget_env,
            host_bounce_env,
            tp_transport_env,
            tp_chunk_mb_env,
            _resolve_fp32_fold_env(cur_lora_specs),
            fold_cache_env,
            fold_cache_dir_env,
        )

    lora_specs = _build_lora_specs(resolved_tp)
    desired_cfg = _make_cfg(resolved_tp, lora_specs, resolved_parallel)

    def _launch_once(
        cur_tp: str,
        cur_lora_specs: list[str],
        cur_cfg: tuple[Any, ...],
        auto_fallback: bool = False,
        cur_parallel: str = "tp2",
    ) -> None:
        global _ATEXIT_REGISTERED
        assert exe is not None
        child_env = _build_tela_child_env(exe)
        fp32_fold_val = _resolve_fp32_fold_env(cur_lora_specs)
        child_env.pop("TELA_VRAM_BUDGET", None)  # Validated CLI option is authoritative.
        child_env["TELA_H3_INT8_FOLD_FP32"] = fp32_fold_val
        missing_dlls = _check_windows_runtime_dlls(exe, child_env)
        if missing_dlls:
            raise RuntimeError(_format_missing_dll_hint(missing_dlls, exe))

        listen = f"{host}:{port}"
        cmd = [
            str(exe),
            "serve",
            "--listen",
            listen,
            "--models",
            models_dir,
            "--checkpoint",
            resolved_ckpt,
            "--preload-codecs",
            "off",
        ]
        if resolved_video_vae_decode:
            cmd += ["--video-vae-decode", resolved_video_vae_decode]
        for spec in cur_lora_specs:
            cmd += ["--lora", spec]
        if cur_tp == "emulate2":
            child_env.pop("TELA_TP_DEVICES", None)
            child_env.pop("TELA_SP_DEVICES", None)
            if cur_parallel == "sp2":
                child_env.pop("TELA_TP_EMULATE", None)
                cmd += ["--sp-emulate", "2"]
            else:
                child_env.pop("TELA_SP_EMULATE", None)
                cmd += ["--tp-emulate", "2"]
        elif "," in cur_tp:
            child_env.pop("TELA_TP_EMULATE", None)
            child_env.pop("TELA_SP_EMULATE", None)
            if cur_parallel == "sp2":
                child_env.pop("TELA_TP_DEVICES", None)
                cmd += ["--sp-devices", cur_tp]
            else:
                child_env.pop("TELA_SP_DEVICES", None)
                cmd += ["--tp-devices", cur_tp]
        else:
            child_env.pop("TELA_TP_DEVICES", None)
            child_env.pop("TELA_SP_DEVICES", None)
            child_env.pop("TELA_TP_EMULATE", None)
            child_env.pop("TELA_SP_EMULATE", None)
            cmd += ["--device", cur_tp or "0", "--tp-devices", "off"]
        if host_bounce_env:
            cmd += ["--tp-host-bounce", "on"]
        if tp_transport_env:
            cmd += ["--tp-transport", tp_transport_env]
        if tp_chunk_mb_env:
            cmd += ["--tp-chunk-mb", tp_chunk_mb_env]

        if spark == "off":
            cmd += ["--spark", "off"]
        elif spark == "on":
            cmd += ["--spark", "on"]
        if ram_budget_arg:
            cmd += ["--ram-budget", ram_budget_arg]
        if spill_dir_arg:
            cmd += ["--spill-dir", spill_dir_arg]
        if vram_budget_env:
            cmd += ["--vram-budget", vram_budget_env]

        log_dir = Path(folder_paths.get_temp_directory())
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"tela_serve_managed_{port}.log"
        log_f = open(log_path, "wb")

        logger.info(
            "[TelaBridge] Auto-launching background tela serve (no window, fp32_fold=%s, startup_timeout=%.0fs): %s",
            fp32_fold_val,
            startup_timeout_s,
            " ".join(cmd),
        )
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(exe.parent),
                env=child_env,
                stdout=subprocess.DEVNULL,
                stderr=log_f,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            try:
                log_f.close()
            except Exception:
                pass
            raise
        with _MANAGED_SERVERS_LOCK:
            if not _ATEXIT_REGISTERED:
                atexit.register(_shutdown_all_managed_servers)
                _ATEXIT_REGISTERED = True
            _MANAGED_SERVERS[base_url] = {
                "proc": proc,
                "cfg": cur_cfg,
                "log_file": log_f,
                "log_path": log_path,
                "auto_fallback": auto_fallback,
            }

        # Wait until ready=true (outside lock so /free doesn't deadlock)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < startup_timeout_s:
            if proc.poll() is not None:
                log_f.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
                with _MANAGED_SERVERS_LOCK:
                    _stop_managed_server(base_url)
                raise RuntimeError(
                    f"Auto-launched tela serve exited with code {proc.returncode}. Log tail:\n" + "\n".join(tail)
                )
            if _is_tela_ready(base_url, 1.0):
                logger.info("[TelaBridge] Managed tela serve ready in %.1fs (%s)", time.perf_counter() - t0, base_url)
                if auto_free_vram and not split_isolated:
                    # Park immediately so Qwen3-VL encodes with full GPU 0 VRAM on the first prompt.
                    t_free0 = time.perf_counter()
                    free_cli = _register_client(
                        TelaClient(base_url, timeout_s=initial_free_timeout_s, auto_free_vram=True)
                    )
                    free_ok = bool(free_cli.free_vram())
                    if not free_ok:
                        logger.warning(
                            "[TelaBridge] Initial /free failed after %.2fs (timeout=%.0fs); retrying once...",
                            time.perf_counter() - t_free0,
                            initial_free_timeout_s,
                        )
                        free_ok = bool(free_cli.free_vram())
                    if free_ok:
                        logger.info(
                            "[TelaBridge] Initial /free completed in %.2fs (timeout=%.0fs)",
                            time.perf_counter() - t_free0,
                            initial_free_timeout_s,
                        )
                    else:
                        # Keep shared client marked resident so ComfyUI's VRAM hook retries /free on demand.
                        free_cli.is_resident = True
                        logger.warning(
                            "[TelaBridge] WARNING: Initial /free failed twice (%.2fs, timeout=%.0fs). "
                            "DiT weights may remain resident in GPU VRAM until the next VRAM hook retry; "
                            "if text encoding OOMs, raise timeout_s or free VRAM manually. Check log: %s",
                            time.perf_counter() - t_free0,
                            initial_free_timeout_s,
                            log_path,
                        )
                elif split_isolated and split_plan is not None:
                    logger.info(
                        "[TelaBridge] Split Mode isolated (DiT=GPU%d, Aux=GPU%d): skipping initial /free so DiT stays permanently hot.",
                        split_plan[0],
                        split_plan[1],
                    )
                return
            time.sleep(0.5)

        with _MANAGED_SERVERS_LOCK:
            _stop_managed_server(base_url)
        raise RuntimeError(f"Auto-launched tela serve timed out after {startup_timeout_s:.0f}s. Check log: {log_path}")

    with _MANAGED_SERVERS_LOCK:
        existing = _MANAGED_SERVERS.get(base_url)
        if existing is not None:
            proc = existing.get("proc")
            if proc is not None and proc.poll() is None and existing.get("cfg") == desired_cfg and _is_tela_ready(base_url, 1.0):
                return True, resolved_tp, expected_tp_world, split_plan  # Already running with exact same config
            # Also keep alive if auto-fallback previously succeeded with single-GPU on the same base config
            if (
                tp_devices == "auto"
                and resolved_tp == "0,1"
                and existing.get("auto_fallback") is True
                and proc is not None
                and proc.poll() is None
                and existing.get("cfg") == _make_cfg("0", _build_lora_specs("0"))
                and _is_tela_ready(base_url, 1.0)
            ):
                return True, "0", 1, None
            _stop_managed_server(base_url)

        # If an external manually started tela serve is already running at base_url, reuse it untouched.
        if _is_tela_ready(base_url, 0.8):
            return False, resolved_tp, expected_tp_world, split_plan

        if not is_local:
            raise RuntimeError(f"Remote tela serve at {base_url} is unreachable (auto-launch only applies to localhost).")
        if exe is None:
            raise RuntimeError(
                "tela serve is not running and `tela.exe` was not found for auto-launch. "
                "Place `tela.exe` in `ComfyUI/custom_nodes/ComfyUI-Tela-H3-Bridge/bin/tela.exe` "
                "(or set TELA_EXE), or start `tela serve` manually."
            )
        if not resolved_ckpt:
            raise RuntimeError(
                "Auto-launch needs a MiniMax H3 checkpoint name: wire `UNETLoader` to `native_model` "
                "(it will NOT be loaded into PyTorch RAM/VRAM when backend='tela')."
            )

        # Free ComfyUI VRAM + aimdo cast buffers only on the GPU(s) Tela will occupy
        if split_plan is not None and torch.cuda.is_available():
            _evict_comfy_vram_for_tela(torch.device(f"cuda:{split_plan[0]}"))
        else:
            _evict_comfy_vram_for_tela()

    try:
        _launch_once(resolved_tp, lora_specs, desired_cfg, cur_parallel=resolved_parallel)
        return True, resolved_tp, expected_tp_world, split_plan
    except RuntimeError as exc:
        # Automatic single-GPU retry when auto-selected 2-GPU TP/SP fails on startup
        if tp_devices == "auto" and resolved_tp == "0,1" and "missing" not in str(exc).lower():
            logger.warning(
                "[TelaBridge] Auto-selected 2-GPU %s ('0,1') failed on startup (%s). Retrying single-GPU ('0')...",
                resolved_parallel.upper(),
                exc,
            )
            fb_loras = _build_lora_specs("0")
            fb_cfg = _make_cfg("0", fb_loras, "single")
            _launch_once("0", fb_loras, fb_cfg, auto_fallback=True, cur_parallel="single")
            return True, "0", 1, None
        raise


class TelaH3RemoteModelLoader:
    """Single-node backend switch (`auto` / `tela` / `native`) with lazy UNet loading and zero-window auto-launch.

    - `tela`: Uses `tela serve` (1-GPU or 2-GPU TP); if not running and `auto_launch=True`, silently launches
      `bin/tela.exe` in the background inheriting the checkpoint & LoRAs from wired `native_model` (0 PyTorch VRAM).
    - `native`: Always passes through wired `native_model` (local ComfyUI UNet/LoRA/CK/Sparse); never touches Tela.
    - `auto`: Uses `tela serve` when already online OR when `auto_launch=True` and `bin/tela.exe` is installed on
      localhost (skipping `native_model`); otherwise falls back lazily to `native_model` with zero errors.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "backend": (
                    ["auto", "tela", "native"],
                    {
                        "default": "auto",
                        "tooltip": "auto: use tela serve if online or if bin/tela.exe is installed (auto-launching in background), else fall back lazily to native ComfyUI; tela: force Tela; native: always use local ComfyUI UNet.",
                    },
                ),
                "tela_url": ("STRING", {"default": "http://127.0.0.1:8765"}),
                "auto_launch": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "When backend is 'auto' or 'tela' and tela serve is not running locally, silently launch bin/tela.exe in background (no console window), inheriting checkpoint & active LoRAs from wired native_model.",
                    },
                ),
                "tp_devices": (
                    ["auto", "0,1", "split (auto)", "split (dit=0, aux=1)", "split (dit=1, aux=0)", "0", "1", "emulate2"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "GPU mode for auto-launched tela serve: "
                            "auto (2-GPU TP on homogeneous pair, Split Mode on heterogeneous pair, GPU 0 on 1-GPU), "
                            "0,1 (force 2-GPU TP), split (auto / dit=0,aux=1 / dit=1,aux=0 for heterogeneous DiT + CLIP/VAE split), "
                            "0 / 1 (single GPU), emulate2 (single-GPU TP emulation)."
                        ),
                    },
                ),
                "lora_mode": (
                    ["auto", "branch", "fold", "fold_legacy"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "LoRA mode for auto-launched tela serve: auto (branch on 2-GPU TP/SP, FP32 fold on 1-GPU), "
                            "branch (BF16 bypass, bit-exact accuracy baseline), "
                            "fold (FP32-accumulated INT8 fold + persistent .telafold cache, faster steady-state), "
                            "fold_legacy (legacy BF16-rounded fold, debug/compatibility only)."
                        ),
                    },
                ),
                "spark": (
                    ["on", "auto", "off"],
                    {
                        "default": "on",
                        "tooltip": "Spark sparse attention: on (default, ~1.5x-1.8x faster attention across all checkpoints), auto (follow tela preset; dense on non-default checkpoints), off (pure dense mma_int8).",
                    },
                ),
                "auto_free_vram": ("BOOLEAN", {"default": True}),
                "sigma_shift_video": ("FLOAT", {"default": 12.0, "min": 0.1, "max": 30.0, "step": 0.5}),
                "sigma_shift_audio": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 30.0, "step": 0.5}),
                "timeout_s": ("FLOAT", {"default": 600.0, "min": 10.0, "max": 3600.0, "step": 10.0}),
            },
            "optional": {
                "native_model": ("MODEL", {"lazy": True}),
                "parallel_mode": (
                    ["auto", "tp2", "sp2"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "2-GPU parallelism for auto-launched tela serve: "
                            "auto (SP2 on >=20 GiB pairs such as 2x 2080 Ti 22GB / 3090 / 4090 / 5090 for 58% less PCIe traffic; "
                            "TP2 on <20 GiB pairs such as 2x T4 / 4060 Ti 16GB for full 50/50 weight residency), "
                            "tp2 (force Megatron Tensor Parallel), sp2 (force Ulysses Sequence Parallel)."
                        ),
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("MODEL", "STRING", "TELA_DEVICE_PLAN")
    RETURN_NAMES = ("model", "active_backend", "device_plan")
    FUNCTION = "load"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    @classmethod
    def IS_CHANGED(
        cls,
        backend: str = "auto",
        tela_url: str = "http://127.0.0.1:8765",
        auto_launch: bool = True,
        tp_devices: str = "auto",
        lora_mode: str = "auto",
        spark: str = "on",
        auto_free_vram: bool = True,
        sigma_shift_video: float = 12.0,
        sigma_shift_audio: float = 3.0,
        timeout_s: float = 600.0,
        native_model=None,
        parallel_mode: str = "auto",
        prompt=None,
        unique_id=None,
    ):
        ckpt, loras = _extract_upstream_model_and_loras(prompt, unique_id)
        tp_norm = str(tp_devices or "auto").strip().lower()
        split_capable = (tp_norm == "auto") or tp_norm.startswith("split")
        # ComfyUI's execution.py evaluates IS_CHANGED with an empty hidden `prompt={}` (dynprompt=None),
        # so downstream Split binder rewiring (e.g. bypassing an Audio VAE or changing aux_device) is
        # invisible here. When Split Mode is possible and the full prompt graph is unavailable, return NaN
        # so ComfyUI re-evaluates this lightweight (~1ms) Loader and its downstream TelaH3SplitDeviceBind
        # with fresh graph isolation state (non-Split single/TP modes keep full caching).
        has_prompt_graph = isinstance(prompt, dict) and len(prompt) > 0
        if has_prompt_graph:
            binder_sig: list[tuple[Any, ...]] = []
            for nid in sorted(prompt.keys(), key=str):
                node = prompt.get(nid)
                if not isinstance(node, dict):
                    continue
                ctype = str(node.get("class_type") or "")
                inp = node.get("inputs") or {}
                if ctype in ("TelaH3SplitDeviceBind", "SelectCLIPDevice", "SelectVAEDevice"):
                    items = tuple((str(k), repr(inp[k])) for k in sorted(inp.keys()))
                    binder_sig.append((str(nid), ctype, items))
            iso_sig = (
                _prompt_has_aux_device_binding(prompt, 0, loader_id=unique_id),
                _prompt_has_aux_device_binding(prompt, 1, loader_id=unique_id),
                tuple(binder_sig),
            )
        else:
            iso_sig = ()
        env_sig = (
            os.environ.get("TELA_VRAM_BUDGET", "").strip(),
            os.environ.get("TELA_RAM_BUDGET", "").strip(),
            os.environ.get("TELA_SPILL_DIR", "").strip(),
            os.environ.get("TELA_H3_INT8_FOLD_FP32", "").strip(),
            os.environ.get("TELA_FOLD_CACHE", "").strip().lower(),
            os.environ.get("TELA_FOLD_CACHE_DIR", "").strip(),
            os.environ.get("TELA_VIDEO_VAE_DECODE", "").strip(),
            os.environ.get("TELA_PARALLEL_MODE", "").strip().lower(),
            str(parallel_mode or "auto").strip().lower(),
            _resolve_managed_video_vae_decode(prompt if has_prompt_graph else None),
        )
        if backend == "auto":
            use_tela = _is_tela_ready(tela_url, timeout_s=0.6) or _can_auto_launch_tela(tela_url, auto_launch)
            if use_tela:
                if split_capable and not has_prompt_graph:
                    return float("nan")
                return (backend, tela_url, True, auto_launch, tp_devices, lora_mode, spark, auto_free_vram, ckpt, tuple(loras), iso_sig, env_sig)
            return (backend, tela_url, False, auto_launch, sigma_shift_video, sigma_shift_audio)
        if backend == "tela":
            if split_capable and not has_prompt_graph:
                return float("nan")
            return (backend, tela_url, auto_launch, tp_devices, lora_mode, spark, auto_free_vram, ckpt, tuple(loras), iso_sig, env_sig)
        return (backend, sigma_shift_video, sigma_shift_audio)

    def check_lazy_status(
        self,
        backend: str = "auto",
        tela_url: str = "http://127.0.0.1:8765",
        auto_launch: bool = True,
        tp_devices: str = "auto",
        lora_mode: str = "auto",
        spark: str = "on",
        auto_free_vram: bool = True,
        sigma_shift_video: float = 12.0,
        sigma_shift_audio: float = 3.0,
        timeout_s: float = 600.0,
        native_model=None,
        parallel_mode: str = "auto",
        prompt=None,
        unique_id=None,
    ):
        has_native_link = bool(
            prompt
            and unique_id is not None
            and "native_model" in (prompt.get(str(unique_id), {}).get("inputs") or {})
        )
        if backend == "native":
            return ["native_model"] if (native_model is None and has_native_link) else []
        if backend == "auto":
            use_tela = _is_tela_ready(tela_url, timeout_s=0.6) or _can_auto_launch_tela(tela_url, auto_launch)
            if not use_tela:
                return ["native_model"] if (native_model is None and has_native_link) else []
        return []

    def load(
        self,
        backend: str = "auto",
        tela_url: str = "http://127.0.0.1:8765",
        auto_launch: bool = True,
        tp_devices: str = "auto",
        lora_mode: str = "auto",
        spark: str = "on",
        auto_free_vram: bool = True,
        sigma_shift_video: float = 12.0,
        sigma_shift_audio: float = 3.0,
        timeout_s: float = 600.0,
        native_model=None,
        parallel_mode: str = "auto",
        prompt=None,
        unique_id=None,
    ):
        try:
            from .rollback_17f import _install_timeline_director_hooks
            _install_timeline_director_hooks(strict=False)
        except Exception:
            pass

        if backend == "native":
            use_native = True
        elif backend == "auto":
            use_native = not (_is_tela_ready(tela_url, timeout_s=0.6) or _can_auto_launch_tela(tela_url, auto_launch))
        else:
            use_native = False
        if use_native:
            if backend == "native":
                with _MANAGED_SERVERS_LOCK:
                    if tela_url.rstrip("/") in _MANAGED_SERVERS:
                        _stop_managed_server(tela_url.rstrip("/"))
            if native_model is None:
                raise RuntimeError(
                    f"Backend resolved to 'native' (backend={backend!r}, tela_url={tela_url!r} unreachable), "
                    "but `native_model` is not connected. Wire UNETLoader (+ LoRA/Attention) to `native_model`, "
                    "or switch `backend='tela'` with `auto_launch=True`."
                )
            logger.info("[TelaBridge] Active backend: NATIVE ComfyUI MODEL (backend=%s)", backend)
            native_plan = {
                "mode": "native",
                "dit_gpu": None,
                "aux_gpu": None,
                "tp_world": 0,
                "tp_devices": tp_devices,
                "server": None,
            }
            return (native_model, f"native (mode={backend})", native_plan)

        is_managed = False
        if auto_launch:
            is_managed, _resolved_tp, expected_tp_world, split_plan = _ensure_managed_tela_serve(
                tela_url=tela_url,
                tp_devices=tp_devices,
                lora_mode=lora_mode,
                spark=spark,
                auto_free_vram=auto_free_vram,
                prompt=prompt,
                unique_id=unique_id,
                timeout_s=timeout_s,
                parallel_mode=parallel_mode,
            )
        else:
            _resolved_tp, expected_tp_world, split_plan = _resolve_tp_topology_detail(tp_devices, log=False)

        client = _register_client(TelaClient(tela_url, timeout_s=timeout_s, auto_free_vram=auto_free_vram))
        info = client.health()
        if not info.get("ready", False):
            raise RuntimeError(f"tela serve at {tela_url} is not ready yet: {info}")

        raw_tp_world = info.get("tp_world")
        actual_tp_world = int(raw_tp_world) if raw_tp_world is not None else None
        actual_tp_mode = str(info.get("tp_mode") or ("single" if actual_tp_world == 1 else "unknown"))
        raw_parallel_mode = str(info.get("parallel_mode") or "").strip().lower()
        if raw_parallel_mode in ("single", "tp2", "sp2"):
            actual_parallel_mode = raw_parallel_mode
        elif actual_tp_world is not None and actual_tp_world >= 2:
            actual_parallel_mode = "tp2"
        else:
            actual_parallel_mode = "single"
        actual_dev0 = info.get("tp_dev0")
        actual_dev1 = info.get("tp_dev1")
        actual_res0 = info.get("resident_blocks")
        actual_res1 = info.get("peer_resident_blocks")
        source_tag = "managed" if is_managed else "external"

        # Keep client GPU ownership exact so device-aware /free hook never evicts an unrelated GPU!
        owned_gpus: set[int] = set()
        if actual_dev0 is not None and int(actual_dev0) >= 0:
            owned_gpus.add(int(actual_dev0))
        if actual_tp_world is not None and actual_tp_world >= 2 and actual_dev1 is not None and int(actual_dev1) >= 0:
            owned_gpus.add(int(actual_dev1))
        if not owned_gpus:
            if _resolved_tp.isdigit():
                owned_gpus.add(int(_resolved_tp))
            else:
                owned_gpus.add(0)
        # If an active (typically external) tela serve is running on a DIFFERENT GPU than Split plan's DiT GPU,
        # never emit a conflicting Split device_plan (which could put Aux models onto the same GPU as DiT!).
        if (
            split_plan is not None
            and (actual_tp_world in (None, 1))
            and actual_dev0 is not None
            and int(actual_dev0) >= 0
            and int(actual_dev0) != int(split_plan[0])
        ):
            logger.warning(
                "[TelaBridge] WARNING: Active %s tela serve at %s is running on GPU%d, "
                "which conflicts with Split plan (DiT=GPU%d, Aux=GPU%d). "
                "Disabling Split Mode for this run (safe passthrough + /free guard) to avoid VRAM collision on GPU%d.",
                source_tag,
                tela_url,
                int(actual_dev0),
                split_plan[0],
                split_plan[1],
                int(actual_dev0),
            )
            split_plan = None

        client.gpu_indices = owned_gpus
        # Conservative Split isolation guard:
        # 1) Server DiT GPU must be confirmed (managed launch or explicit tp_dev0 from /health); never assume
        #    isolation when an external server omits GPU telemetry.
        # 2) If ANY explicit binder node exists in the graph, never short-circuit on Comfy default GPU != DiT GPU
        #    (otherwise explicit `aux_device=gpu:0` with Comfy default GPU=1 would wrongly mark isolated=True!).
        gpu_confirmed = is_managed or (actual_dev0 is not None and int(actual_dev0) >= 0)
        has_any_binder = isinstance(prompt, dict) and any(
            isinstance(v, dict)
            and str(v.get("class_type") or "") in ("TelaH3SplitDeviceBind", "SelectCLIPDevice", "SelectVAEDevice")
            for v in prompt.values()
        )
        graph_isolated = (
            _prompt_has_aux_device_binding(prompt, split_plan[0], loader_id=unique_id)
            if (split_plan is not None and has_any_binder)
            else (split_plan is not None and split_plan[0] != _comfy_default_gpu_index())
        )
        split_isolated = bool(
            split_plan is not None
            and gpu_confirmed
            and (actual_tp_world in (None, 1))
            and (split_plan[0] in owned_gpus)
            and (split_plan[1] not in owned_gpus)
            and graph_isolated
        )
        client.is_split_isolated = split_isolated

        if actual_tp_world is not None and actual_tp_world != expected_tp_world:
            logger.warning(
                "[TelaBridge] WARNING: Active %s tela serve at %s is running TP=%d (mode=%s, dev0=%s, dev1=%s), "
                "which does NOT match node tp_devices=%r (expected TP=%d). "
                "Stop the external tela serve process if you want ComfyUI to auto-launch with tp_devices=%r.",
                source_tag,
                tela_url,
                actual_tp_world,
                actual_tp_mode,
                actual_dev0,
                actual_dev1,
                tp_devices,
                expected_tp_world,
                tp_devices,
            )

        if split_plan is not None and (actual_tp_world in (None, 1)):
            iso_tag = "hot" if split_isolated else "shared-guard"
            tp_desc = f"SPLIT(dit=GPU{split_plan[0]},aux=GPU{split_plan[1]},{iso_tag})"
        elif actual_tp_world is None:
            tp_desc = f"TP=?({tp_devices})"
        elif actual_tp_world >= 2 and actual_dev0 is not None and actual_dev1 is not None:
            p_tag = "SP" if actual_parallel_mode == "sp2" else "TP"
            tp_desc = f"{p_tag}={actual_tp_world}({actual_tp_mode},gpu={actual_dev0},{actual_dev1})"
        else:
            dev_tag = f",gpu={actual_dev0}" if actual_dev0 is not None and int(actual_dev0) >= 0 else ""
            p_tag = "SP" if actual_parallel_mode == "sp2" else "TP"
            tp_desc = f"{p_tag}={actual_tp_world}({actual_tp_mode}{dev_tag})"

        if actual_res0 is not None:
            has_peer_res = (
                actual_tp_world is not None
                and actual_tp_world >= 2
                and actual_res1 is not None
                and int(actual_res1) >= 0
            )
            res_desc = f"{actual_res0}/50+{actual_res1}/50" if has_peer_res else f"{actual_res0}/50"
        else:
            res_desc = "?"

        logger.info(
            "[TelaBridge] Active backend: TELA %s (%s | res=%s | source=%s | model=%s | gpu=%s | vram_free=%s/%s MiB | spark=%s | auto_free=%s)",
            tela_url,
            tp_desc,
            res_desc,
            source_tag,
            info.get("default_model") or info.get("model"),
            info.get("gpu"),
            info.get("vram_free_mb"),
            info.get("vram_total_mb"),
            spark,
            auto_free_vram,
        )

        load_device = comfy.model_management.get_torch_device()
        offload_device = comfy.model_management.unet_offload_device()

        model_config = comfy.supported_models.MiniMaxH3(
            {
                "image_model": "minimax_h3",
                "sigma_shift_video": float(sigma_shift_video),
                "sigma_shift_audio": float(sigma_shift_audio),
            }
        )
        model_config.sampling_settings = {
            "shift": float(sigma_shift_video),
            "audio_shift": float(sigma_shift_audio),
        }
        model_config.set_inference_dtype(torch.bfloat16, None)

        base_model = comfy.model_base.MiniMaxH3(
            model_config,
            device=offload_device,
            unet_model=TelaRemoteMiniMaxH3Model,
        )
        base_model.diffusion_model._tela_client = client
        base_model.diffusion_model._tela_spark = spark

        patcher = TelaRemoteModelPatcher(base_model, load_device=load_device, offload_device=offload_device)
        label = f"tela ({info.get('gpu') or tela_url}, {tp_desc}, res={res_desc}, spark={spark})"
        if split_plan is not None and (actual_tp_world in (None, 1)):
            plan_mode = "split"
            plan_dit = int(split_plan[0])
            plan_aux = int(split_plan[1])
        elif actual_tp_world is not None and actual_tp_world >= 2:
            plan_mode = "sp2" if actual_parallel_mode == "sp2" else "tp"
            plan_dit = int(actual_dev0) if actual_dev0 is not None and int(actual_dev0) >= 0 else 0
            plan_aux = None
        else:
            plan_mode = "single"
            plan_dit = int(actual_dev0) if actual_dev0 is not None and int(actual_dev0) >= 0 else 0
            plan_aux = None
        device_plan = {
            "mode": plan_mode,
            "parallel_mode": actual_parallel_mode,
            "dit_gpu": plan_dit,
            "aux_gpu": plan_aux,
            "tp_world": int(actual_tp_world) if actual_tp_world is not None else int(expected_tp_world),
            "tp_devices": tp_devices,
            "server": tela_url.rstrip("/"),
            "split_isolated": split_isolated,
        }

        def _set_split_isolation(flag: bool) -> None:
            val = bool(flag)
            client.is_split_isolated = val
            device_plan["split_isolated"] = val

        device_plan["_set_split_isolation"] = _set_split_isolation
        return (patcher, label, device_plan)


class TelaBridgeFreeVRAM:
    """Explicitly park `tela serve` VRAM via POST /free (renamed to avoid upstream collision)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tela_url": ("STRING", {"default": "http://127.0.0.1:8765"}),
            },
            "optional": {
                "passthrough": ("*",),
            },
        }

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("passthrough",)
    FUNCTION = "free"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    def free(self, tela_url: str, passthrough=None):
        cli = _register_client(
            TelaClient(tela_url, auto_free_vram=False, initial_resident=False),
            update_policy=False,
        )
        cli.free_vram()
        return (passthrough,)


def _parse_safetensors_meta(data: bytes) -> dict[str, Any]:
    if len(data) < 8:
        return {}
    try:
        hdr_len = struct.unpack_from("<Q", data, 0)[0]
        if hdr_len == 0 or 8 + hdr_len > len(data):
            return {}
        hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
        meta = hdr.get("__metadata__")
        return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def _load_safetensors_tensor_zerocopy(
    buf: bytearray | bytes,
    key: str,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Parse safetensors header and wrap a single tensor over `buf` with strict validation."""
    buf_len = len(buf)
    if buf_len < 8:
        raise ValueError(f"safetensors payload truncated ({buf_len} bytes)")
    hdr_len = struct.unpack_from("<Q", buf, 0)[0]
    data_base = 8 + hdr_len
    if hdr_len == 0 or data_base > buf_len:
        raise ValueError(f"safetensors invalid header length {hdr_len} (payload {buf_len} bytes)")
    hdr = json.loads(bytes(memoryview(buf)[8:data_base]).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError("safetensors header must be a JSON object")
    meta = hdr.get("__metadata__", {})
    if not isinstance(meta, dict):
        meta = {}
    info = hdr.get(key)
    if not isinstance(info, dict):
        return meta, None
    dtype_map = {
        "U8": (torch.uint8, 1),
        "F32": (torch.float32, 4),
        "F16": (torch.float16, 2),
        "BF16": (torch.bfloat16, 2),
    }
    dt_pair = dtype_map.get(str(info.get("dtype", "")))
    if dt_pair is None or not isinstance(buf, bytearray):
        return meta, st_load_bytes(bytes(buf)).get(key)
    dt, itemsize = dt_pair
    raw_shape = info.get("shape")
    raw_offs = info.get("data_offsets")
    if not isinstance(raw_shape, list) or not isinstance(raw_offs, list) or len(raw_offs) != 2:
        raise ValueError(f"safetensors malformed tensor descriptor for {key!r}")
    shape = [int(x) for x in raw_shape]
    if any(d < 0 for d in shape):
        raise ValueError(f"safetensors negative dimension in shape {shape} for {key!r}")
    start_off, end_off = int(raw_offs[0]), int(raw_offs[1])
    if start_off < 0 or end_off < start_off or data_base + end_off > buf_len:
        raise ValueError(
            f"safetensors invalid data_offsets [{start_off}, {end_off}] for {key!r} (data_size={buf_len - data_base})"
        )
    nbytes = end_off - start_off
    numel = 1
    for d in shape:
        numel *= d
    expected_bytes = numel * itemsize
    if nbytes != expected_bytes:
        raise ValueError(
            f"safetensors byte length mismatch for {key!r}: got {nbytes}, expected {expected_bytes} (shape={shape}, dtype={info.get('dtype')})"
        )
    if nbytes == 0:
        return meta, torch.empty(shape, dtype=dt)
    t = torch.frombuffer(buf, dtype=dt, count=numel, offset=data_base + start_off).view(*shape)
    return meta, t


class _TelaRemoteVAEProxy:
    """Drop-in ComfyUI VAE wrapper that routes 5D H3 video latents to `tela serve` `/v1/h3/vae_decode`.

    Delegates `.encode()`, non-video latents, still (`T == 1`), and all other attributes transparently
    to the wrapped native ComfyUI `VAE`, with optional automatic fallback on remote errors.
    """

    _PROXY_ATTRS = frozenset({"_native_vae", "_client", "_enabled", "_return_dtype", "_fallback_to_native"})

    def __init__(
        self,
        native_vae: Any,
        client: Any,
        *,
        enabled: bool = True,
        return_dtype: str = "u8",
        fallback_to_native: bool = True,
    ):
        object.__setattr__(self, "_native_vae", native_vae)
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_enabled", bool(enabled))
        object.__setattr__(
            self,
            "_return_dtype",
            "f32" if str(return_dtype).strip().lower() in ("f32", "float32") else "u8",
        )
        object.__setattr__(self, "_fallback_to_native", bool(fallback_to_native))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._native_vae, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._PROXY_ATTRS or "_native_vae" not in self.__dict__:
            object.__setattr__(self, name, value)
        else:
            setattr(self._native_vae, name, value)

    def clone(self) -> "_TelaRemoteVAEProxy":
        native_clone = self._native_vae.clone() if hasattr(self._native_vae, "clone") else copy.copy(self._native_vae)
        return _TelaRemoteVAEProxy(
            native_clone,
            self._client,
            enabled=self._enabled,
            return_dtype=self._return_dtype,
            fallback_to_native=self._fallback_to_native,
        )

    def _can_remote_decode(self, samples_in: Any, vae_options: Any) -> bool:
        if not self._enabled:
            return False
        if vae_options:
            return False
        if not isinstance(samples_in, torch.Tensor):
            return False
        if getattr(samples_in, "is_nested", False):
            return False
        if samples_in.ndim != 5:
            return False
        b, c, t, h, w = (int(x) for x in samples_in.shape)
        return b >= 1 and c == 24 and t >= 2 and h >= 1 and w >= 1

    def _call_native_decode(self, samples_in: Any, vae_options: dict[str, Any]) -> Any:
        if vae_options:
            return self._native_vae.decode(samples_in, vae_options=vae_options)
        return self._native_vae.decode(samples_in)

    def decode(self, samples_in: Any, vae_options: dict[str, Any] = {}) -> Any:
        if not self._can_remote_decode(samples_in, vae_options):
            return self._call_native_decode(samples_in, vae_options)

        b = int(samples_in.shape[0])
        t0 = time.perf_counter()
        try:
            batch_frames: list[torch.Tensor] = []
            last_meta: dict[str, Any] = {}
            for bi in range(b):
                lat_cpu = samples_in[bi : bi + 1].detach().to(device="cpu", dtype=torch.float32).contiguous()
                req_bytes = st_save_bytes(
                    {"latent": lat_cpu},
                    metadata={"return_dtype": self._return_dtype},
                )
                raw_fn = getattr(self._client, "vae_decode_raw", None)
                if raw_fn is not None:
                    resp_buf = raw_fn(req_bytes)
                    last_meta, frames = _load_safetensors_tensor_zerocopy(resp_buf, "frames")
                else:
                    resp_bytes = self._client.vae_decode(req_bytes)
                    last_meta = _parse_safetensors_meta(resp_bytes)
                    frames = st_load_bytes(resp_bytes).get("frames")
                if frames is None or frames.ndim != 4 or int(frames.shape[-1]) != 3:
                    raise RuntimeError(
                        f"unexpected /v1/h3/vae_decode frames shape={None if frames is None else tuple(frames.shape)}"
                    )
                if frames.dtype == torch.uint8:
                    frames_f32 = frames.to(dtype=torch.float32).div_(255.0)
                elif frames.dtype == torch.float32:
                    frames_f32 = frames if frames.is_contiguous() else frames.contiguous()
                else:
                    frames_f32 = frames.to(dtype=torch.float32)
                batch_frames.append(frames_f32.unsqueeze(0))

            out = batch_frames[0] if len(batch_frames) == 1 else torch.cat(batch_frames, dim=0)
            out_dev = getattr(self._native_vae, "output_device", None)
            if out_dev is not None and out.device != out_dev:
                out = out.to(device=out_dev)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "[TelaBridge] Remote VAE decode OK: shape=%s -> %s parallel=%s server_ms=%s wall_ms=%.1f dtype=%s",
                tuple(int(x) for x in samples_in.shape),
                tuple(int(x) for x in out.shape),
                last_meta.get("parallel", "?"),
                last_meta.get("elapsed_ms", "?"),
                wall_ms,
                self._return_dtype,
            )
            return out
        except Exception as exc:
            if not self._fallback_to_native:
                raise
            logger.warning(
                "[TelaBridge] Remote /v1/h3/vae_decode failed (%s); falling back to native ComfyUI VAE",
                exc,
            )
            return self._call_native_decode(samples_in, vae_options)


class TelaH3RemoteVAEProxy:
    """Wrap ComfyUI's native H3 Video VAE to accelerate `vae.decode()` via `tela serve` `/v1/h3/vae_decode`.

    Drop-in compatible with both standard `VAEDecode` and `TimelineDirector`'s `MiniMaxH3SegmentVideoArchive`.
    Automatically executes 2-GPU temporal parallel INT8 Video VAE decode when `tela serve` runs on 2 physical GPUs.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "tela_url": ("STRING", {"default": "http://127.0.0.1:8765"}),
            },
            "optional": {
                "device_plan": ("TELA_DEVICE_PLAN",),
                "enabled": ("BOOLEAN", {"default": True}),
                "return_dtype": (["u8", "f32"], {"default": "u8"}),
                "fallback_to_native": ("BOOLEAN", {"default": True}),
                "bypass_in_split_mode": ("BOOLEAN", {"default": True}),
                "timeout_s": ("FLOAT", {"default": 600.0, "min": 10.0, "max": 3600.0, "step": 10.0}),
            },
        }

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "wrap"
    CATEGORY = "MiniMax H3 / Tela Bridge"

    @classmethod
    def IS_CHANGED(
        cls,
        vae,
        tela_url: str,
        device_plan=None,
        enabled: bool = True,
        return_dtype: str = "u8",
        fallback_to_native: bool = True,
        bypass_in_split_mode: bool = True,
        timeout_s: float = 600.0,
    ):
        plan_mode = device_plan.get("mode") if isinstance(device_plan, dict) else None
        plan_srv = device_plan.get("server") if isinstance(device_plan, dict) else None
        plan_iso = bool(device_plan.get("split_isolated")) if isinstance(device_plan, dict) else None
        return (
            str(tela_url).strip(),
            plan_mode,
            plan_srv,
            plan_iso,
            bool(enabled),
            str(return_dtype),
            bool(fallback_to_native),
            bool(bypass_in_split_mode),
            float(timeout_s),
        )

    def wrap(
        self,
        vae,
        tela_url: str,
        device_plan=None,
        enabled: bool = True,
        return_dtype: str = "u8",
        fallback_to_native: bool = True,
        bypass_in_split_mode: bool = True,
        timeout_s: float = 600.0,
    ):
        if not enabled:
            return (vae,)
        if isinstance(device_plan, dict):
            if device_plan.get("mode") == "native":
                logger.info("[TelaBridge] Remote VAE proxy bypassed (device_plan mode=native)")
                return (vae,)
            if bypass_in_split_mode and device_plan.get("mode") == "split" and device_plan.get("split_isolated"):
                logger.info(
                    "[TelaBridge] Remote VAE proxy bypassed in isolated Split Mode "
                    "(preserving Aux GPU native VAE and Main GPU hot DiT)"
                )
                return (vae,)
        eff_url = (
            str(device_plan["server"]).strip()
            if isinstance(device_plan, dict) and device_plan.get("server")
            else str(tela_url).strip()
        )
        # Register dormant client (is_resident=False, auto_free_vram=False, update_policy=False)
        # so executing VAE Proxy before Loader never triggers premature POST /free or clobbers Loader policy.
        client = _register_client(
            TelaClient(eff_url, timeout_s=float(timeout_s), auto_free_vram=False, initial_resident=False),
            update_policy=False,
        )
        proxy = _TelaRemoteVAEProxy(
            vae,
            client,
            enabled=True,
            return_dtype=return_dtype,
            fallback_to_native=fallback_to_native,
        )
        return (proxy,)
