"""ComfyUI-Tela-H3-Bridge: Zero-VRAM Dual-GPU Tela Model Bridge + Native 17-Frame Lossless Rollback.

Works cleanly with unmodified upstream `Songssx/ComfyUI-MiniMaxH3-TimelineDirector`
and standard ComfyUI MiniMax H3 workflows.
"""

from .bidirectional_bridge import (
    MiniMaxH3BidirectionalBridgePrepare,
    MiniMaxH3BidirectionalBridgeSplice,
    MiniMaxH3LatentContinueBridge,
)
from .canvas_bridge import MiniMaxH3CanvasBridge, MiniMaxH3TailLatentCache
from .rollback_17f import (
    MiniMaxH3Archive17F,
    MiniMaxH3Rollback17F,
    MiniMaxH3RollbackContinuePlan,
    register_http_rollback_route,
)
from .split_device import TelaH3SplitDeviceBind
from .tela_bridge import TelaBridgeFreeVRAM, TelaH3RemoteModelLoader, TelaH3RemoteVAEProxy

register_http_rollback_route()

NODE_CLASS_MAPPINGS = {
    "TelaH3RemoteModelLoader": TelaH3RemoteModelLoader,
    "TelaH3RemoteVAEProxy": TelaH3RemoteVAEProxy,
    "TelaBridgeFreeVRAM": TelaBridgeFreeVRAM,
    "TelaH3SplitDeviceBind": TelaH3SplitDeviceBind,
    "MiniMaxH3Archive17F": MiniMaxH3Archive17F,
    "MiniMaxH3Rollback17F": MiniMaxH3Rollback17F,
    "MiniMaxH3RollbackContinuePlan": MiniMaxH3RollbackContinuePlan,
    "MiniMaxH3LatentContinueBridge": MiniMaxH3LatentContinueBridge,
    "MiniMaxH3BidirectionalBridgePrepare": MiniMaxH3BidirectionalBridgePrepare,
    "MiniMaxH3BidirectionalBridgeSplice": MiniMaxH3BidirectionalBridgeSplice,
    "MiniMaxH3CanvasBridge": MiniMaxH3CanvasBridge,
    "MiniMaxH3TailLatentCache": MiniMaxH3TailLatentCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaH3RemoteModelLoader": "MiniMax H3 Backend Switch (Auto / Tela 2-GPU TP/SP / Split / Native)",
    "TelaH3RemoteVAEProxy": "MiniMax H3 Remote Video VAE Proxy (Tela INT8 / 2-GPU Parallel)",
    "TelaBridgeFreeVRAM": "Tela Bridge Free VRAM (/free)",
    "TelaH3SplitDeviceBind": "MiniMax H3 Split GPU Binder (CLIP & VAE -> Aux GPU)",
    "MiniMaxH3Archive17F": "MiniMax H3 Full-Latent Archive (17f Rollback)",
    "MiniMaxH3Rollback17F": "MiniMax H3 17-Frame Latent Rollback",
    "MiniMaxH3RollbackContinuePlan": "MiniMax H3 Inject Rollback Latent -> Director Plan",
    "MiniMaxH3LatentContinueBridge": "MiniMax H3 续接与前后拼接 (17帧回退 / 双向纯潜空间)",
    "MiniMaxH3BidirectionalBridgePrepare": "MiniMax H3 Bidirectional Pure-Latent Bridge (Prepare)",
    "MiniMaxH3BidirectionalBridgeSplice": "MiniMax H3 Bidirectional Pure-Latent Bridge (Splice)",
    "MiniMaxH3CanvasBridge": "MiniMax H3 Canvas Bridge (2-Pass)",
    "MiniMaxH3TailLatentCache": "MiniMax H3 Tail Latent Cache (22f LRU)",
}

WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
