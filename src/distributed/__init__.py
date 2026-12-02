"""Distributed PyTorch FSDP utilities (lazily imported so local Modal CLI needs no torch)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DistInfo",
    "apply_activation_checkpointing_to_fsdp",
    "cleanup_distributed",
    "get_dist_info",
    "init_distributed",
    "is_main_process",
    "resolve_sharding_strategy",
    "save_fsdp_hf_checkpoint",
    "wrap_model_fsdp",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import fsdp_utils

        return getattr(fsdp_utils, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
