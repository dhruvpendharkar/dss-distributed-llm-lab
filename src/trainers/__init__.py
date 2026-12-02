"""Generic PyTorch FSDP trainers for SFT, GRPO (RLVR), and PPO.

Note on lazy imports
--------------------
Club members run `modal run starters/...` from laptops that only need `modal` installed (NOT
PyTorch or CUDA!). Keeping `config` eager and torch-backed trainer classes lazily imported
via PEP 562 `__getattr__` ensures `from src.trainers.config import SFTConfig` works cleanly
on any local machine without requiring a local PyTorch installation.
"""

from __future__ import annotations

from typing import Any

from .config import BaseTrainerConfig, DistributedConfig, GRPOConfig, PPOConfig, SFTConfig

__all__ = [
    "BaseFSDPTrainer",
    "BaseTrainerConfig",
    "CausalLMWithValueHead",
    "DistributedConfig",
    "GRPOConfig",
    "GRPOTrainer",
    "PPOConfig",
    "PPOTrainer",
    "SFTConfig",
    "SFTTrainer",
    "compute_gae",
    "compute_group_advantages",
    "compute_grpo_loss",
    "compute_ppo_losses",
]

_LAZY_MAP = {
    "BaseFSDPTrainer": (".base", "BaseFSDPTrainer"),
    "SFTTrainer": (".sft", "SFTTrainer"),
    "GRPOTrainer": (".grpo", "GRPOTrainer"),
    "compute_group_advantages": (".grpo", "compute_group_advantages"),
    "compute_grpo_loss": (".grpo", "compute_grpo_loss"),
    "CausalLMWithValueHead": (".ppo", "CausalLMWithValueHead"),
    "PPOTrainer": (".ppo", "PPOTrainer"),
    "compute_gae": (".ppo", "compute_gae"),
    "compute_ppo_losses": (".ppo", "compute_ppo_losses"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        import importlib

        mod_name, attr_name = _LAZY_MAP[name]
        module = importlib.import_module(mod_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
