"""Typed training configurations shared across Starters, Intermediate templates, and Trainers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DistributedConfig:
    """Controls PyTorch FSDP parallelism and memory optimization."""

    # Sharding strategy: "FULL_SHARD" (ZeRO-3), "SHARD_GRAD_OP" (ZeRO-2),
    # "HYBRID_SHARD" (FSDP intra-node + DDP inter-node), or "NO_SHARD" (DDP)
    sharding_strategy: str = "FULL_SHARD"
    bf16: bool = True
    activation_checkpointing: bool = True
    cpu_offload: bool = False
    seed: int = 42


@dataclass
class BaseTrainerConfig:
    """Shared fields across SFT, GRPO, and PPO trainers."""

    model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    output_dir: str = "/checkpoints/run"
    dataset_name: str = "openai/gsm8k"
    dataset_config: str = "main"
    max_train_samples: int | None = None
    max_eval_samples: int | None = 128

    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0

    log_every: int = 5
    save_every: int = 200
    wandb_project: str | None = None
    run_name: str | None = None

    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2))
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        data = dict(data)
        dist_data = data.pop("distributed", {})
        dist_cfg = (
            dist_data if isinstance(dist_data, DistributedConfig) else DistributedConfig(**dist_data)
        )
        return cls(distributed=dist_cfg, **data)

    @classmethod
    def from_json(cls, path: str | Path):
        raw = json.loads(Path(path).read_text())
        return cls.from_dict(raw)


@dataclass
class SFTConfig(BaseTrainerConfig):
    """Configuration for Distributed FSDP Supervised Fine-Tuning (SFT)."""

    num_epochs: int = 2
    max_steps: int | None = None
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 1024


@dataclass
class GRPOConfig(BaseTrainerConfig):
    """Configuration for Distributed FSDP GRPO + RLVR.

    Key GRPO hyperparameters:
      - `group_size` (G): Number of rollouts sampled per prompt. Larger G yields lower-variance
        group advantage baselines at the cost of more rollout compute.
      - `kl_coef` (beta): KL penalty weight keeping the policy close to the frozen reference model.
      - `clip_eps`: PPO-style ratio clipping bound (e.g., 0.2).
      - `ppo_epochs`: Number of gradient updates per batch of on-policy rollouts.
    """

    learning_rate: float = 1e-6
    total_steps: int = 100
    prompts_per_rank_per_step: int = 2
    group_size: int = 4
    max_new_tokens: int = 512
    temperature: float = 0.8
    top_p: float = 0.95

    kl_coef: float = 0.04
    clip_eps: float = 0.2
    ppo_epochs: int = 1
    mini_batch_size: int = 4

    accuracy_reward_weight: float = 1.0
    format_reward_weight: float = 0.15


@dataclass
class PPOConfig(BaseTrainerConfig):
    """Configuration for Distributed FSDP PPO (Actor + Critic Value Head + Reference Model).

    Unlike GRPO (which estimates advantages using a group mean over G rollouts per prompt),
    PPO trains a learned Value Head V(s_t) alongside the policy and computes token-level
    Generalized Advantage Estimation (GAE).
    """

    learning_rate: float = 1e-6
    total_steps: int = 100
    prompts_per_rank_per_step: int = 4
    max_new_tokens: int = 512
    temperature: float = 0.8
    top_p: float = 0.95

    # PPO & GAE hyperparameters
    kl_coef: float = 0.05
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    vf_coef: float = 0.5
    gamma: float = 1.0
    gae_lambda: float = 0.95
    ppo_epochs: int = 2
    mini_batch_size: int = 4

    accuracy_reward_weight: float = 1.0
    format_reward_weight: float = 0.15
