"""Starter 03: Distributed FSDP PPO (Actor-Critic + GAE) on GSM8K using Modal.

What you will learn in this script
----------------------------------
Compare this side-by-side with Starter 02 (`02_grpo_rlvr_gsm8k.py`):
  - PPO attaches a learned token-level Value Head `V(s_t)` (`CausalLMWithValueHead`)
    to estimate expected future rewards at every generated token.
  - Token rewards combine `-kl_coef * KL_t` at each token with the verifiable GSM8K math
    reward at the final token, then run Generalized Advantage Estimation (GAE).
  - The FSDP-wrapped Actor-Critic optimizes both the clipped policy objective AND clipped
    value function loss (`vf_coef * vf_loss`) over `ppo_epochs` passes.

Quickstart
----------
    modal run starters/03_ppo_gsm8k.py

    # Fast smoke test:
    modal run starters/03_ppo_gsm8k.py --model-name Qwen/Qwen2.5-0.5B-Instruct --total-steps 15 --max-new-tokens 256
"""

from __future__ import annotations

import modal

from modal_infra.images import build_training_image
from modal_infra.launcher import launch_single_node_torchrun
from modal_infra.storage import CHECKPOINTS_MOUNT, VOLUME_MOUNTS, get_optional_secrets
from src.trainers.config import DistributedConfig, PPOConfig

app = modal.App("club-starter-03-fsdp-ppo")
image = build_training_image()
GPU_SPEC = "L40S:2"


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes=VOLUME_MOUNTS,
    secrets=get_optional_secrets(use_hf_secret=False, use_wandb_secret=False),
    timeout=60 * 60 * 3,
)
def train_ppo_remote(config_dict: dict) -> str:
    """Runs inside the 2-GPU Modal container and launches distributed FSDP PPO."""
    cfg = PPOConfig.from_dict(config_dict)
    return launch_single_node_torchrun(algo="ppo", config=cfg)


@app.local_entrypoint()
def main(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    run_name: str = "qwen25-1.5b-ppo-gsm8k",
    sharding_strategy: str = "FULL_SHARD",
    total_steps: int = 60,
    prompts_per_rank: int = 4,
    max_new_tokens: int = 384,
    learning_rate: float = 1e-6,
    kl_coef: float = 0.05,
    vf_coef: float = 0.5,
) -> None:
    """Submit a distributed FSDP PPO training run on GSM8K to Modal."""
    cfg = PPOConfig(
        model_name_or_path=model_name,
        output_dir=f"{CHECKPOINTS_MOUNT}/{run_name}",
        total_steps=total_steps,
        prompts_per_rank_per_step=prompts_per_rank,
        max_new_tokens=max_new_tokens,
        learning_rate=learning_rate,
        kl_coef=kl_coef,
        vf_coef=vf_coef,
        log_every=2,
        save_every=30,
        run_name=run_name,
        distributed=DistributedConfig(
            sharding_strategy=sharding_strategy,
            bf16=True,
            activation_checkpointing=True,
        ),
    )

    print(f"Submitting FSDP PPO job '{run_name}' on Modal ({GPU_SPEC})...")
    final_ckpt = train_ppo_remote.remote(cfg.__dict__ | {"distributed": cfg.distributed.__dict__})
    print("\nPPO complete!")
    print(f"Saved HuggingFace checkpoint on Modal Volume at: {final_ckpt}")
    print("\nEvaluate your PPO model with Tensor-Parallel vLLM:")
    print(f"  modal run starters/04_vllm_eval_and_serve.py --model-path {final_ckpt}")
