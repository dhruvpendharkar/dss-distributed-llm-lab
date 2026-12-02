"""Intermediate Template: Configurable FSDP PPO (Actor-Critic + GAE) on Modal.

How to use this template
------------------------
Edit `USER_PPO_CONFIG` (and optionally `custom_ppo_reward`) to experiment with PPO
hyperparameters like GAE lambda, KL coefficient, value function loss weight, or clipping:

    modal run intermediate/custom_ppo_template.py
"""

from __future__ import annotations

import modal

from modal_infra.images import build_training_image
from modal_infra.launcher import launch_single_node_torchrun
from modal_infra.storage import CHECKPOINTS_MOUNT, VOLUME_MOUNTS, get_optional_secrets
from src.rewards.math_verifier import format_reward, math_accuracy_reward
from src.trainers.config import DistributedConfig, PPOConfig

# ===========================================================================
# >>> USER TRAINING CONFIGURATION (Edit this section for your experiment!) <<<
# ===========================================================================

RUN_NAME = "custom-ppo-experiment"
GPU_SPEC = "L40S:2"
USE_HF_SECRET = False
USE_WANDB_SECRET = False


def custom_ppo_reward(
    completions: list[str],
    ground_truths: list[str],
) -> list[float]:
    """Terminal verifiable reward placed on the final token of each PPO trajectory."""
    acc_scores = math_accuracy_reward(completions, ground_truths)
    fmt_scores = format_reward(completions, ground_truths)
    return [1.0 * a + 0.15 * f for a, f in zip(acc_scores, fmt_scores)]


USER_PPO_CONFIG = PPOConfig(
    model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
    output_dir=f"{CHECKPOINTS_MOUNT}/{RUN_NAME}",
    dataset_name="openai/gsm8k",
    dataset_config="main",
    # PPO rollout & Actor-Critic hyperparameters
    total_steps=80,
    prompts_per_rank_per_step=4,
    max_new_tokens=512,
    temperature=0.8,
    top_p=0.95,
    learning_rate=1e-6,
    kl_coef=0.05,  # Token-level KL penalty subtracted at every step before GAE
    clip_eps=0.2,  # Policy ratio clip range [1 - eps, 1 + eps]
    value_clip_eps=0.2,  # Value head clip range to prevent critic divergence
    vf_coef=0.5,  # Weight on critic value MSE loss
    gamma=1.0,  # Discount factor (1.0 is standard for finite-horizon LLM RL)
    gae_lambda=0.95,  # Bias-variance tradeoff in GAE (1.0 = Monte Carlo, 0.0 = TD(0))
    ppo_epochs=2,
    mini_batch_size=4,
    log_every=2,
    save_every=40,
    wandb_project="club-llm-lab" if USE_WANDB_SECRET else None,
    run_name=RUN_NAME,
    distributed=DistributedConfig(
        sharding_strategy="FULL_SHARD",
        bf16=True,
        activation_checkpointing=True,
        seed=42,
    ),
)

# ===========================================================================
# Pre-Wired Modal Infrastructure (No edits needed)
# ===========================================================================
app = modal.App(f"club-intermediate-{RUN_NAME}")
image = build_training_image(extra_local_modules=("intermediate",))


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes=VOLUME_MOUNTS,
    secrets=get_optional_secrets(use_hf_secret=USE_HF_SECRET, use_wandb_secret=USE_WANDB_SECRET),
    timeout=60 * 60 * 4,
)
def run_training(config_dict: dict) -> str:
    cfg = PPOConfig.from_dict(config_dict)
    return launch_single_node_torchrun(
        algo="ppo",
        config=cfg,
        reward_fn_spec="intermediate.custom_ppo_template:custom_ppo_reward",
    )


@app.local_entrypoint()
def main() -> None:
    payload = USER_PPO_CONFIG.__dict__ | {"distributed": USER_PPO_CONFIG.distributed.__dict__}
    ckpt = run_training.remote(payload)
    print(f"Finished custom PPO! Checkpoint saved at: {ckpt}")
