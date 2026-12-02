"""Intermediate Template: Configurable FSDP GRPO + Custom RLVR Reward on Modal.

How to use this template
------------------------
1. Customize `custom_rlvr_reward(...)` below to experiment with reward shaping (length penalty,
   reasoning step bonuses, stricter formatting, or a completely new verifiable domain!).
2. Adjust `USER_GRPO_CONFIG` (model, group_size, kl_coef, FSDP sharding, etc.).
3. Run:

    modal run intermediate/custom_grpo_template.py
"""

from __future__ import annotations

import modal

from modal_infra.images import build_training_image
from modal_infra.launcher import launch_single_node_torchrun
from modal_infra.storage import CHECKPOINTS_MOUNT, VOLUME_MOUNTS, get_optional_secrets
from src.rewards.math_verifier import format_reward, math_accuracy_reward
from src.trainers.config import DistributedConfig, GRPOConfig

# ===========================================================================
# >>> USER TRAINING CONFIGURATION & CUSTOM REWARD FUNCTION (Edit Here!) <<<
# ===========================================================================

RUN_NAME = "custom-grpo-rlvr-experiment"
GPU_SPEC = "L40S:2"
USE_HF_SECRET = False
USE_WANDB_SECRET = False


def custom_rlvr_reward(
    completions: list[str],
    ground_truths: list[str],
) -> list[float]:
    """Example custom RLVR reward function — modify this to test reward hypotheses!

    In this example, we combine:
      - Exact math correctness (+1.0)
      - Structured `<think>...</think><answer>...</answer>` formatting (+0.15)
      - Mild conciseness bonus (+0.05 if reasoning is between 40 and 1200 chars to discourage
        degenerate empty answers or runaway repetition loops)
    """
    acc_scores = math_accuracy_reward(completions, ground_truths)
    fmt_scores = format_reward(completions, ground_truths)

    rewards: list[float] = []
    for text, acc, fmt in zip(completions, acc_scores, fmt_scores):
        length_bonus = 0.05 if 40 <= len(text) <= 1200 else 0.0
        rewards.append(1.0 * acc + 0.15 * fmt + length_bonus)
    return rewards


USER_GRPO_CONFIG = GRPOConfig(
    # Tip: point to an SFT checkpoint on the Modal Volume, e.g.:
    #   "/checkpoints/qwen25-1.5b-sft-gsm8k/final"
    model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
    output_dir=f"{CHECKPOINTS_MOUNT}/{RUN_NAME}",
    dataset_name="openai/gsm8k",
    dataset_config="main",
    max_train_samples=None,
    # GRPO rollout & optimization knobs
    total_steps=80,
    prompts_per_rank_per_step=2,
    group_size=4,  # G: completions sampled per prompt (try 4, 8, or 16!)
    max_new_tokens=512,
    temperature=0.8,
    top_p=0.95,
    learning_rate=1e-6,
    kl_coef=0.04,  # Higher = stay closer to reference model; 0.0 = pure RLVR (DAPO-style)
    clip_eps=0.2,
    ppo_epochs=1,
    mini_batch_size=4,
    # Logging & checkpointing
    log_every=2,
    save_every=40,
    wandb_project="club-llm-lab" if USE_WANDB_SECRET else None,
    run_name=RUN_NAME,
    # Distributed FSDP settings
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
# Mount `intermediate` too so `torchrun` workers can import `custom_rlvr_reward` directly!
image = build_training_image(extra_local_modules=("intermediate",))


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes=VOLUME_MOUNTS,
    secrets=get_optional_secrets(use_hf_secret=USE_HF_SECRET, use_wandb_secret=USE_WANDB_SECRET),
    timeout=60 * 60 * 4,
)
def run_training(config_dict: dict) -> str:
    cfg = GRPOConfig.from_dict(config_dict)
    return launch_single_node_torchrun(
        algo="grpo",
        config=cfg,
        # Dynamically passes YOUR custom reward function above into the FSDP GRPOTrainer!
        reward_fn_spec="intermediate.custom_grpo_template:custom_rlvr_reward",
    )


@app.local_entrypoint()
def main() -> None:
    payload = USER_GRPO_CONFIG.__dict__ | {"distributed": USER_GRPO_CONFIG.distributed.__dict__}
    ckpt = run_training.remote(payload)
    print(f"Finished custom GRPO + RLVR! Checkpoint saved at: {ckpt}")
