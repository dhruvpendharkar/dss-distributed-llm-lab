"""Starter 02: Distributed FSDP GRPO + RLVR (Verifiable Math Rewards) on GSM8K using Modal.

What you will learn in this script
----------------------------------
1. How Group Relative Policy Optimization (GRPO) trains a reasoning LLM with Reinforcement
   Learning from Verifiable Rewards (RLVR) — NO learned reward model and NO critic network!
2. How both the trainable Policy AND frozen Reference Model are FSDP-sharded across 2 GPUs.
3. How each GPU generates on-policy rollout groups (`group_size=4`) in parallel, scores them
   with our exact numeric math verifier (`src/rewards/math_verifier.py`), and syncs gradients
   via FSDP `ReduceScatter`.
4. How a Modal Volume lets you seamlessly chain Starter 01 (SFT) -> Starter 02 (GRPO) ->
   Starter 04 (vLLM evaluation)!

Quickstart
----------
    # Option A: Run GRPO directly from the base Qwen2.5-1.5B-Instruct model
    modal run starters/02_grpo_rlvr_gsm8k.py

    # Option B: Run GRPO starting from your Starter 01 SFT checkpoint on the Modal Volume!
    modal run starters/02_grpo_rlvr_gsm8k.py --model-name /checkpoints/qwen25-1.5b-sft-gsm8k/final

    # Fast smoke test (~3 mins):
    modal run starters/02_grpo_rlvr_gsm8k.py --model-name Qwen/Qwen2.5-0.5B-Instruct --total-steps 15 --max-new-tokens 256
"""

from __future__ import annotations

import modal

from modal_infra.images import build_training_image
from modal_infra.launcher import launch_single_node_torchrun
from modal_infra.storage import CHECKPOINTS_MOUNT, VOLUME_MOUNTS, get_optional_secrets
from src.trainers.config import DistributedConfig, GRPOConfig

app = modal.App("club-starter-02-fsdp-grpo-rlvr")
image = build_training_image()

# 2x L40S (48 GB each) comfortably holds FSDP-sharded Policy + Reference + KV cache rollouts
GPU_SPEC = "L40S:2"


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes=VOLUME_MOUNTS,
    secrets=get_optional_secrets(use_hf_secret=False, use_wandb_secret=False),
    timeout=60 * 60 * 3,
)
def train_grpo_remote(config_dict: dict) -> str:
    """Runs inside the 2-GPU Modal container and launches distributed FSDP GRPO + RLVR."""
    cfg = GRPOConfig.from_dict(config_dict)
    return launch_single_node_torchrun(algo="grpo", config=cfg)


@app.local_entrypoint()
def main(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    run_name: str = "qwen25-1.5b-grpo-rlvr-gsm8k",
    sharding_strategy: str = "FULL_SHARD",
    total_steps: int = 60,
    prompts_per_rank: int = 2,
    group_size: int = 4,
    max_new_tokens: int = 384,
    learning_rate: float = 1e-6,
    kl_coef: float = 0.04,
) -> None:
    """Submit a distributed GRPO + RLVR training run on GSM8K to Modal."""
    cfg = GRPOConfig(
        model_name_or_path=model_name,
        output_dir=f"{CHECKPOINTS_MOUNT}/{run_name}",
        total_steps=total_steps,
        prompts_per_rank_per_step=prompts_per_rank,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        learning_rate=learning_rate,
        kl_coef=kl_coef,
        log_every=2,
        save_every=30,
        run_name=run_name,
        distributed=DistributedConfig(
            sharding_strategy=sharding_strategy,
            bf16=True,
            activation_checkpointing=True,
        ),
    )

    print(
        f"Submitting FSDP GRPO + RLVR job '{run_name}' on Modal ({GPU_SPEC})...\n"
        f"  Starting model: {model_name}\n"
        f"  Rollouts/step/rank: {prompts_per_rank} prompts x {group_size} completions = {prompts_per_rank * group_size}"
    )
    final_ckpt = train_grpo_remote.remote(cfg.__dict__ | {"distributed": cfg.distributed.__dict__})
    print("\nGRPO + RLVR complete!")
    print(f"Saved HuggingFace checkpoint on Modal Volume at: {final_ckpt}")
    print("\nNext step — evaluate accuracy with Tensor-Parallel vLLM:")
    print(f"  modal run starters/04_vllm_eval_and_serve.py --model-path {final_ckpt}")
