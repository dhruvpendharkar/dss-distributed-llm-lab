"""Tier 3: Production-Style GRPO / PPO Post-Training on Modal using `verl` (FSDP + vLLM + Ray).

How Modal aligns with `verl`
----------------------------
In `starters/02_grpo_rlvr_gsm8k.py`, Modal ran `torchrun` directly over our pure PyTorch FSDP
loop. Here, we keep the *exact same* Modal container & Volume abstractions, but hand the GPUs
inside the container to **`verl` + Ray**:

  Modal Container (`gpu="L40S:2"` or `"A100-80GB:4"`)
    └── Ray Head Node (owns all N GPUs inside the container)
          ├── Rollout Phase : vLLM Engine (Tensor Parallelism across GPUs -> ultra-fast rollouts!)
          ├── Reward Phase  : `gsm8k_reward_verl.py` (CPU parallel verifiable math scoring)
          └── Training Phase: PyTorch FSDP Actor & Reference (Zero-copy weight resharding from vLLM!)

Notice how cleanly `verl` swaps RL algorithms with a single Hydra flag:
  - GRPO (no critic): `algorithm.adv_estimator=grpo`
  - PPO  (with GAE):  `algorithm.adv_estimator=gae`
  - RLOO:             `algorithm.adv_estimator=rloo`

Quickstart
----------
    # Run GRPO + vLLM rollouts on GSM8K using 2x L40S GPUs
    modal run verl_examples/modal_verl_grpo_gsm8k.py

    # Switch to PPO with one CLI flag!
    modal run verl_examples/modal_verl_grpo_gsm8k.py --adv-estimator gae
"""

from __future__ import annotations

import inspect
import subprocess
import sys
from pathlib import Path

import modal

from modal_infra.images import build_verl_image
from modal_infra.storage import (
    CHECKPOINTS_MOUNT,
    CHECKPOINTS_VOLUME,
    HF_CACHE_VOLUME,
    VOLUME_MOUNTS,
    get_optional_secrets,
)

app = modal.App("club-tier3-verl-grpo-gsm8k")
image = build_verl_image()

# 2x L40S (or 4x L40S / 4x A100-80GB for larger models & faster rollouts)
N_GPUS = 2
GPU_SPEC = f"L40S:{N_GPUS}"


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes=VOLUME_MOUNTS,
    secrets=get_optional_secrets(use_hf_secret=False, use_wandb_secret=False),
    timeout=60 * 60 * 4,
)
def run_verl_training(
    model_name: str,
    run_name: str,
    adv_estimator: str = "grpo",
    total_epochs: int = 2,
    group_size: int = 4,
    train_batch_size: int = 32,
    max_response_length: int = 512,
    max_train_samples: int = 2000,
) -> str:
    """Prepare GSM8K Parquet data and launch `verl.trainer.main_ppo` inside the Modal container."""
    from verl_examples import gsm8k_reward_verl
    from verl_examples.prepare_gsm8k_verl import prepare_gsm8k_parquet

    HF_CACHE_VOLUME.reload()
    CHECKPOINTS_VOLUME.reload()

    data_dir = Path("/tmp/verl_gsm8k_data")
    train_parquet, test_parquet = prepare_gsm8k_parquet(
        output_dir=data_dir,
        max_train_samples=max_train_samples if max_train_samples > 0 else None,
        max_eval_samples=256,
    )

    reward_file_path = inspect.getsourcefile(gsm8k_reward_verl)
    ckpt_dir = f"{CHECKPOINTS_MOUNT}/verl-{run_name}"

    # Build the Hydra CLI command for `verl.trainer.main_ppo`.
    # Every group of flags maps directly to a distributed systems concept we learned in Tier 1:
    #   - `trainer.n_gpus_per_node`       <-> Modal's `gpu="L40S:2"` allocation
    #   - `actor_rollout_ref.actor.fsdp`  <-> PyTorch FSDP weight/grad/optimizer sharding
    #   - `actor_rollout_ref.rollout.*`   <-> vLLM Tensor-Parallel rollout engine
    #   - `algorithm.adv_estimator`       <-> `grpo` (group baseline) vs `gae` (PPO + critic)
    cmd = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        f"algorithm.adv_estimator={adv_estimator}",
        # --- Dataset ---
        f"data.train_files={train_parquet}",
        f"data.val_files={test_parquet}",
        f"data.train_batch_size={train_batch_size}",
        "data.max_prompt_length=384",
        f"data.max_response_length={max_response_length}",
        # --- Model & FSDP Actor ---
        f"actor_rollout_ref.model.path={model_name}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.ppo_mini_batch_size=16",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.kl_loss_coef=0.01",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
        # --- vLLM Tensor-Parallel Rollout Engine (colocated on the same GPUs!) ---
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={N_GPUS}",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.5",
        f"actor_rollout_ref.rollout.n={group_size if adv_estimator == 'grpo' else 1}",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8",
        # --- Reference Policy (FSDP-sharded) ---
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        # --- Custom RLVR Verifiable Math Reward ---
        f"custom_reward_function.path={reward_file_path}",
        "custom_reward_function.name=compute_score",
        # --- Trainer & Cluster Topology ---
        "trainer.logger=['console']",
        "trainer.project_name=club-verl-rlvr",
        f"trainer.experiment_name={run_name}",
        f"trainer.n_gpus_per_node={N_GPUS}",
        "trainer.nnodes=1",
        f"trainer.total_epochs={total_epochs}",
        "trainer.save_freq=25",
        "trainer.test_freq=10",
        f"trainer.default_local_dir={ckpt_dir}",
    ]

    print(
        f"[Modal + verl] Launching {adv_estimator.upper()} with FSDP + vLLM on {GPU_SPEC}\n"
        f"[Modal + verl] Command: {' '.join(cmd)}",
        flush=True,
    )
    subprocess.run(cmd, check=True)

    HF_CACHE_VOLUME.commit()
    CHECKPOINTS_VOLUME.commit()
    return ckpt_dir


@app.local_entrypoint()
def main(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    run_name: str = "qwen25-1.5b-grpo-gsm8k",
    adv_estimator: str = "grpo",
    total_epochs: int = 2,
    group_size: int = 4,
    train_batch_size: int = 32,
    max_response_length: int = 512,
    max_train_samples: int = 2000,
) -> None:
    """Submit a `verl` GRPO or PPO post-training job on Modal."""
    ckpt_dir = run_verl_training.remote(
        model_name=model_name,
        run_name=run_name,
        adv_estimator=adv_estimator,
        total_epochs=total_epochs,
        group_size=group_size,
        train_batch_size=train_batch_size,
        max_response_length=max_response_length,
        max_train_samples=max_train_samples,
    )
    print(f"\nverl training complete! Checkpoints stored on Modal Volume at: {ckpt_dir}")
