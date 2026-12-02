"""Intermediate Template: Configurable Distributed FSDP SFT on Modal.

How to use this template
------------------------
All Modal container, Volume, Secret, and `torchrun` boilerplate is pre-configured below.
Just edit the `USER TRAINING CONFIGURATION` block and run:

    modal run intermediate/custom_sft_template.py
"""

from __future__ import annotations

import modal

from modal_infra.images import build_training_image
from modal_infra.launcher import launch_single_node_torchrun
from modal_infra.storage import CHECKPOINTS_MOUNT, VOLUME_MOUNTS, get_optional_secrets
from src.trainers.config import DistributedConfig, SFTConfig

# ===========================================================================
# >>> USER TRAINING CONFIGURATION (Edit this section for your experiment!) <<<
# ===========================================================================

RUN_NAME = "custom-sft-experiment"

# Hardware on Modal: e.g. "A10G:2", "L40S:2", "L40S:4", "A100-80GB:4", "H100:4"
GPU_SPEC = "L40S:2"

# Flip to True after creating `huggingface-secret` / `wandb-secret` in Modal
USE_HF_SECRET = False
USE_WANDB_SECRET = False

USER_SFT_CONFIG = SFTConfig(
    # Model: any HuggingFace CausalLM or previously saved `/checkpoints/<run>/final`
    model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
    output_dir=f"{CHECKPOINTS_MOUNT}/{RUN_NAME}",
    # Dataset settings
    dataset_name="openai/gsm8k",
    dataset_config="main",
    max_train_samples=4000,  # Set to None for full dataset
    max_eval_samples=256,
    # Optimization hyperparameters
    num_epochs=2,
    max_steps=None,  # Set an int (e.g., 150) to cap total optimizer steps
    per_device_batch_size=4,
    gradient_accumulation_steps=4,  # Effective global batch = per_device * grad_accum * num_gpus
    max_seq_length=1024,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.05,
    max_grad_norm=1.0,
    # Logging & checkpointing
    log_every=5,
    save_every=100,
    wandb_project="club-llm-lab" if USE_WANDB_SECRET else None,
    run_name=RUN_NAME,
    # Distributed FSDP parallelism knobs
    distributed=DistributedConfig(
        # Try comparing VRAM & throughput across:
        #   "FULL_SHARD"    (ZeRO-3: shards params + grads + optimizer states)
        #   "SHARD_GRAD_OP" (ZeRO-2: shards grads + optimizer states; faster for small models)
        #   "NO_SHARD"      (DDP: full model replica per GPU)
        sharding_strategy="FULL_SHARD",
        bf16=True,
        activation_checkpointing=True,
        cpu_offload=False,
        seed=42,
    ),
)

# ===========================================================================
# Pre-Wired Modal Infrastructure (No edits needed unless changing container OS)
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
    cfg = SFTConfig.from_dict(config_dict)
    return launch_single_node_torchrun(algo="sft", config=cfg)


@app.local_entrypoint()
def main() -> None:
    payload = USER_SFT_CONFIG.__dict__ | {"distributed": USER_SFT_CONFIG.distributed.__dict__}
    ckpt = run_training.remote(payload)
    print(f"Finished custom SFT! Checkpoint saved at: {ckpt}")
