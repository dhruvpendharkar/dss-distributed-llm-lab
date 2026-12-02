"""Starter 01: Distributed FSDP Supervised Fine-Tuning (SFT) on GSM8K using Modal.

What you will learn in this script
----------------------------------
1. How `@app.function(gpu="L40S:2", ...)` reserves a multi-GPU cloud node on Modal.
2. How `modal.Volume` persists HuggingFace weights (`/hf-cache`) and checkpoints (`/checkpoints`)
   across ephemeral serverless GPU containers.
3. How `torchrun --standalone --nproc_per_node=2` turns that 2-GPU Modal container into a
   PyTorch Distributed FSDP (`FULL_SHARD` / ZeRO-3) training job.
4. How SFT teaches `Qwen2.5-1.5B-Instruct` to emit structured `<think>...</think><answer>...</answer>`
   math solutions on GSM8K before we run GRPO/RLVR in Starter 02!

Quickstart
----------
    # Default: 2x L40S GPUs, Qwen2.5-1.5B-Instruct, 1 epoch on GSM8K
    modal run starters/01_sft_gsm8k.py

    # Super fast & cheap smoke test (~2 mins, ~$0.15 in Modal credits):
    modal run starters/01_sft_gsm8k.py --model-name Qwen/Qwen2.5-0.5B-Instruct --max-train-samples 512 --max-steps 30
"""

from __future__ import annotations

import modal

from modal_infra.images import build_training_image
from modal_infra.launcher import launch_single_node_torchrun
from modal_infra.storage import CHECKPOINTS_MOUNT, VOLUME_MOUNTS, get_optional_secrets
from src.trainers.config import DistributedConfig, SFTConfig

# ---------------------------------------------------------------------------
# 1. Modal App & Container Configuration
# ---------------------------------------------------------------------------
# `modal.App` groups our remote cloud functions under a named project in the Modal dashboard.
app = modal.App("club-starter-01-fsdp-sft")

# Build/cache our CUDA + PyTorch + Transformers container image and mount local `src/` code.
image = build_training_image()

# GPU allocation: "L40S:2" provisions ONE container with 2x NVIDIA L40S (48 GB VRAM each = 96 GB total).
# Feel free to swap to:
#   - "A10G:2"       (cheapest 2-GPU option, 24 GB each — great for Qwen2.5-0.5B/1.5B)
#   - "L40S:2"       (great price/performance for 1.5B–3B FSDP)
#   - "A100-80GB:4"  (high-bandwidth NVLink, ideal for 7B–14B models)
GPU_SPEC = "L40S:2"


# ---------------------------------------------------------------------------
# 2. Remote Distributed Training Function (runs on Modal's cloud GPUs)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu=GPU_SPEC,
    # Mount shared persistent Volumes: `/hf-cache` and `/checkpoints`
    volumes=VOLUME_MOUNTS,
    # Optional secrets (flip to True in `get_optional_secrets` once you add W&B / gated HF keys)
    secrets=get_optional_secrets(use_hf_secret=False, use_wandb_secret=False),
    # Safety cap: container auto-terminates after 2 hours so you never accidentally burn credits
    timeout=60 * 60 * 2,
)
def train_sft_remote(config_dict: dict) -> str:
    """Executes inside the 2-GPU Modal container and launches `torchrun` for FSDP SFT."""
    cfg = SFTConfig.from_dict(config_dict)
    # Inside this container, `torch.cuda.device_count() == 2`.
    # `launch_single_node_torchrun` runs:
    #   torchrun --standalone --nproc_per_node=2 -m src.runners.train_entry --algo sft ...
    # which spawns Rank 0 (cuda:0) and Rank 1 (cuda:1) and wraps Qwen in PyTorch FSDP!
    return launch_single_node_torchrun(algo="sft", config=cfg)


# ---------------------------------------------------------------------------
# 3. Local CLI Entrypoint (runs on YOUR laptop, submits work to Modal)
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    run_name: str = "qwen25-1.5b-sft-gsm8k",
    sharding_strategy: str = "FULL_SHARD",
    num_epochs: int = 1,
    max_steps: int = 0,
    max_train_samples: int = 2000,
    per_device_batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-5,
) -> None:
    """Configure and submit the distributed FSDP SFT job to Modal."""
    cfg = SFTConfig(
        model_name_or_path=model_name,
        output_dir=f"{CHECKPOINTS_MOUNT}/{run_name}",
        max_train_samples=max_train_samples if max_train_samples > 0 else None,
        max_eval_samples=200,
        num_epochs=num_epochs,
        max_steps=max_steps if max_steps > 0 else None,
        per_device_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        run_name=run_name,
        distributed=DistributedConfig(
            sharding_strategy=sharding_strategy,
            bf16=True,
            activation_checkpointing=True,
        ),
    )

    print(f"Submitting FSDP SFT job '{run_name}' on Modal ({GPU_SPEC})...")
    final_ckpt = train_sft_remote.remote(cfg.__dict__ | {"distributed": cfg.distributed.__dict__})
    print("\nSFT complete!")
    print(f"Saved HuggingFace checkpoint on Modal Volume at: {final_ckpt}")
    print("\nNext step — run GRPO + RLVR starting from this SFT checkpoint:")
    print(f"  modal run starters/02_grpo_rlvr_gsm8k.py --model-name {final_ckpt}")
