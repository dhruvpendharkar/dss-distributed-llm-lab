"""Persistent Modal Volumes & Secrets for distributed training workflows.

How Modal Volumes align with Distributed Training
-------------------------------------------------
Modal containers are *ephemeral*: when your training job exits, local `/tmp` and `/root`
vanish. `modal.Volume` acts like a high-throughput shared network filesystem (similar to
Lustre/NFS on a Slurm cluster) mounted identically into every container:

  /hf-cache     -> Stores downloaded HuggingFace model weights & datasets (shared across runs)
  /checkpoints  -> Stores SFT, GRPO, PPO, and verl checkpoints + metrics.jsonl logs

CRITICAL Volume lifecycle rules in distributed workflows:
  1. `CHECKPOINTS_VOLUME.reload()` — Call BEFORE loading a checkpoint written by a *previous*
     job (e.g., GRPO resuming from an SFT checkpoint, or vLLM evaluating a GRPO checkpoint).
  2. `CHECKPOINTS_VOLUME.commit()` — Call AFTER rank 0 finishes saving a checkpoint so writes
     are durably flushed to Modal storage before the container exits!
  3. In multi-node `@modal.clustered` runs, ONLY node rank 0 writes checkpoints and calls
     `.commit()` to avoid conflicting concurrent writes.
"""

from __future__ import annotations

import modal

HF_CACHE_VOLUME_NAME = "club-llm-hf-cache"
CHECKPOINTS_VOLUME_NAME = "club-llm-checkpoints"

HF_CACHE_MOUNT = "/hf-cache"
CHECKPOINTS_MOUNT = "/checkpoints"

# `create_if_missing=True` means club members don't have to manually pre-create volumes
# with the CLI — Modal provisions them automatically on their very first `modal run`!
HF_CACHE_VOLUME = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
CHECKPOINTS_VOLUME = modal.Volume.from_name(CHECKPOINTS_VOLUME_NAME, create_if_missing=True)

VOLUME_MOUNTS = {
    HF_CACHE_MOUNT: HF_CACHE_VOLUME,
    CHECKPOINTS_MOUNT: CHECKPOINTS_VOLUME,
}


def get_optional_secrets(
    use_hf_secret: bool = False,
    use_wandb_secret: bool = False,
) -> list[modal.Secret]:
    """Attach optional Modal Secrets created by the user in their own Modal dashboard.

    Why optional by default?
    - Public models like `Qwen/Qwen2.5-1.5B-Instruct` and datasets like `openai/gsm8k`
      do NOT require a HuggingFace token!
    - Beginners can run `modal run starters/01_sft_gsm8k.py` immediately after `modal token new`
      without hitting a missing-secret error.
    - When using gated models (e.g., Llama-3) or Weights & Biases tracking, follow
      `docs/modal_setup_guide.md` to create `huggingface-secret` / `wandb-secret` and pass
      `use_hf_secret=True` / `use_wandb_secret=True`.
    """
    secrets: list[modal.Secret] = []
    if use_hf_secret:
        secrets.append(modal.Secret.from_name("huggingface-secret"))
    if use_wandb_secret:
        secrets.append(modal.Secret.from_name("wandb-secret"))
    return secrets
