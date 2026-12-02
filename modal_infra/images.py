"""Modal Container Image definitions with detailed distributed-training annotations.

How Modal Images align with Distributed Training
------------------------------------------------
In traditional HPC clusters (Slurm/Kubernetes), every node must have identical CUDA,
PyTorch, NCCL, and Python environments, or distributed collectives will crash or deadlock.

On Modal, `modal.Image` solves this declaratively:
  1. Modal builds your container image ONCE in the cloud and content-hashes every layer.
  2. Subsequent runs reuse cached layers in seconds (only re-uploading changed Python code).
  3. In multi-node `@modal.clustered(size=N)` jobs, Modal boots ALL N containers from the
     exact same immutable image snapshot — guaranteeing bit-identical PyTorch & NCCL versions!
  4. `.add_local_python_source("src", "modal_infra")` mounts our local Python packages directly
     into the container's `PYTHONPATH` at runtime so edits take effect immediately without
     rebuilding heavy pip layers!
"""

from __future__ import annotations

import modal

# NVIDIA CUDA base image with `devel` headers (needed for NCCL / FlashInfer / custom kernels
# and InfiniBand/RDMA libraries when using multi-node `@modal.clustered(..., rdma=True)`).
CUDA_TAG = "12.4.1-devel-ubuntu22.04"

# Environment variables baked into every training container:
# - HF_HOME: points HuggingFace downloads to our persistent Modal Volume (`/hf-cache`)
#   so we NEVER re-download Qwen weights or GSM8K on every run!
# - HF_HUB_ENABLE_HF_TRANSFER: enables Rust-accelerated multi-GB/s downloads from HF Hub.
# - TOKENIZERS_PARALLELISM=false: avoids harmless fork warnings inside DataLoader workers.
# - NCCL_DEBUG=WARN: surfaces NCCL interconnect issues clearly without spamming logs.
COMMON_ENV = {
    "HF_HOME": "/hf-cache",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "NCCL_DEBUG": "WARN",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def build_training_image(extra_local_modules: tuple[str, ...] = ()) -> modal.Image:
    """Container image for PyTorch FSDP distributed training (SFT, GRPO, PPO).

    Note the ordering of steps:
      - Slow, rarely changing layers (apt + pip) come FIRST so Modal caches them.
      - Fast, frequently edited local code (`add_local_python_source`) ALWAYS comes LAST!
    """
    local_modules = ("src", "modal_infra", *extra_local_modules)
    return (
        modal.Image.from_registry(f"nvidia/cuda:{CUDA_TAG}", add_python="3.12")
        # `libibverbs1` enables high-speed RDMA/InfiniBand in multi-node clustered runs
        .apt_install("git", "libibverbs1", "iproute2")
        .uv_pip_install(
            "torch==2.5.1",
            "transformers>=4.46.0,<5.0.0",
            "datasets>=3.0.0",
            "accelerate>=1.0.0",
            "safetensors>=0.4.5",
            "huggingface_hub[hf_transfer]>=0.26.0",
            "hf_transfer>=0.1.8",
            "wandb>=0.18.0",
            "scipy>=1.14.0",
        )
        .env(COMMON_ENV)
        .add_local_python_source(*local_modules)
    )


def build_vllm_image(extra_local_modules: tuple[str, ...] = ()) -> modal.Image:
    """Container image for Tensor-Parallel vLLM batch evaluation and OpenAI-compatible serving."""
    local_modules = ("src", "modal_infra", *extra_local_modules)
    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "vllm>=0.6.6",
            "datasets>=3.0.0",
            "huggingface_hub[hf_transfer]>=0.26.0",
            "hf_transfer>=0.1.8",
            "openai>=1.55.0",
        )
        .env(
            {
                **COMMON_ENV,
                # Keep vLLM compiled graph cache on the persistent HF cache volume too
                "VLLM_CACHE_ROOT": "/hf-cache/vllm",
            }
        )
        .add_local_python_source(*local_modules)
    )


def build_verl_image(extra_local_modules: tuple[str, ...] = ()) -> modal.Image:
    """Container image for Tier 3 post-training with `verl` (Ray + FSDP + vLLM colocated RLVR).

    `verl` orchestrates a Ray worker pool across the container's GPUs, colocating:
      - FSDP Actor & Reference Policy (for gradient updates)
      - vLLM Rollout Engine (for ultra-fast batched generation during GRPO/PPO)
    """
    local_modules = ("src", "modal_infra", "verl_examples", *extra_local_modules)
    return (
        modal.Image.from_registry(f"nvidia/cuda:{CUDA_TAG}", add_python="3.12")
        .apt_install("git", "libibverbs1", "build-essential")
        .uv_pip_install(
            "torch==2.5.1",
            "vllm>=0.6.6",
            "ray[default]>=2.38.0",
            "transformers>=4.46.0,<5.0.0",
            "datasets>=3.0.0",
            "pyarrow>=17.0.0",
            "pandas>=2.2.0",
            "hydra-core>=1.3.2",
            "omegaconf>=2.3.0",
            "tensordict>=0.6.0",
            "codetiming>=1.4.0",
            "huggingface_hub[hf_transfer]>=0.26.0",
            "hf_transfer>=0.1.8",
            "wandb>=0.18.0",
            "verl>=0.3.0",
        )
        .env(
            {
                **COMMON_ENV,
                "VLLM_ATTENTION_BACKEND": "XFORMERS",
                "RAY_DEDUP_LOGS": "0",
            }
        )
        .add_local_python_source(*local_modules)
    )
