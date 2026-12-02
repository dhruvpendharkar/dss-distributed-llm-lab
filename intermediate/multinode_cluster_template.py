"""Intermediate Template: Multi-Node Clustered FSDP Training (`@modal.clustered` + RDMA).

When do you need Multi-Node Training?
-------------------------------------
Single-node multi-GPU (`gpu="L40S:4"` or `gpu="H100:8"`) is ALWAYS simpler and faster per GPU
because intra-node NVLink has 400–900 GB/s bandwidth. You move to MULTI-NODE when:
  1. Your model + optimizer states exceed a single 8-GPU node (e.g., 32B–70B+ full fine-tuning), OR
  2. You want massive data-parallel throughput across 16+ GPUs.

How Modal's `@modal.clustered` aligns with PyTorch Distributed
--------------------------------------------------------------
  Modal decorator:   @modal.clustered(size=N_NODES, rdma=True)
                     Provisions `N_NODES` separate GPU containers on an RDMA-connected fabric
                     (InfiniBand / RoCE) and injects `modal.Cluster.from_context()`:
                       - `cluster.container_rank()`   -> `--node_rank` (0 .. N_NODES - 1)
                       - `cluster.container_ips()[0]` -> `--master_addr` (Rank 0 container IP)

  FSDP Strategy:     `HYBRID_SHARD` (also called HSDP)
                     - *Inside* each node (over ultra-fast NVLink): FULL_SHARD (ZeRO-3)
                     - *Across* nodes (over RDMA network): DDP gradient AllReduce only!
                     This avoids sending expensive per-layer `AllGather` traffic across machines!

Usage
-----
    modal run intermediate/multinode_cluster_template.py
"""

from __future__ import annotations

import modal

from modal_infra.images import build_training_image
from modal_infra.launcher import launch_clustered_torchrun
from modal_infra.storage import CHECKPOINTS_MOUNT, VOLUME_MOUNTS, get_optional_secrets
from src.trainers.config import DistributedConfig, GRPOConfig, SFTConfig

# ===========================================================================
# >>> USER CLUSTER & TRAINING CONFIGURATION (Edit Here!) <<<
# ===========================================================================

RUN_NAME = "multinode-hybrid-shard-demo"

# Choose algorithm: "sft" or "grpo"
ALGO = "sft"

# Cluster topology: Total WORLD_SIZE = N_NODES * GPUS_PER_NODE
# Example: 2 nodes x 2 GPUs/node = 4 GPUs across 2 physical containers!
# Note: `rdma=True` on Modal is supported on H100/H200/A100 clusters; set USE_RDMA=False
# if testing multi-node over standard Ethernet with smaller GPUs.
N_NODES = 2
GPUS_PER_NODE = 2
GPU_TYPE = "A100-80GB"  # e.g. "H100", "A100-80GB"
USE_RDMA = False  # Flip to True on RDMA-enabled H100/H200 Modal clusters

USE_HF_SECRET = False
USE_WANDB_SECRET = False

DIST_CONFIG = DistributedConfig(
    # HYBRID_SHARD = FULL_SHARD within each node + DDP across nodes (best for multi-node!)
    # Use "FULL_SHARD" instead if a single model does not fit on 1 node even with ZeRO-3.
    sharding_strategy="HYBRID_SHARD",
    bf16=True,
    activation_checkpointing=True,
    seed=42,
)

USER_SFT_CONFIG = SFTConfig(
    model_name_or_path="Qwen/Qwen2.5-3B-Instruct",
    output_dir=f"{CHECKPOINTS_MOUNT}/{RUN_NAME}",
    max_train_samples=4000,
    num_epochs=1,
    per_device_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-5,
    run_name=RUN_NAME,
    distributed=DIST_CONFIG,
)

USER_GRPO_CONFIG = GRPOConfig(
    model_name_or_path="Qwen/Qwen2.5-3B-Instruct",
    output_dir=f"{CHECKPOINTS_MOUNT}/{RUN_NAME}",
    total_steps=50,
    prompts_per_rank_per_step=2,
    group_size=4,
    max_new_tokens=384,
    learning_rate=1e-6,
    run_name=RUN_NAME,
    distributed=DIST_CONFIG,
)

# ===========================================================================
# Pre-Wired Multi-Node Modal Infrastructure (`@modal.clustered`)
# ===========================================================================
app = modal.App(f"club-multinode-{RUN_NAME}")
image = build_training_image(extra_local_modules=("intermediate",))


@app.function(
    image=image,
    gpu=f"{GPU_TYPE}:{GPUS_PER_NODE}",
    volumes=VOLUME_MOUNTS,
    secrets=get_optional_secrets(use_hf_secret=USE_HF_SECRET, use_wandb_secret=USE_WANDB_SECRET),
    timeout=60 * 60 * 4,
)
@modal.clustered(size=N_NODES, rdma=USE_RDMA)
def run_clustered_training(algo: str, config_dict: dict) -> str:
    """Modal launches `N_NODES` synchronized containers and runs this function on EVERY node."""
    cfg = SFTConfig.from_dict(config_dict) if algo == "sft" else GRPOConfig.from_dict(config_dict)
    return launch_clustered_torchrun(
        algo=algo,
        config=cfg,
        nnodes=N_NODES,
        nproc_per_node=GPUS_PER_NODE,
    )


@app.local_entrypoint()
def main() -> None:
    cfg = USER_SFT_CONFIG if ALGO == "sft" else USER_GRPO_CONFIG
    payload = cfg.__dict__ | {"distributed": cfg.distributed.__dict__}
    print(
        f"Launching MULTI-NODE {ALGO.upper()} job: "
        f"{N_NODES} nodes x {GPUS_PER_NODE} {GPU_TYPE} = {N_NODES * GPUS_PER_NODE} GPUs "
        f"(sharding={DIST_CONFIG.sharding_strategy}, rdma={USE_RDMA})"
    )
    ckpt = run_clustered_training.remote(ALGO, payload)
    print(f"Multi-node run complete! Checkpoint saved at: {ckpt}")
