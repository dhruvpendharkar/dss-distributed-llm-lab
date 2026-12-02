"""Bridge between Modal GPU containers and PyTorch Distributed (`torchrun`).

THIS IS THE KEY FILE FOR UNDERSTANDING HOW MODAL MAPS TO DISTRIBUTED TRAINING!
==============================================================================

There are TWO distributed GPU topologies on Modal:

Topology A: Single-Node Multi-GPU (Default for Starters & most club experiments)
--------------------------------------------------------------------------------
  Modal side:    @app.function(gpu="L40S:2")  # or "A100-80GB:4", "H100:4"
                 Modal allocates ONE container with N GPUs connected via fast intra-node
                 PCIe / NVLink.

  PyTorch side:  torchrun --standalone --nproc_per_node=N -m src.runners.train_entry ...
                 `torchrun` spawns N worker processes inside that container:
                   - Process 0 -> RANK=0, LOCAL_RANK=0, WORLD_SIZE=N -> cuda:0
                   - Process 1 -> RANK=1, LOCAL_RANK=1, WORLD_SIZE=N -> cuda:1
                 NCCL communicates over NVLink/SHM (no cross-machine network hops).

Topology B: Multi-Node Clustered (`@modal.clustered`, for 8B–70B+ scaling)
--------------------------------------------------------------------------
  Modal side:    @app.function(gpu="H100:4")
                 @modal.clustered(size=2, rdma=True)
                 Modal co-schedules `size=2` containers together on the same high-speed
                 InfiniBand/RoCE fabric and provides `modal.Cluster.from_context()`:
                   - `cluster.container_rank()`  -> 0 on container 0, 1 on container 1
                   - `cluster.container_ips()[0]` -> Private IP of container 0 (Master!)

  PyTorch side:  torchrun
                   --nnodes=2
                   --nproc_per_node=4
                   --node_rank=<cluster.container_rank()>
                   --master_addr=<cluster.container_ips()[0]>
                   --master_port=29500
                   -m src.runners.train_entry ...
                 Total WORLD_SIZE = nnodes * nproc_per_node = 2 * 4 = 8 GPUs!
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from modal_infra.storage import CHECKPOINTS_VOLUME, HF_CACHE_VOLUME


def _detect_gpu_count() -> int:
    """Inspect the number of GPUs allocated to this Modal container."""
    import torch

    count = torch.cuda.device_count()
    return max(count, 1)


def _get_cluster_rank_and_master_ip() -> tuple[int, str]:
    """Read multi-node rank and rank-0 master IP from Modal's cluster runtime API.

    Supports Modal 1.x `modal.Cluster.from_context()` with a graceful fallback to older
    `modal.experimental.get_cluster_info()` so club members on slightly different CLI
    versions both succeed.
    """
    import modal

    if hasattr(modal, "Cluster") and hasattr(modal.Cluster, "from_context"):
        cluster = modal.Cluster.from_context()
        return int(cluster.container_rank()), str(cluster.container_ips()[0])

    # Fallback for older modal SDK versions
    info = modal.experimental.get_cluster_info()
    return int(info.rank), str(info.container_ips[0])


def launch_single_node_torchrun(
    *,
    algo: str,
    config: Any,
    reward_fn_spec: str | None = None,
    nproc_per_node: int | None = None,
    entry_module: str = "src.runners.train_entry",
) -> str:
    """Serialize `config` and launch single-node multi-GPU `torchrun` inside a Modal container.

    Steps performed inside the Modal container:
      1. Reload shared Modal Volumes so previously saved checkpoints/HF caches are visible.
      2. Write the typed trainer config to `/tmp/run_config.json`.
      3. Detect allocated GPUs (`torch.cuda.device_count()`).
      4. Invoke `torchrun --standalone --nproc_per_node=<N> -m src.runners.train_entry ...`.
      5. Commit `CHECKPOINTS_VOLUME` and `HF_CACHE_VOLUME` so checkpoints & cached weights persist!
    """
    HF_CACHE_VOLUME.reload()
    CHECKPOINTS_VOLUME.reload()

    cfg_path = Path("/tmp/run_config.json")
    config.to_json(cfg_path)

    n_gpus = nproc_per_node or _detect_gpu_count()
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={n_gpus}",
        "-m",
        entry_module,
        "--algo",
        algo,
        "--config",
        str(cfg_path),
    ]
    if reward_fn_spec:
        cmd.extend(["--reward-fn", reward_fn_spec])

    print(
        f"[Modal Launcher] Single-node distributed run | GPUs={n_gpus} | algo={algo}\n"
        f"[Modal Launcher] Command: {' '.join(cmd)}",
        flush=True,
    )

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    subprocess.run(cmd, check=True, env=env)

    # Persist any downloaded HuggingFace weights and newly saved checkpoints to Modal Volumes
    HF_CACHE_VOLUME.commit()
    CHECKPOINTS_VOLUME.commit()

    return f"{config.output_dir}/final"


def launch_clustered_torchrun(
    *,
    algo: str,
    config: Any,
    nnodes: int,
    nproc_per_node: int | None = None,
    master_port: int = 29500,
    reward_fn_spec: str | None = None,
    entry_module: str = "src.runners.train_entry",
) -> str:
    """Launch multi-node distributed `torchrun` across `@modal.clustered(size=nnodes)` containers.

    How Modal and `torchrun` shake hands across machines:
      - Modal boots `nnodes` containers simultaneously and runs THIS function on EVERY container.
      - Each container queries `modal.Cluster.from_context()` to learn:
          * `node_rank`   -> 0, 1, ..., nnodes - 1
          * `master_addr` -> Private IPv4 address of container 0
      - Every container launches `torchrun` pointing to the SAME `master_addr:master_port`.
      - PyTorch's `c10d` TCPStore rendezvous coordinates all `nnodes * nproc_per_node` ranks,
        then hands off all-reduce / all-gather / reduce-scatter traffic to NCCL over RDMA!
    """
    HF_CACHE_VOLUME.reload()
    CHECKPOINTS_VOLUME.reload()

    node_rank, master_addr = _get_cluster_rank_and_master_ip()
    n_gpus = nproc_per_node or _detect_gpu_count()

    cfg_path = Path("/tmp/run_config.json")
    config.to_json(cfg_path)

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nnodes={nnodes}",
        f"--nproc_per_node={n_gpus}",
        f"--node_rank={node_rank}",
        f"--master_addr={master_addr}",
        f"--master_port={master_port}",
        "-m",
        entry_module,
        "--algo",
        algo,
        "--config",
        str(cfg_path),
    ]
    if reward_fn_spec:
        cmd.extend(["--reward-fn", reward_fn_spec])

    print(
        f"[Modal Clustered Launcher] node_rank={node_rank}/{nnodes} | "
        f"gpus_per_node={n_gpus} | world_size={nnodes * n_gpus} | "
        f"master={master_addr}:{master_port}",
        flush=True,
    )

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    subprocess.run(cmd, check=True, env=env)

    # IMPORTANT: Only container rank 0 writes checkpoints and commits the shared Volume
    # so we avoid concurrent commit races across cluster nodes.
    if node_rank == 0:
        HF_CACHE_VOLUME.commit()
        CHECKPOINTS_VOLUME.commit()

    return f"{config.output_dir}/final"
