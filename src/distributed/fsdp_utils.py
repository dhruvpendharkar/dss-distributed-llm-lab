"""PyTorch FSDP & torch.distributed utilities with educational annotations.

How this aligns with Modal
--------------------------
When Modal runs your function on `gpu="L40S:2"` (single-node multi-GPU) or with
`@modal.clustered(size=2)` (multi-node), our Modal launcher invokes `torchrun`.
`torchrun` spawns ONE Python process per GPU and injects four critical environment
variables into each process:

    RANK        Global process ID across ALL nodes: 0, 1, ..., WORLD_SIZE - 1
    LOCAL_RANK  GPU index INSIDE this container/node: 0, 1, ..., nproc_per_node - 1
    WORLD_SIZE  Total number of GPUs across all containers (nodes * gpus_per_node)
    MASTER_ADDR IP address of node 0 (127.0.0.1 for single-node; container_ips[0] for clustered)
    MASTER_PORT Rendezvous TCP port (e.g., 29500) used to bootstrap NCCL communication

Every helper in this file reads those variables so the exact same trainer code works
unchanged on 1 GPU, 4 GPUs in one Modal container, or 16 GPUs across 2 Modal containers!
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    BackwardPrefetch,
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy


@dataclass(frozen=True)
class DistInfo:
    """Snapshot of the current process's position in the distributed topology."""

    rank: int
    local_rank: int
    world_size: int
    is_distributed: bool

    @property
    def is_main(self) -> bool:
        """Only global rank 0 should log metrics, print progress, or write checkpoints."""
        return self.rank == 0

    @property
    def device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda", self.local_rank)
        return torch.device("cpu")


def get_dist_info() -> DistInfo:
    """Read distributed process metadata injected by `torchrun`."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = world_size > 1 or dist.is_initialized()
    return DistInfo(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_distributed=is_distributed,
    )


def is_main_process() -> bool:
    return get_dist_info().is_main


def init_distributed(timeout_minutes: int = 30) -> DistInfo:
    """Initialize the PyTorch NCCL (GPU) or Gloo (CPU) process group.

    Why NCCL?
    NVIDIA Collective Communications Library (NCCL) automatically detects the fastest
    hardware interconnect inside Modal's GPU containers:
      - Intra-node: NVLink / NVSwitch or PCIe P2P
      - Inter-node: InfiniBand / RoCE RDMA when `@modal.clustered(..., rdma=True)` is set
    """
    info = get_dist_info()

    if torch.cuda.is_available():
        # Pin this process to its dedicated GPU BEFORE any CUDA allocations happen.
        # Without this, all ranks default to cuda:0 and immediately OOM!
        torch.cuda.set_device(info.local_rank)

    if info.world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(
            backend=backend,
            timeout=timedelta(minutes=timeout_minutes),
        )
        # Synchronize all ranks so we fail fast if rendezvous/networking is misconfigured.
        dist.barrier()

    return get_dist_info()


def cleanup_distributed() -> None:
    """Cleanly tear down the NCCL process group to avoid hang warnings on exit."""
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def resolve_sharding_strategy(name: str) -> ShardingStrategy:
    """Map human-readable sharding strategy names to PyTorch FSDP enums.

    Quick cheat sheet (see docs/assets/ddp_vs_fsdp_sharding.svg):
      - FULL_SHARD     (ZeRO-3): Shards Params + Gradients + Optimizer states across all GPUs.
                                 Lowest memory per GPU; does AllGather before fwd & bwd.
      - SHARD_GRAD_OP  (ZeRO-2): Shards Gradients + Optimizer states; keeps full params during fwd.
                                 Great balance when the model fits in memory on 1 GPU.
      - NO_SHARD       (DDP):    Replicates everything on every GPU; AllReduce gradients only.
                                 Fastest communication for tiny models that easily fit on 1 GPU.
      - HYBRID_SHARD   (HSDP):   FULL_SHARD *inside* each node (fast NVLink), DDP *across* nodes.
                                 Ideal for `@modal.clustered(size=N)` multi-node training!
    """
    mapping = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
        "HYBRID_SHARD_ZERO2": ShardingStrategy._HYBRID_SHARD_ZERO2,
    }
    key = name.upper().strip()
    if key not in mapping:
        valid = ", ".join(sorted(mapping.keys()))
        raise ValueError(f"Unknown sharding_strategy '{name}'. Choose one of: {valid}")
    return mapping[key]


def detect_transformer_layer_cls(model: torch.nn.Module) -> set[type[torch.nn.Module]]:
    """Automatically locate the repeating Transformer decoder block class (e.g. Qwen2DecoderLayer).

    Why does FSDP need to know the Transformer block class?
    -------------------------------------------------------
    FSDP works by wrapping individual Transformer layers as separate `FSDP` units.
    During the forward pass:
      1. Layer i runs `AllGather` to reconstruct its full weights across GPUs.
      2. Layer i computes its forward pass.
      3. Layer i immediately frees the gathered weights (keeping only its 1/N shard).
      4. Layer i+1 repeats!

    If you wrapped the ENTIRE model in a single root FSDP unit without wrapping each
    Transformer layer, FSDP would AllGather the *entire* model at once — defeating the
    memory savings of ZeRO-3!
    """
    # HuggingFace models expose `_no_split_modules` (e.g. ["Qwen2DecoderLayer", "LlamaDecoderLayer"])
    no_split = getattr(model, "_no_split_modules", None) or []
    layer_classes: set[type[torch.nn.Module]] = set()
    for module in model.modules():
        if module.__class__.__name__ in no_split:
            layer_classes.add(module.__class__)

    # Fallback: look for standard HF `.model.layers` or `.transformer.h`
    if not layer_classes:
        for attr_path in (("model", "layers"), ("transformer", "h"), ("layers",)):
            cur: Any = model
            for attr in attr_path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            if isinstance(cur, torch.nn.ModuleList) and len(cur) > 0:
                layer_classes.add(cur[0].__class__)
                break

    return layer_classes


def wrap_model_fsdp(
    model: torch.nn.Module,
    *,
    sharding_strategy: str = "FULL_SHARD",
    bf16: bool = True,
    cpu_offload: bool = False,
    activation_checkpointing: bool = True,
    use_orig_params: bool = True,
) -> torch.nn.Module:
    """Wrap a HuggingFace model in PyTorch FSDP (or move to device on single GPU).

    Parameters
    ----------
    sharding_strategy:
        "FULL_SHARD" (ZeRO-3), "SHARD_GRAD_OP" (ZeRO-2), "NO_SHARD" (DDP), or "HYBRID_SHARD".
    bf16:
        Use bfloat16 mixed precision for forward/backward compute and gradient reduction.
        A100, H100, and L40S GPUs have native bf16 Tensor Cores and avoid fp16 GradScaler issues.
    cpu_offload:
        Offload sharded parameters to host RAM when idle (trades throughput for huge VRAM savings).
    activation_checkpointing:
        Recompute intermediate activations during backward instead of storing them in VRAM.
    use_orig_params:
        Required when using `torch.compile` or parameter-group optimizers / LoRA adapters.
    """
    info = get_dist_info()

    # Single-GPU path: keep things super readable & skip NCCL overhead when WORLD_SIZE == 1
    if not info.is_distributed:
        dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32
        model = model.to(device=info.device, dtype=dtype)
        if activation_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        return model

    layer_classes = detect_transformer_layer_cls(model)
    auto_wrap_policy = (
        functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_classes)
        if layer_classes
        else None
    )

    mixed_precision = (
        MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
        if bf16
        else None
    )

    strategy = resolve_sharding_strategy(sharding_strategy)

    fsdp_model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=strategy,
        mixed_precision=mixed_precision,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        # Prefetch the NEXT layer's AllGather while computing the CURRENT layer's backward pass
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=info.local_rank if torch.cuda.is_available() else None,
        # Avoid allocating redundant all-gather buffers before the previous one finishes
        limit_all_gathers=True,
        use_orig_params=use_orig_params,
        # Sync module buffers/weights from rank 0 at init for determinism
        sync_module_states=True,
    )

    if activation_checkpointing and layer_classes:
        apply_activation_checkpointing_to_fsdp(fsdp_model, layer_classes)

    return fsdp_model


def apply_activation_checkpointing_to_fsdp(
    fsdp_model: torch.nn.Module,
    layer_classes: set[type[torch.nn.Module]],
) -> None:
    """Apply non-reentrant activation checkpointing to every Transformer layer inside FSDP.

    Why non-reentrant (`NO_REENTRANT`)?
    PyTorch's non-reentrant checkpointing plays cleanly with FSDP's backward hooks and
    `use_orig_params=True`, preventing subtle autograd graph errors during RL/SFT backward passes.
    """
    non_reentrant_wrapper = functools.partial(
        checkpoint_wrapper,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
    )
    apply_activation_checkpointing(
        fsdp_model,
        checkpoint_wrapper_fn=non_reentrant_wrapper,
        check_fn=lambda submodule: isinstance(submodule, tuple(layer_classes)),
    )


def save_fsdp_hf_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    output_dir: str | Path,
) -> Path:
    """Gather sharded FSDP weights onto rank 0 CPU and save a standard HuggingFace checkpoint.

    Why save in HuggingFace format?
    Because our vLLM distributed inference script (`starters/04_vllm_eval_and_serve.py`)
    can load the saved folder directly from the shared Modal Volume with zero conversion!

    Important distributed caveat:
    ALL ranks MUST enter `FSDP.state_dict_type(...)` and call `model.state_dict()` together,
    because FSDP performs a collective `AllGather` across every GPU to reconstruct the full
    weights on rank 0 (`rank0_only=True`, `offload_to_cpu=True`). Only rank 0 writes to disk.
    """
    output_path = Path(output_dir)
    info = get_dist_info()

    if isinstance(model, FSDP):
        full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_cfg):
            cpu_state = model.state_dict()
        # Unwrap the underlying HF PreTrainedModel config/save_pretrained helper
        unwrapped = model.module
    else:
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        unwrapped = model

    if info.is_main:
        output_path.mkdir(parents=True, exist_ok=True)
        # If the model is a ValueHead wrapper (used in PPO), unwrap to the base causal LM
        hf_model = getattr(unwrapped, "policy", unwrapped)
        # Filter state dict keys if we unwrapped a ValueHead container
        if hasattr(unwrapped, "policy"):
            cpu_state = {
                k.removeprefix("policy."): v
                for k, v in cpu_state.items()
                if k.startswith("policy.")
            }
        hf_model.save_pretrained(
            output_path,
            state_dict=cpu_state,
            safe_serialization=True,
        )
        tokenizer.save_pretrained(output_path)

    if dist.is_initialized():
        dist.barrier()

    return output_path
