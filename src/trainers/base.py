"""Base class shared by SFTTrainer, GRPOTrainer, and PPOTrainer.

Provides:
  - Deterministic per-rank seeding
  - HuggingFace tokenizer & model loading (respecting HF cache mounted on Modal Volume)
  - FSDP-aware gradient clipping (`model.clip_grad_norm_` vs `torch.nn.utils.clip_grad_norm_`)
  - Cross-rank scalar metric averaging via `torch.distributed.all_reduce`
  - Rank-0 JSONL + optional Weights & Biases logging
  - Clean HuggingFace checkpoint export from sharded FSDP weights
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.distributed.fsdp_utils import (
    DistInfo,
    get_dist_info,
    init_distributed,
    save_fsdp_hf_checkpoint,
)
from src.trainers.config import BaseTrainerConfig


class BaseFSDPTrainer:
    """Common distributed plumbing for all PyTorch FSDP trainers in this repository."""

    def __init__(self, config: BaseTrainerConfig) -> None:
        self.config = config
        self.dist_info: DistInfo = init_distributed()
        self.device = self.dist_info.device
        self._seed_everything(config.distributed.seed + self.dist_info.rank)

        self.output_dir = Path(config.output_dir)
        if self.dist_info.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"

        self._wandb = None
        self._init_wandb()

        self.tokenizer = self._load_tokenizer(config.model_name_or_path)

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _init_wandb(self) -> None:
        if not self.dist_info.is_main or not self.config.wandb_project:
            return
        if not os.environ.get("WANDB_API_KEY"):
            self.log_info(
                "wandb_project is set, but WANDB_API_KEY is missing — logging to JSONL only."
            )
            return
        try:
            import wandb

            wandb.init(
                project=self.config.wandb_project,
                name=self.config.run_name,
                config=self.config.__dict__,
            )
            self._wandb = wandb
        except Exception as exc:
            self.log_info(f"W&B init skipped ({exc}); continuing with local JSONL logging.")

    @staticmethod
    def _load_tokenizer(model_name_or_path: str) -> Any:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def load_causal_lm(self, model_name_or_path: str | None = None) -> torch.nn.Module:
        """Load a HuggingFace CausalLM ready for FSDP wrapping.

        Note: We load in bf16 (when enabled) on CPU first. FSDP's `sync_module_states=True`
        and `device_id=local_rank` then shards and moves parameters cleanly onto each GPU
        without causing a multi-rank GPU memory spike on rank 0!
        """
        path = model_name_or_path or self.config.model_name_or_path
        dtype = (
            torch.bfloat16
            if (self.config.distributed.bf16 and torch.cuda.is_available())
            else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        # Disable KV cache during training (required for activation checkpointing)
        if hasattr(model, "config"):
            model.config.use_cache = False
        return model

    def build_cosine_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """Linear warmup followed by cosine decay down to 10% of peak learning rate."""
        warmup_steps = max(1, int(total_steps * self.config.warmup_ratio))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(max(progress, 0.0), 1.0)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def clip_gradients(self, model: torch.nn.Module) -> float:
        """Clip gradients properly whether wrapped in FSDP or plain PyTorch module.

        Why does FSDP have its own `model.clip_grad_norm_`?
        Because under `FULL_SHARD`, each GPU only holds 1/N of the gradient tensor!
        Computing the true global L2 norm requires an `AllReduce` across all ranks before
        scaling, which `FSDP.clip_grad_norm_` handles automatically.
        """
        max_norm = self.config.max_grad_norm
        if isinstance(model, FSDP):
            norm = model.clip_grad_norm_(max_norm)
        else:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        return float(norm.item() if isinstance(norm, torch.Tensor) else norm)

    def reduce_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        """Average a dictionary of scalar metrics across all distributed GPUs."""
        if not self.dist_info.is_distributed or not dist.is_initialized():
            return dict(metrics)
        keys = sorted(metrics.keys())
        tensor = torch.tensor([metrics[k] for k in keys], device=self.device, dtype=torch.float64)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= self.dist_info.world_size
        return {k: float(v) for k, v in zip(keys, tensor.tolist())}

    def log_info(self, message: str) -> None:
        if self.dist_info.is_main:
            print(f"[rank 0 | world={self.dist_info.world_size}] {message}", flush=True)

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        reduced = self.reduce_metrics(metrics)
        if not self.dist_info.is_main:
            return
        record = {"step": step, **{k: round(v, 6) for k, v in reduced.items()}}
        summary = " | ".join(f"{k}={v:.4f}" for k, v in reduced.items())
        print(f"[step {step:05d}] {summary}", flush=True)
        with self.metrics_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        if self._wandb is not None:
            self._wandb.log(reduced, step=step)

    def save_checkpoint(self, model: torch.nn.Module, name: str = "final") -> Path:
        ckpt_dir = self.output_dir / name
        self.log_info(f"Saving HuggingFace checkpoint to {ckpt_dir} ...")
        path = save_fsdp_hf_checkpoint(model, self.tokenizer, ckpt_dir)
        self.log_info(f"Checkpoint saved to {path}")
        return path

    def finish(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()
