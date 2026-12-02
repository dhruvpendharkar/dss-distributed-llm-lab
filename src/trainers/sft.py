"""Generic PyTorch FSDP Supervised Fine-Tuning (SFT) Trainer.

Educational highlights
----------------------
1. `DistributedSampler` partitions the dataset so each GPU sees a disjoint shard of examples.
2. `FSDP.no_sync()` skips cross-GPU `ReduceScatter` during intermediate gradient accumulation
   micro-steps, syncing gradients only on the final micro-step before `optimizer.step()`.
3. Loss is computed strictly on assistant tokens (prompt tokens masked to `-100`).
4. Final checkpoint is gathered onto rank 0 and saved in standard HuggingFace `safetensors`
   format so it can immediately be fed into GRPO, PPO, or vLLM Tensor-Parallel inference!
"""

from __future__ import annotations

import contextlib
import functools
import math
from typing import Any

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from src.data.gsm8k import sft_collate_fn
from src.distributed.fsdp_utils import wrap_model_fsdp
from src.trainers.base import BaseFSDPTrainer
from src.trainers.config import SFTConfig


class SFTTrainer(BaseFSDPTrainer):
    """Reusable FSDP Supervised Fine-Tuning trainer for any causal LM + tokenized SFT dataset."""

    def __init__(
        self,
        config: SFTConfig,
        train_dataset: Dataset,
        eval_dataset: Dataset | None = None,
    ) -> None:
        super().__init__(config)
        self.config: SFTConfig = config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

        self.log_info(
            f"Loading {config.model_name_or_path} and wrapping with FSDP "
            f"({config.distributed.sharding_strategy})..."
        )
        raw_model = self.load_causal_lm()
        self.model = wrap_model_fsdp(
            raw_model,
            sharding_strategy=config.distributed.sharding_strategy,
            bf16=config.distributed.bf16,
            cpu_offload=config.distributed.cpu_offload,
            activation_checkpointing=config.distributed.activation_checkpointing,
        )

        # IMPORTANT: Always create the optimizer AFTER FSDP wrapping!
        # FSDP replaces original parameter tensors with flattened sharded parameters.
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
        )

    def _make_loader(self, dataset: Dataset, shuffle: bool) -> tuple[DataLoader, DistributedSampler | None]:
        sampler = (
            DistributedSampler(
                dataset,
                num_replicas=self.dist_info.world_size,
                rank=self.dist_info.rank,
                shuffle=shuffle,
                drop_last=shuffle,
            )
            if self.dist_info.is_distributed
            else None
        )
        collate = functools.partial(sft_collate_fn, pad_token_id=self.tokenizer.pad_token_id)
        loader = DataLoader(
            dataset,
            batch_size=self.config.per_device_batch_size,
            shuffle=(shuffle and sampler is None),
            sampler=sampler,
            collate_fn=collate,
            drop_last=shuffle,
            pin_memory=torch.cuda.is_available(),
        )
        return loader, sampler

    @torch.no_grad()
    def evaluate(self) -> float | None:
        if self.eval_dataset is None or len(self.eval_dataset) == 0:
            return None
        self.model.eval()
        eval_loader, _ = self._make_loader(self.eval_dataset, shuffle=False)
        total_loss = 0.0
        total_batches = 0
        for batch in eval_loader:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            outputs = self.model(**batch)
            total_loss += float(outputs.loss.item())
            total_batches += 1
        self.model.train()
        local_mean = total_loss / max(total_batches, 1)
        reduced = self.reduce_metrics({"eval/loss": local_mean})
        return reduced["eval/loss"]

    def train(self) -> dict[str, Any]:
        train_loader, sampler = self._make_loader(self.train_dataset, shuffle=True)
        grad_accum = max(1, self.config.gradient_accumulation_steps)
        steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
        total_steps = self.config.max_steps or (steps_per_epoch * self.config.num_epochs)
        scheduler = self.build_cosine_scheduler(self.optimizer, total_steps)

        global_batch = (
            self.config.per_device_batch_size * grad_accum * self.dist_info.world_size
        )
        self.log_info(
            f"Starting FSDP SFT | samples={len(self.train_dataset)} | "
            f"world_size={self.dist_info.world_size} | global_batch={global_batch} | "
            f"total_steps={total_steps}"
        )

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        global_step = 0
        micro_step = 0
        accum_loss = 0.0
        last_metrics: dict[str, float] = {}

        for epoch in range(self.config.num_epochs):
            if sampler is not None:
                # Re-seed DistributedSampler each epoch so ranks get fresh shuffles
                sampler.set_epoch(epoch)

            for batch in train_loader:
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                is_sync_step = ((micro_step + 1) % grad_accum == 0) or (
                    global_step + 1 >= total_steps
                )

                # Under FSDP, `no_sync()` avoids ReduceScatter on non-final accumulation steps,
                # cutting inter-GPU communication by `grad_accum`x!
                sync_ctx = (
                    contextlib.nullcontext()
                    if (is_sync_step or not isinstance(self.model, FSDP))
                    else self.model.no_sync()
                )

                with sync_ctx:
                    outputs = self.model(**batch)
                    loss = outputs.loss / grad_accum
                    loss.backward()

                accum_loss += float(outputs.loss.item()) / grad_accum
                micro_step += 1

                if is_sync_step:
                    grad_norm = self.clip_gradients(self.model)
                    self.optimizer.step()
                    scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    last_metrics = {
                        "train/loss": accum_loss,
                        "train/grad_norm": grad_norm,
                        "train/lr": float(scheduler.get_last_lr()[0]),
                        "train/epoch": float(epoch),
                    }
                    if global_step % self.config.log_every == 0 or global_step == 1:
                        self.log_metrics(global_step, last_metrics)

                    if (
                        self.config.save_every > 0
                        and global_step % self.config.save_every == 0
                        and global_step < total_steps
                    ):
                        self.save_checkpoint(self.model, name=f"step-{global_step}")

                    accum_loss = 0.0
                    if global_step >= total_steps:
                        break

            if global_step >= total_steps:
                break

        eval_loss = self.evaluate()
        if eval_loss is not None:
            self.log_metrics(global_step, {"eval/loss": eval_loss})
            last_metrics["eval/loss"] = eval_loss

        ckpt_path = self.save_checkpoint(self.model, name="final")
        self.finish()
        return {"final_checkpoint": str(ckpt_path), "steps": global_step, "metrics": last_metrics}
