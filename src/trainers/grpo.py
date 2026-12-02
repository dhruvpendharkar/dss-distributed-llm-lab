"""Generic PyTorch FSDP GRPO (Group Relative Policy Optimization) + RLVR Trainer.

How GRPO works (see docs/assets/rlvr_grpo_vs_ppo.svg)
-----------------------------------------------------
Unlike PPO, GRPO eliminates the learned Critic / Value Network completely!
For each prompt q:
  1. Sample a GROUP of G completions {o_1, ..., o_G} from the current policy pi_old.
  2. Score each completion with a verifiable reward function (RLVR): r_1, ..., r_G.
  3. Normalize rewards *within each prompt's group* to obtain advantages:

         A_i = (r_i - mean(r_1..r_G)) / (std(r_1..r_G) + eps)

  4. Optimize the clipped surrogate objective + Schulman unbiased KL estimator against
     the frozen reference policy pi_ref:

         L_GRPO = -E[ min(ratio * A_i, clip(ratio, 1-eps, 1+eps) * A_i) - beta * KL(pi || pi_ref) ]

Why this is a great distributed learning example
------------------------------------------------
- Each GPU generates rollouts for its own local shard of prompts (data-parallel rollout).
- Both the trainable Policy AND the frozen Reference Model are FSDP-sharded across GPUs!
- Before calling HuggingFace `.generate()` on an FSDP model, we use
  `FSDP.summon_full_params(model, writeback=False)` so every rank can autoregressively
  decode cleanly with KV caching, then release full weights immediately afterward.
- For production speed (10-30x faster rollouts using vLLM + Ray), see `verl_examples/`!
"""

from __future__ import annotations

import contextlib
import copy
import random
from typing import Any

import torch
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import Dataset

from src.distributed.fsdp_utils import wrap_model_fsdp
from src.rewards.math_verifier import CompositeReward, RewardFn, build_default_gsm8k_reward
from src.trainers.base import BaseFSDPTrainer
from src.trainers.config import GRPOConfig


# ---------------------------------------------------------------------------
# Pure, CPU-testable GRPO math primitives
# ---------------------------------------------------------------------------


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute GRPO group-relative normalized advantages.

    Parameters
    ----------
    rewards:
        1D tensor of shape `[num_prompts * group_size]`.
    group_size:
        Number of sampled completions G per prompt.

    Returns
    -------
    advantages:
        1D tensor of shape `[num_prompts * group_size]`, zero-mean unit-std within each group.
        If all G rollouts for a prompt receive identical rewards (std == 0), their advantage
        is cleanly 0.0 (no gradient noise).
    """
    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards length ({rewards.numel()}) must be divisible by group_size ({group_size})"
        )
    grouped = rewards.float().view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True)
    advantages = (grouped - mean) / (std + eps)
    # Zero out groups with zero variance (e.g., all right or all wrong)
    advantages = torch.where(std < 1e-8, torch.zeros_like(advantages), advantages)
    return advantages.reshape(-1)


def per_token_logprobs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute log pi(y_t | x, y_<t) aligned with autoregressive next-token prediction.

    Parameters
    ----------
    logits:
        Model output logits of shape `[B, T, V]`.
    target_ids:
        Full sequence token IDs of shape `[B, T]`.

    Returns
    -------
    logp:
        Tensor of shape `[B, T - 1]` giving log-probability of predicting `target_ids[:, 1:]`.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_targets = target_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)


def schulman_kl_divergence(
    policy_logp: torch.Tensor,
    ref_logp: torch.Tensor,
) -> torch.Tensor:
    """Unbiased, non-negative Schulman KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1."""
    log_ratio = ref_logp - policy_logp
    return torch.exp(log_ratio.clamp(-20.0, 20.0)) - log_ratio - 1.0


def compute_grpo_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the GRPO clipped surrogate + KL loss over completion tokens only.

    Parameters
    ----------
    new_logp, old_logp, ref_logp:
        Per-token log-probabilities of shape `[B, T - 1]`.
    advantages:
        Per-sequence advantages of shape `[B]` (broadcast across completion tokens).
    completion_mask:
        Float mask of shape `[B, T - 1]` with `1.0` on generated completion tokens and `0.0`
        on prompt and padding tokens.
    """
    log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(1)

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_obj = torch.minimum(unclipped, clipped)

    kl = schulman_kl_divergence(new_logp, ref_logp)
    per_token_loss = -(pg_obj - kl_coef * kl)

    denom = completion_mask.sum().clamp_min(1.0)
    loss = (per_token_loss * completion_mask).sum() / denom

    with torch.no_grad():
        mean_kl = float(((kl * completion_mask).sum() / denom).item())
        clip_frac = float(
            (((ratio - 1.0).abs() > clip_eps).float() * completion_mask).sum().item()
            / denom.item()
        )
        mean_ratio = float(((ratio * completion_mask).sum() / denom).item())

    return loss, {"train/kl": mean_kl, "train/clip_frac": clip_frac, "train/ratio": mean_ratio}


# ---------------------------------------------------------------------------
# Generic FSDP GRPO Trainer
# ---------------------------------------------------------------------------


class GRPOTrainer(BaseFSDPTrainer):
    """Reusable PyTorch FSDP GRPO trainer supporting any verifiable reward function."""

    def __init__(
        self,
        config: GRPOConfig,
        prompt_dataset: Dataset,
        reward_fn: RewardFn | CompositeReward | None = None,
    ) -> None:
        super().__init__(config)
        self.config: GRPOConfig = config
        self.prompt_dataset = prompt_dataset
        self.reward_fn = reward_fn or build_default_gsm8k_reward(
            accuracy_weight=config.accuracy_reward_weight,
            format_weight=config.format_reward_weight,
        )
        # Left-padding is critical for batched autoregressive `.generate()`!
        self.tokenizer.padding_side = "left"

        self.log_info(
            f"Initializing FSDP GRPO policy & frozen reference from {config.model_name_or_path}..."
        )
        raw_policy = self.load_causal_lm()
        raw_ref = copy.deepcopy(raw_policy)
        for param in raw_ref.parameters():
            param.requires_grad_(False)

        self.policy = wrap_model_fsdp(
            raw_policy,
            sharding_strategy=config.distributed.sharding_strategy,
            bf16=config.distributed.bf16,
            cpu_offload=config.distributed.cpu_offload,
            activation_checkpointing=config.distributed.activation_checkpointing,
        )
        self.ref_model = wrap_model_fsdp(
            raw_ref,
            sharding_strategy=config.distributed.sharding_strategy,
            bf16=config.distributed.bf16,
            cpu_offload=config.distributed.cpu_offload,
            activation_checkpointing=False,
        )
        self.ref_model.eval()

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
        )

    def _sample_prompt_batch(self, step: int) -> list[dict[str, str]]:
        """Deterministically partition prompts across ranks for this RL step."""
        rng = random.Random(self.config.distributed.seed + step * 997 + self.dist_info.rank)
        n = len(self.prompt_dataset)
        indices = [rng.randrange(n) for _ in range(self.config.prompts_per_rank_per_step)]
        return [self.prompt_dataset[i] for i in indices]

    @torch.no_grad()
    def _generate_group_rollouts(
        self,
        prompts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
        """Generate `G = group_size` completions per prompt using the current FSDP policy.

        Returns
        -------
        full_ids:        `[B*G, T]` token IDs (prompt + generated completion)
        attention_mask:  `[B*G, T]` attention mask
        completion_mask: `[B*G, T - 1]` mask selecting only generated tokens for RL loss
        completions:     Decoded completion strings of length `B * G`
        """
        g = self.config.group_size
        expanded_prompts = [p for p in prompts for _ in range(g)]
        enc = self.tokenizer(
            expanded_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        input_ids = enc["input_ids"].to(self.device)
        prompt_attn = enc["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        self.policy.eval()
        # Gather full weights across FSDP ranks so `.generate()` works cleanly with KV cache
        summon_ctx = (
            FSDP.summon_full_params(self.policy, writeback=False, recurse=True)
            if isinstance(self.policy, FSDP)
            else contextlib.nullcontext()
        )
        with summon_ctx:
            gen_model = self.policy.module if isinstance(self.policy, FSDP) else self.policy
            prev_cache = getattr(gen_model.config, "use_cache", False)
            gen_model.config.use_cache = True
            full_ids = gen_model.generate(
                input_ids=input_ids,
                attention_mask=prompt_attn,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=True,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            gen_model.config.use_cache = prev_cache

        completion_ids = full_ids[:, prompt_len:]
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

        # Build attention_mask (ignore left-pad in prompt AND pad tokens after EOS in completion)
        comp_non_pad = (completion_ids != self.tokenizer.pad_token_id).long()
        # Keep the first EOS token if present, mask tokens strictly after first EOS
        if self.tokenizer.eos_token_id is not None:
            is_eos = (completion_ids == self.tokenizer.eos_token_id).long()
            after_eos = torch.cumsum(is_eos, dim=1) - is_eos
            comp_non_pad = comp_non_pad * (after_eos == 0).long()

        full_attn = torch.cat([prompt_attn, comp_non_pad], dim=1)

        # Shifted mask aligned with `per_token_logprobs` (length T - 1)
        seq_len = full_ids.shape[1]
        comp_mask_full = torch.zeros((full_ids.shape[0], seq_len), device=self.device)
        comp_mask_full[:, prompt_len:] = comp_non_pad.float()
        completion_mask = comp_mask_full[:, 1:]

        return full_ids, full_attn, completion_mask, completions

    @torch.no_grad()
    def _compute_logprobs_batched(
        self,
        model: torch.nn.Module,
        full_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        model.eval()
        outputs = model(input_ids=full_ids, attention_mask=attention_mask)
        return per_token_logprobs(outputs.logits, full_ids)

    def train(self) -> dict[str, Any]:
        scheduler = self.build_cosine_scheduler(self.optimizer, self.config.total_steps)
        g = self.config.group_size
        self.log_info(
            f"Starting FSDP GRPO + RLVR | steps={self.config.total_steps} | "
            f"prompts/rank={self.config.prompts_per_rank_per_step} | group_size={g} | "
            f"world_size={self.dist_info.world_size}"
        )

        last_metrics: dict[str, float] = {}
        for step in range(1, self.config.total_steps + 1):
            batch_items = self._sample_prompt_batch(step)
            prompts = [item["prompt"] for item in batch_items]
            ground_truths = [item["ground_truth"] for item in batch_items for _ in range(g)]

            # 1. On-policy rollout generation (data-parallel across GPUs)
            full_ids, full_attn, completion_mask, completions = self._generate_group_rollouts(prompts)

            # 2. Verifiable reward scoring (RLVR)
            if isinstance(self.reward_fn, CompositeReward):
                reward_list, reward_metrics = self.reward_fn.score_with_breakdown(
                    completions, ground_truths
                )
            else:
                reward_list = self.reward_fn(completions, ground_truths)
                reward_metrics = {
                    "reward/total": sum(reward_list) / max(len(reward_list), 1)
                }

            rewards = torch.tensor(reward_list, device=self.device, dtype=torch.float32)
            advantages = compute_group_advantages(rewards, group_size=g)

            # 3. Cache old policy & frozen reference log-probabilities before updates
            old_logp = self._compute_logprobs_batched(self.policy, full_ids, full_attn)
            ref_logp = self._compute_logprobs_batched(self.ref_model, full_ids, full_attn)

            # 4. GRPO policy optimization over mini-batches
            self.policy.train()
            n_rollouts = full_ids.shape[0]
            mb_size = min(self.config.mini_batch_size, n_rollouts)
            step_loss = 0.0
            step_stats: dict[str, float] = {"train/kl": 0.0, "train/clip_frac": 0.0, "train/ratio": 0.0}
            n_updates = 0

            for _ in range(self.config.ppo_epochs):
                for start in range(0, n_rollouts, mb_size):
                    end = min(start + mb_size, n_rollouts)
                    self.optimizer.zero_grad(set_to_none=True)
                    outputs = self.policy(
                        input_ids=full_ids[start:end],
                        attention_mask=full_attn[start:end],
                    )
                    new_logp = per_token_logprobs(outputs.logits, full_ids[start:end])
                    loss, stats = compute_grpo_loss(
                        new_logp=new_logp,
                        old_logp=old_logp[start:end],
                        ref_logp=ref_logp[start:end],
                        advantages=advantages[start:end],
                        completion_mask=completion_mask[start:end],
                        clip_eps=self.config.clip_eps,
                        kl_coef=self.config.kl_coef,
                    )
                    loss.backward()
                    grad_norm = self.clip_gradients(self.policy)
                    self.optimizer.step()

                    step_loss += float(loss.item())
                    for k, v in stats.items():
                        step_stats[k] += v
                    n_updates += 1

            scheduler.step()

            avg_comp_len = float(completion_mask.sum(dim=1).mean().item())
            last_metrics = {
                "train/loss": step_loss / max(n_updates, 1),
                "train/grad_norm": grad_norm,
                "train/lr": float(scheduler.get_last_lr()[0]),
                "rollout/avg_tokens": avg_comp_len,
                **{k: v / max(n_updates, 1) for k, v in step_stats.items()},
                **reward_metrics,
            }

            if step % self.config.log_every == 0 or step == 1:
                self.log_metrics(step, last_metrics)

            if (
                self.config.save_every > 0
                and step % self.config.save_every == 0
                and step < self.config.total_steps
            ):
                self.save_checkpoint(self.policy, name=f"step-{step}")

        ckpt_path = self.save_checkpoint(self.policy, name="final")
        self.finish()
        return {
            "final_checkpoint": str(ckpt_path),
            "steps": self.config.total_steps,
            "metrics": last_metrics,
        }
