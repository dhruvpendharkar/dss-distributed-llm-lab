"""Generic PyTorch FSDP PPO (Proximal Policy Optimization) Trainer for LLMs.

Comparing PPO vs GRPO (see docs/assets/rlvr_grpo_vs_ppo.svg)
------------------------------------------------------------
- GRPO samples G rollouts per prompt and uses the group mean as a baseline (no critic!).
- PPO samples 1 rollout per prompt, maintains a learned Value Head V(s_t) that predicts
  expected return at EVERY token, shapes token rewards with `-beta * KL_t`, places the
  verifiable outcome reward R at the final completion token, and computes token-level
  Generalized Advantage Estimation (GAE):

      delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
      A_t     = delta_t + (gamma * lambda) * A_{t+1}

Why share the backbone with a Value Head (`CausalLMWithValueHead`)?
For small club-budget models (0.5B–3B), attaching a lightweight linear `v_head` onto the
policy's hidden states avoids doubling GPU memory with a separate Critic model while
demonstrating the exact PPO actor + critic + GAE objective cleanly under FSDP!
"""

from __future__ import annotations

import contextlib
import copy
import random
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import Dataset

from src.distributed.fsdp_utils import wrap_model_fsdp
from src.rewards.math_verifier import CompositeReward, RewardFn, build_default_gsm8k_reward
from src.trainers.base import BaseFSDPTrainer
from src.trainers.config import PPOConfig
from src.trainers.grpo import per_token_logprobs


class CausalLMWithValueHead(nn.Module):
    """Wraps any HuggingFace AutoModelForCausalLM with a scalar token-level Value Head."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy
        hidden_size = policy.config.hidden_size
        self.v_head = nn.Linear(hidden_size, 1)
        # Small init stabilizes early PPO value predictions
        nn.init.normal_(self.v_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.v_head.bias)

    @property
    def _no_split_modules(self) -> list[str]:
        return list(getattr(self.policy, "_no_split_modules", []) or [])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.policy(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        last_hidden = outputs.hidden_states[-1]
        # Values for predicting next-token return align with shifted completion tokens `[B, T-1]`
        values = self.v_head(last_hidden[:, :-1, :]).squeeze(-1).float()
        return outputs.logits, values


# ---------------------------------------------------------------------------
# Pure, CPU-testable PPO + GAE math primitives
# ---------------------------------------------------------------------------


def compute_gae(
    token_rewards: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute token-level Generalized Advantage Estimation (GAE) and value targets (returns).

    Parameters
    ----------
    token_rewards: `[B, L]` per-token rewards (KL penalty per token + terminal outcome reward)
    values:        `[B, L]` critic value estimates V(s_t)
    mask:          `[B, L]` 1.0 on active completion tokens, 0.0 on prompt/padding tokens

    Returns
    -------
    advantages:    `[B, L]` masked GAE advantages (whitened over active tokens)
    returns:       `[B, L]` target returns `advantages_raw + values` for value loss
    """
    bsz, seq_len = token_rewards.shape
    advantages = torch.zeros_like(token_rewards, dtype=torch.float32)
    last_gae = torch.zeros(bsz, device=token_rewards.device, dtype=torch.float32)
    next_value = torch.zeros(bsz, device=token_rewards.device, dtype=torch.float32)

    for t in reversed(range(seq_len)):
        m_t = mask[:, t]
        delta = token_rewards[:, t] + gamma * next_value * m_t - values[:, t]
        last_gae = (delta + gamma * gae_lambda * last_gae) * m_t
        advantages[:, t] = last_gae
        next_value = torch.where(m_t > 0.5, values[:, t], next_value)

    returns = advantages + values

    # Whiten advantages across active completion tokens for training stability
    active = mask > 0.5
    if active.any():
        adv_active = advantages[active]
        mean = adv_active.mean()
        std = adv_active.std(unbiased=False).clamp_min(1e-6)
        advantages = ((advantages - mean) / std) * mask

    return advantages, returns


def compute_ppo_losses(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    new_values: torch.Tensor,
    old_values: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    value_clip_eps: float = 0.2,
    vf_coef: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped PPO policy loss + clipped value function loss."""
    log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)

    pg_loss_1 = -advantages * ratio
    pg_loss_2 = -advantages * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss_per_tok = torch.maximum(pg_loss_1, pg_loss_2)

    # Clipped value loss prevents catastrophic value head updates
    v_clipped = old_values + torch.clamp(
        new_values - old_values, -value_clip_eps, value_clip_eps
    )
    vf_loss_1 = (new_values - returns).pow(2)
    vf_loss_2 = (v_clipped - returns).pow(2)
    vf_loss_per_tok = 0.5 * torch.maximum(vf_loss_1, vf_loss_2)

    denom = mask.sum().clamp_min(1.0)
    pg_loss = (pg_loss_per_tok * mask).sum() / denom
    vf_loss = (vf_loss_per_tok * mask).sum() / denom
    total_loss = pg_loss + vf_coef * vf_loss

    with torch.no_grad():
        clip_frac = float(
            (((ratio - 1.0).abs() > clip_eps).float() * mask).sum().item() / denom.item()
        )
    return total_loss, {
        "train/pg_loss": float(pg_loss.item()),
        "train/vf_loss": float(vf_loss.item()),
        "train/clip_frac": clip_frac,
    }


# ---------------------------------------------------------------------------
# Generic FSDP PPO Trainer
# ---------------------------------------------------------------------------


class PPOTrainer(BaseFSDPTrainer):
    """Reusable PyTorch FSDP PPO trainer (Actor + Value Head + Frozen Reference Model)."""

    def __init__(
        self,
        config: PPOConfig,
        prompt_dataset: Dataset,
        reward_fn: RewardFn | CompositeReward | None = None,
    ) -> None:
        super().__init__(config)
        self.config: PPOConfig = config
        self.prompt_dataset = prompt_dataset
        self.reward_fn = reward_fn or build_default_gsm8k_reward(
            accuracy_weight=config.accuracy_reward_weight,
            format_weight=config.format_reward_weight,
        )
        self.tokenizer.padding_side = "left"

        self.log_info(
            f"Initializing FSDP PPO Actor-Critic & frozen Reference from {config.model_name_or_path}..."
        )
        raw_lm = self.load_causal_lm()
        raw_ref = copy.deepcopy(raw_lm)
        for p in raw_ref.parameters():
            p.requires_grad_(False)

        raw_actor_critic = CausalLMWithValueHead(raw_lm)

        self.actor_critic = wrap_model_fsdp(
            raw_actor_critic,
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
            self.actor_critic.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
        )

    def _sample_prompt_batch(self, step: int) -> list[dict[str, str]]:
        rng = random.Random(self.config.distributed.seed + step * 1009 + self.dist_info.rank)
        n = len(self.prompt_dataset)
        indices = [rng.randrange(n) for _ in range(self.config.prompts_per_rank_per_step)]
        return [self.prompt_dataset[i] for i in indices]

    @torch.no_grad()
    def _generate_rollouts(
        self,
        prompts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        input_ids = enc["input_ids"].to(self.device)
        prompt_attn = enc["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        self.actor_critic.eval()
        summon_ctx = (
            FSDP.summon_full_params(self.actor_critic, writeback=False, recurse=True)
            if isinstance(self.actor_critic, FSDP)
            else contextlib.nullcontext()
        )
        with summon_ctx:
            wrapper = (
                self.actor_critic.module
                if isinstance(self.actor_critic, FSDP)
                else self.actor_critic
            )
            gen_model = wrapper.policy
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

        comp_non_pad = (completion_ids != self.tokenizer.pad_token_id).long()
        if self.tokenizer.eos_token_id is not None:
            is_eos = (completion_ids == self.tokenizer.eos_token_id).long()
            after_eos = torch.cumsum(is_eos, dim=1) - is_eos
            comp_non_pad = comp_non_pad * (after_eos == 0).long()

        full_attn = torch.cat([prompt_attn, comp_non_pad], dim=1)
        comp_mask_full = torch.zeros_like(full_ids, dtype=torch.float32)
        comp_mask_full[:, prompt_len:] = comp_non_pad.float()
        completion_mask = comp_mask_full[:, 1:]
        return full_ids, full_attn, completion_mask, completions

    def train(self) -> dict[str, Any]:
        scheduler = self.build_cosine_scheduler(self.optimizer, self.config.total_steps)
        self.log_info(
            f"Starting FSDP PPO | steps={self.config.total_steps} | "
            f"prompts/rank={self.config.prompts_per_rank_per_step} | "
            f"world_size={self.dist_info.world_size}"
        )

        last_metrics: dict[str, float] = {}
        for step in range(1, self.config.total_steps + 1):
            batch_items = self._sample_prompt_batch(step)
            prompts = [item["prompt"] for item in batch_items]
            ground_truths = [item["ground_truth"] for item in batch_items]

            # 1. Sample rollouts
            full_ids, full_attn, completion_mask, completions = self._generate_rollouts(prompts)

            # 2. Score terminal verifiable rewards
            if isinstance(self.reward_fn, CompositeReward):
                reward_list, reward_metrics = self.reward_fn.score_with_breakdown(
                    completions, ground_truths
                )
            else:
                reward_list = self.reward_fn(completions, ground_truths)
                reward_metrics = {
                    "reward/total": sum(reward_list) / max(len(reward_list), 1)
                }
            outcome_rewards = torch.tensor(reward_list, device=self.device, dtype=torch.float32)

            # 3. Compute old policy logprobs, critic values, and frozen reference logprobs
            with torch.no_grad():
                self.actor_critic.eval()
                old_logits, old_values = self.actor_critic(full_ids, full_attn)
                old_logp = per_token_logprobs(old_logits, full_ids)

                ref_logits = self.ref_model(input_ids=full_ids, attention_mask=full_attn).logits
                ref_logp = per_token_logprobs(ref_logits, full_ids)

                # Per-token KL penalty + terminal verifiable reward on each sequence's last token
                kl_per_tok = (old_logp - ref_logp) * completion_mask
                token_rewards = -self.config.kl_coef * kl_per_tok
                for b in range(full_ids.shape[0]):
                    active_idx = torch.nonzero(completion_mask[b] > 0.5, as_tuple=False)
                    if active_idx.numel() > 0:
                        last_t = int(active_idx[-1].item())
                        token_rewards[b, last_t] += outcome_rewards[b]

                advantages, returns = compute_gae(
                    token_rewards=token_rewards,
                    values=old_values,
                    mask=completion_mask,
                    gamma=self.config.gamma,
                    gae_lambda=self.config.gae_lambda,
                )

            # 4. PPO actor-critic updates
            self.actor_critic.train()
            n_rollouts = full_ids.shape[0]
            mb_size = min(self.config.mini_batch_size, n_rollouts)
            step_loss = 0.0
            agg_stats = {"train/pg_loss": 0.0, "train/vf_loss": 0.0, "train/clip_frac": 0.0}
            n_updates = 0

            for _ in range(self.config.ppo_epochs):
                for start in range(0, n_rollouts, mb_size):
                    end = min(start + mb_size, n_rollouts)
                    self.optimizer.zero_grad(set_to_none=True)
                    new_logits, new_values = self.actor_critic(
                        full_ids[start:end], full_attn[start:end]
                    )
                    new_logp = per_token_logprobs(new_logits, full_ids[start:end])
                    loss, stats = compute_ppo_losses(
                        new_logp=new_logp,
                        old_logp=old_logp[start:end],
                        new_values=new_values,
                        old_values=old_values[start:end],
                        advantages=advantages[start:end],
                        returns=returns[start:end],
                        mask=completion_mask[start:end],
                        clip_eps=self.config.clip_eps,
                        value_clip_eps=self.config.value_clip_eps,
                        vf_coef=self.config.vf_coef,
                    )
                    loss.backward()
                    grad_norm = self.clip_gradients(self.actor_critic)
                    self.optimizer.step()

                    step_loss += float(loss.item())
                    for k, v in stats.items():
                        agg_stats[k] += v
                    n_updates += 1

            scheduler.step()

            mean_kl = float(
                (kl_per_tok.sum() / completion_mask.sum().clamp_min(1.0)).item()
            )
            last_metrics = {
                "train/loss": step_loss / max(n_updates, 1),
                "train/kl": mean_kl,
                "train/grad_norm": grad_norm,
                "train/lr": float(scheduler.get_last_lr()[0]),
                "rollout/avg_tokens": float(completion_mask.sum(dim=1).mean().item()),
                **{k: v / max(n_updates, 1) for k, v in agg_stats.items()},
                **reward_metrics,
            }

            if step % self.config.log_every == 0 or step == 1:
                self.log_metrics(step, last_metrics)

            if (
                self.config.save_every > 0
                and step % self.config.save_every == 0
                and step < self.config.total_steps
            ):
                self.save_checkpoint(self.actor_critic, name=f"step-{step}")

        ckpt_path = self.save_checkpoint(self.actor_critic, name="final")
        self.finish()
        return {
            "final_checkpoint": str(ckpt_path),
            "steps": self.config.total_steps,
            "metrics": last_metrics,
        }
