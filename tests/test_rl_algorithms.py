"""Local CPU unit tests for GRPO, PPO/GAE math primitives, and trainer config serialization."""

from pathlib import Path

import pytest

from src.trainers.config import DistributedConfig, GRPOConfig, PPOConfig, SFTConfig


def test_config_json_roundtrip(tmp_path: Path) -> None:
    sft = SFTConfig(
        model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
        output_dir="/checkpoints/test-sft",
        distributed=DistributedConfig(sharding_strategy="SHARD_GRAD_OP", bf16=True),
    )
    path = sft.to_json(tmp_path / "sft.json")
    loaded = SFTConfig.from_json(path)
    assert loaded.model_name_or_path == sft.model_name_or_path
    assert loaded.distributed.sharding_strategy == "SHARD_GRAD_OP"

    grpo = GRPOConfig(group_size=8, kl_coef=0.02)
    g_loaded = GRPOConfig.from_json(grpo.to_json(tmp_path / "grpo.json"))
    assert g_loaded.group_size == 8 and g_loaded.kl_coef == 0.02

    ppo = PPOConfig(gae_lambda=0.92, vf_coef=0.25)
    p_loaded = PPOConfig.from_json(ppo.to_json(tmp_path / "ppo.json"))
    assert p_loaded.gae_lambda == 0.92 and p_loaded.vf_coef == 0.25


def test_grpo_group_advantages() -> None:
    torch = pytest.importorskip("torch")
    from src.trainers.grpo import compute_group_advantages

    # Prompt 1 has mixed rewards [0, 1, 0, 1]; Prompt 2 has identical rewards [1, 1, 1, 1]
    rewards = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    adv = compute_group_advantages(rewards, group_size=4)

    # Group 1 should have mean ~0 and opposite signs for 0 vs 1
    assert abs(float(adv[:4].mean().item())) < 1e-5
    assert adv[1] > 0.9 and adv[0] < -0.9
    # Group 2 (zero variance) must produce cleanly zero advantages
    assert torch.allclose(adv[4:], torch.zeros(4))


def test_grpo_loss_zero_kl_when_policy_equals_ref() -> None:
    torch = pytest.importorskip("torch")
    from src.trainers.grpo import compute_grpo_loss

    logp = torch.tensor([[-0.5, -1.0, -0.2], [-0.4, -0.8, -0.3]], requires_grad=True)
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 0.0]])

    loss, stats = compute_grpo_loss(
        new_logp=logp,
        old_logp=logp.detach(),
        ref_logp=logp.detach(),
        advantages=adv,
        completion_mask=mask,
        clip_eps=0.2,
        kl_coef=0.05,
    )
    loss.backward()
    assert abs(stats["train/kl"]) < 1e-6
    assert abs(stats["train/ratio"] - 1.0) < 1e-6
    assert logp.grad is not None
    # Masked prompt token (col 0) must receive zero gradient
    assert torch.allclose(logp.grad[:, 0], torch.zeros(2))


def test_ppo_gae_and_losses() -> None:
    torch = pytest.importorskip("torch")
    from src.trainers.ppo import compute_gae, compute_ppo_losses

    token_rewards = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    values = torch.tensor([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])
    mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])

    advantages, returns = compute_gae(token_rewards, values, mask, gamma=1.0, gae_lambda=0.95)
    # Prompt position (col 0) must be masked to 0
    assert torch.allclose(advantages[:, 0], torch.zeros(2))
    # Winning trajectory (row 0) should have higher return than losing trajectory (row 1)
    assert returns[0, 2] > returns[1, 2]

    new_logp = torch.tensor([[-0.5, -0.4, -0.3], [-0.5, -0.6, -0.2]], requires_grad=True)
    new_vals = values.clone().detach().requires_grad_(True)

    loss, stats = compute_ppo_losses(
        new_logp=new_logp,
        old_logp=new_logp.detach(),
        new_values=new_vals,
        old_values=values,
        advantages=advantages,
        returns=returns,
        mask=mask,
    )
    loss.backward()
    assert loss.isfinite()
    assert "train/pg_loss" in stats and "train/vf_loss" in stats
