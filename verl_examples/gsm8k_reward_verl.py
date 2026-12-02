"""Custom `verl` reward function reusing our repository's RLVR math verifier.

How `verl` invokes this file
----------------------------
In `modal_verl_grpo_gsm8k.py`, we pass:
    custom_reward_function.path=/root/verl_examples/gsm8k_reward_verl.py
    custom_reward_function.name=compute_score

`verl` calls `compute_score(data_source, solution_str, ground_truth, extra_info)` on every
generated rollout from vLLM! Reusing `src/rewards/math_verifier.py` ensures our PyTorch FSDP
GRPO starter and our `verl` GRPO run optimize the EXACT same verifiable reward.
"""

from __future__ import annotations

from typing import Any

from src.rewards.math_verifier import format_reward, math_accuracy_reward


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Compute scalar RLVR reward for a single `verl` rollout."""
    del data_source, extra_info
    acc = math_accuracy_reward([solution_str], [ground_truth])[0]
    fmt = format_reward([solution_str], [ground_truth])[0]
    return float(1.0 * acc + 0.15 * fmt)
