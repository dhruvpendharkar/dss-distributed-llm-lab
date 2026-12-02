"""Verifiable Math Reward Functions (RLVR) for GSM8K and math reasoning tasks.

What is RLVR (Reinforcement Learning with Verifiable Rewards)?
--------------------------------------------------------------
Traditional RLHF trains a separate neural Reward Model (RM) from human preference labels,
which is expensive and vulnerable to reward hacking. In domains with objective ground truth
(math, code execution, formal proofs), we replace the neural RM with a deterministic
programmatic **verifier**!

Here, a rollout receives:
  1. `math_accuracy_reward`: 1.0 if the extracted final answer numerically matches ground truth,
     else 0.0.
  2. `format_reward`: Small shaping reward (e.g., +0.15) for structuring reasoning inside
     `<think>...</think>` and `<answer>...</answer>` tags.

Club members can easily write custom reward functions with the exact same signature:
    def my_reward(completions: list[str], ground_truths: list[str], **kwargs) -> list[float]
and pass them to `GRPOTrainer` or `PPOTrainer`!
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Callable, Protocol


class RewardFn(Protocol):
    """Protocol satisfied by any RLVR reward function or callable reward model."""

    def __call__(
        self,
        completions: list[str],
        ground_truths: list[str],
        **kwargs: Any,
    ) -> list[float]: ...


def extract_predicted_answer(text: str) -> str | None:
    """Extract the final answer from a model completion using common math conventions.

    Priority order:
      1. `<answer>...</answer>` (our primary RLVR format)
      2. `\\boxed{...}` (common in Qwen / MATH datasets)
      3. `#### ...` (native GSM8K format)
      4. Fallback: last standalone number in the response
    """
    if not text:
        return None

    # 1. <answer>...</answer> (take the last occurrence if multiple exist)
    tag_matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if tag_matches:
        return tag_matches[-1].strip()

    # 2. \boxed{...} with basic single-level brace handling
    boxed_matches = re.findall(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if boxed_matches:
        return boxed_matches[-1].strip()

    # 3. #### <answer>
    hash_matches = re.findall(r"####\s*([^\n]+)", text)
    if hash_matches:
        return hash_matches[-1].strip()

    # 4. Fallback: last signed integer/decimal/fraction in the text
    num_matches = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", text)
    if num_matches:
        return num_matches[-1].strip()

    return None


def normalize_number(raw: str | None) -> Fraction | None:
    """Normalize a math answer string into an exact `Fraction` for lossless comparison.

    Handles currency symbols (`$42`), commas (`1,200`), percentages (`50%` -> `50`),
    trailing periods (`42.`), fractions (`3/4`), and decimals (`42.0` == `42`).
    """
    if raw is None:
        return None

    cleaned = raw.strip()
    # Strip surrounding LaTeX math delimiters or currency/unit decorations
    cleaned = cleaned.replace("$", "").replace(",", "").replace("%", "").strip()
    cleaned = cleaned.rstrip(".")
    # Remove simple LaTeX \frac{a}{b} -> a/b
    frac_match = re.fullmatch(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", cleaned)
    if frac_match:
        cleaned = f"{frac_match.group(1)}/{frac_match.group(2)}"

    # Extract the numeric token if minor trailing unit text remains (e.g., "42 apples")
    token_match = re.search(r"-?\d+(?:\.\d+)?(?:/\d+)?", cleaned)
    if not token_match:
        return None
    token = token_match.group(0)

    try:
        if "/" in token:
            return Fraction(token)
        return Fraction(Decimal(token))
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None


def is_math_equivalent(predicted: str | None, ground_truth: str) -> bool:
    """Check exact numeric equivalence between predicted answer and ground truth."""
    pred_val = normalize_number(predicted)
    gt_val = normalize_number(ground_truth)
    if pred_val is not None and gt_val is not None:
        return pred_val == gt_val
    if predicted is None:
        return False
    return predicted.strip().lower() == ground_truth.strip().lower()


def math_accuracy_reward(
    completions: list[str],
    ground_truths: list[str],
    **_: Any,
) -> list[float]:
    """Binary verifiable reward: 1.0 for exact numeric match, 0.0 otherwise."""
    rewards: list[float] = []
    for completion, gt in zip(completions, ground_truths):
        pred = extract_predicted_answer(completion)
        rewards.append(1.0 if is_math_equivalent(pred, gt) else 0.0)
    return rewards


def format_reward(
    completions: list[str],
    ground_truths: list[str] | None = None,
    **_: Any,
) -> list[float]:
    """Reward structured `<think>...</think>` followed by `<answer>...</answer>` formatting.

    Gives:
      - 1.0 if both tags appear in order with non-empty reasoning and answer
      - 0.5 if `<answer>...</answer>` is present without `<think>...</think>`
      - 0.0 otherwise
    """
    pattern_full = re.compile(
        r"<think>\s*.+?\s*</think>\s*<answer>\s*.+?\s*</answer>",
        flags=re.DOTALL | re.IGNORECASE,
    )
    pattern_ans = re.compile(r"<answer>\s*.+?\s*</answer>", flags=re.DOTALL | re.IGNORECASE)

    scores: list[float] = []
    for text in completions:
        if pattern_full.search(text):
            scores.append(1.0)
        elif pattern_ans.search(text):
            scores.append(0.5)
        else:
            scores.append(0.0)
    return scores


@dataclass
class WeightedReward:
    name: str
    fn: Callable[..., list[float]]
    weight: float = 1.0


class CompositeReward:
    """Combine multiple verifiable reward functions with weights and per-component metrics."""

    def __init__(self, components: list[WeightedReward]) -> None:
        self.components = components

    def score_with_breakdown(
        self,
        completions: list[str],
        ground_truths: list[str],
        **kwargs: Any,
    ) -> tuple[list[float], dict[str, float]]:
        totals = [0.0] * len(completions)
        metrics: dict[str, float] = {}

        for comp in self.components:
            vals = comp.fn(completions, ground_truths, **kwargs)
            mean_val = sum(vals) / max(len(vals), 1)
            metrics[f"reward/{comp.name}"] = mean_val
            for i, v in enumerate(vals):
                totals[i] += comp.weight * v

        metrics["reward/total"] = sum(totals) / max(len(totals), 1)
        return totals, metrics

    def __call__(
        self,
        completions: list[str],
        ground_truths: list[str],
        **kwargs: Any,
    ) -> list[float]:
        totals, _ = self.score_with_breakdown(completions, ground_truths, **kwargs)
        return totals


def build_default_gsm8k_reward(
    accuracy_weight: float = 1.0,
    format_weight: float = 0.15,
) -> CompositeReward:
    """Default RLVR reward for GSM8K: exact math accuracy + light format shaping."""
    return CompositeReward(
        [
            WeightedReward(name="accuracy", fn=math_accuracy_reward, weight=accuracy_weight),
            WeightedReward(name="format", fn=format_reward, weight=format_weight),
        ]
    )
