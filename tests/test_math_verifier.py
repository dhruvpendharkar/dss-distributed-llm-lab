"""Local CPU unit tests for RLVR math verification and GSM8K data formatting."""

from src.data.gsm8k import (
    extract_gsm8k_ground_truth,
    format_gsm8k_sft_target,
    mask_prompt_labels,
)
from src.rewards.math_verifier import (
    build_default_gsm8k_reward,
    extract_predicted_answer,
    format_reward,
    is_math_equivalent,
    math_accuracy_reward,
)


def test_gsm8k_ground_truth_and_sft_formatting() -> None:
    raw = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n48+24 = <<48+24=72>>72.\n#### 72"
    assert extract_gsm8k_ground_truth(raw) == "72"

    formatted = format_gsm8k_sft_target(raw)
    assert "<think>" in formatted and "</think>" in formatted
    assert "<answer>72</answer>" in formatted
    assert "<<" not in formatted  # Calculator markup stripped cleanly


def test_answer_extraction_formats() -> None:
    assert extract_predicted_answer("<think>2+2=4</think>\n<answer>4</answer>") == "4"
    assert extract_predicted_answer("Therefore the answer is \\boxed{1,250}.") == "1,250"
    assert extract_predicted_answer("Step 1...\n#### -15.5") == "-15.5"
    assert extract_predicted_answer("So the final total is 42.") == "42"


def test_numeric_equivalence() -> None:
    assert is_math_equivalent("$1,200.00", "1200")
    assert is_math_equivalent("3/4", "0.75")
    assert is_math_equivalent("\\frac{6}{8}", "0.75")
    assert is_math_equivalent("42 apples", "42")
    assert not is_math_equivalent("41", "42")
    assert not is_math_equivalent(None, "42")


def test_composite_rlvr_reward() -> None:
    reward_fn = build_default_gsm8k_reward(accuracy_weight=1.0, format_weight=0.15)
    completions = [
        "<think>6 * 7 = 42</think>\n<answer>42</answer>",
        "<think>6 * 7 = 40</think>\n<answer>40</answer>",
        "The answer is 42",
    ]
    ground_truths = ["42", "42", "42"]

    totals, metrics = reward_fn.score_with_breakdown(completions, ground_truths)
    assert abs(totals[0] - 1.15) < 1e-6  # Right answer + full format
    assert abs(totals[1] - 0.15) < 1e-6  # Wrong answer + full format
    assert abs(totals[2] - 1.00) < 1e-6  # Right answer + no tags
    assert abs(metrics["reward/accuracy"] - (2 / 3)) < 1e-6
    assert math_accuracy_reward(completions, ground_truths) == [1.0, 0.0, 1.0]
    assert format_reward(completions) == [1.0, 1.0, 0.0]


def test_sft_prompt_label_masking() -> None:
    full_ids = [10, 11, 12, 13, 14, 15]
    labels = mask_prompt_labels(full_ids, prompt_len=3)
    assert labels == [-100, -100, -100, 13, 14, 15]
