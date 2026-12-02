"""GSM8K dataset formatting for SFT and RLVR (GRPO / PPO).

Design choice for club learners
-------------------------------
We use a clean, explicit reasoning format inspired by DeepSeek-R1 / RLVR math recipes:

    <think>
    Step-by-step arithmetic reasoning...
    </think>
    <answer>42</answer>

Why?
1. SFT teaches the small Qwen model the `<think>...</think><answer>...</answer>` structure
   from GSM8K's human-written rationales.
2. GRPO / PPO with RLVR can then *verifiably* grade the model's rollouts with exact
   arithmetic equivalence + a format bonus — no expensive learned reward model required!
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

try:
    from torch.utils.data import Dataset as _BaseDataset
except ImportError:  # Allows laptop Modal CLI & CPU unit tests without local PyTorch
    _BaseDataset = object  # type: ignore[assignment,misc]

DEFAULT_MATH_SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step inside "
    "<think>...</think> tags, and put ONLY the final numeric answer inside "
    "<answer>...</answer> tags."
)


def extract_gsm8k_ground_truth(answer_field: str) -> str:
    """Extract the canonical final numeric answer after `####` in GSM8K."""
    match = re.search(r"####\s*(.+)", answer_field)
    if match:
        return match.group(1).strip().replace(",", "")
    return answer_field.strip().replace(",", "")


def format_gsm8k_sft_target(answer_field: str) -> str:
    """Convert raw GSM8K rationale + `#### answer` into `<think>...</think>\\n<answer>...</answer>`."""
    if "####" in answer_field:
        reasoning, final_ans = answer_field.split("####", 1)
    else:
        reasoning, final_ans = "", answer_field
    # Clean GSM8K calculator annotations like `<<48/2=24>>` for cleaner natural reasoning
    reasoning = re.sub(r"<<[^>]+>>", "", reasoning).strip()
    final_ans = final_ans.strip().replace(",", "")
    return f"<think>\n{reasoning}\n</think>\n<answer>{final_ans}</answer>"


def build_math_messages(
    question: str,
    answer: str | None = None,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build ChatML-compatible messages for Qwen / Llama instruct tokenizers."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question.strip()},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def render_prompt_text(
    tokenizer: Any,
    question: str,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
) -> str:
    """Render a prompt ready for generation (with assistant turn prefix)."""
    messages = build_math_messages(question, answer=None, system_prompt=system_prompt)
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"System: {system_prompt}\nUser: {question.strip()}\nAssistant:\n"


def mask_prompt_labels(
    full_input_ids: list[int],
    prompt_len: int,
    ignore_index: int = -100,
) -> list[int]:
    """Mask prompt tokens with -100 so SFT cross-entropy loss ONLY trains on the assistant response.

    Why?
    If we compute loss on the system prompt and user question, the model wastes capacity
    memorizing prompts instead of learning to reason and answer math problems.
    """
    prompt_len = min(prompt_len, len(full_input_ids))
    return [ignore_index] * prompt_len + list(full_input_ids[prompt_len:])


class GSM8KSFTDataset(_BaseDataset):
    """Tokenized GSM8K dataset for Supervised Fine-Tuning with assistant-only loss masking."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 1024,
        system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        eos = tokenizer.eos_token or ""

        for row in records:
            question = row["question"]
            target_text = format_gsm8k_sft_target(row["answer"])
            prompt_text = render_prompt_text(tokenizer, question, system_prompt)
            full_text = prompt_text + target_text + eos

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )["input_ids"]

            labels = mask_prompt_labels(full_ids, prompt_len=len(prompt_ids))
            # Skip pathological examples where truncation removed the entire answer
            if all(lbl == -100 for lbl in labels):
                continue

            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class GSM8KPromptDataset(_BaseDataset):
    """Prompt + ground-truth dataset for on-policy RLVR (GRPO and PPO)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
    ) -> None:
        self.samples: list[dict[str, str]] = []
        for row in records:
            question = row["question"].strip()
            gt = extract_gsm8k_ground_truth(row["answer"])
            prompt_text = render_prompt_text(tokenizer, question, system_prompt)
            self.samples.append(
                {
                    "question": question,
                    "prompt": prompt_text,
                    "ground_truth": gt,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return self.samples[idx]


def sft_collate_fn(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, "torch.Tensor"]:
    """Right-pad variable-length SFT sequences in a mini-batch."""
    import torch

    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids, attention_mask, labels = [], [], []
    for item in batch:
        pad_n = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad_n)
        attention_mask.append(item["attention_mask"] + [0] * pad_n)
        labels.append(item["labels"] + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def load_gsm8k_splits(
    dataset_name: str = "openai/gsm8k",
    dataset_config: str = "main",
    max_train_samples: int | None = None,
    max_eval_samples: int | None = 200,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load GSM8K train and test splits from HuggingFace Hub (cached in Modal Volume)."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, dataset_config)
    train_rows = list(ds["train"])
    eval_rows = list(ds["test"])

    if max_train_samples is not None:
        train_rows = train_rows[:max_train_samples]
    if max_eval_samples is not None:
        eval_rows = eval_rows[:max_eval_samples]

    return train_rows, eval_rows
