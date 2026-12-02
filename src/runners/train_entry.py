"""Distributed `torchrun` training entrypoint executed INSIDE Modal GPU containers.

How Modal calls this script
---------------------------
Inside a Modal function (e.g., `starters/01_sft_gsm8k.py` or `intermediate/custom_grpo_template.py`),
our launcher serializes the chosen `SFTConfig`, `GRPOConfig`, or `PPOConfig` to a JSON file and runs:

    torchrun --nproc_per_node=2 -m src.runners.train_entry --algo grpo --config /tmp/run_config.json

Each GPU process executes `main()` independently with its own `RANK` and `LOCAL_RANK`.
"""

from __future__ import annotations

import argparse
import importlib
from typing import Any

from transformers import AutoTokenizer

from src.data.gsm8k import GSM8KPromptDataset, GSM8KSFTDataset, load_gsm8k_splits
from src.distributed.fsdp_utils import cleanup_distributed
from src.trainers.config import GRPOConfig, PPOConfig, SFTConfig
from src.trainers.grpo import GRPOTrainer
from src.trainers.ppo import PPOTrainer
from src.trainers.sft import SFTTrainer


def _load_custom_reward(reward_spec: str | None) -> Any:
    """Optionally load a user-defined reward function via `module.path:callable_name`."""
    if not reward_spec:
        return None
    module_name, fn_name = reward_spec.split(":", 1)
    mod = importlib.import_module(module_name)
    obj = getattr(mod, fn_name)
    # Support either a factory returning a RewardFn or a direct RewardFn callable
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed FSDP Trainer Entrypoint")
    parser.add_argument("--algo", choices=["sft", "grpo", "ppo"], required=True)
    parser.add_argument("--config", type=str, required=True, help="Path to JSON trainer config")
    parser.add_argument(
        "--reward-fn",
        type=str,
        default=None,
        help="Optional custom reward callable as `module.path:function_name` (for grpo/ppo)",
    )
    args = parser.parse_args()

    try:
        if args.algo == "sft":
            cfg = SFTConfig.from_json(args.config)
            train_rows, eval_rows = load_gsm8k_splits(
                dataset_name=cfg.dataset_name,
                dataset_config=cfg.dataset_config,
                max_train_samples=cfg.max_train_samples,
                max_eval_samples=cfg.max_eval_samples,
            )
            tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, trust_remote_code=True)
            train_ds = GSM8KSFTDataset(train_rows, tokenizer, max_length=cfg.max_seq_length)
            eval_ds = GSM8KSFTDataset(eval_rows, tokenizer, max_length=cfg.max_seq_length)
            trainer = SFTTrainer(cfg, train_dataset=train_ds, eval_dataset=eval_ds)
            trainer.train()

        elif args.algo == "grpo":
            cfg = GRPOConfig.from_json(args.config)
            train_rows, _ = load_gsm8k_splits(
                dataset_name=cfg.dataset_name,
                dataset_config=cfg.dataset_config,
                max_train_samples=cfg.max_train_samples,
                max_eval_samples=0,
            )
            tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, trust_remote_code=True)
            prompt_ds = GSM8KPromptDataset(train_rows, tokenizer)
            reward_fn = _load_custom_reward(args.reward_fn)
            trainer = GRPOTrainer(cfg, prompt_dataset=prompt_ds, reward_fn=reward_fn)
            trainer.train()

        elif args.algo == "ppo":
            cfg = PPOConfig.from_json(args.config)
            train_rows, _ = load_gsm8k_splits(
                dataset_name=cfg.dataset_name,
                dataset_config=cfg.dataset_config,
                max_train_samples=cfg.max_train_samples,
                max_eval_samples=0,
            )
            tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, trust_remote_code=True)
            prompt_ds = GSM8KPromptDataset(train_rows, tokenizer)
            reward_fn = _load_custom_reward(args.reward_fn)
            trainer = PPOTrainer(cfg, prompt_dataset=prompt_ds, reward_fn=reward_fn)
            trainer.train()

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
