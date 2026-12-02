"""Prepare GSM8K into the Parquet schema expected by `verl`.

`verl` reads RL datasets from `.parquet` files containing:
  - `data_source`: string tag used to route samples to the right verifier
  - `prompt`: list of chat messages (`[{"role": "system", ...}, {"role": "user", ...}]`)
  - `ability`: task category (e.g. `"math"`)
  - `reward_model`: `{"style": "rule", "ground_truth": "<canonical answer>"}`
"""

from __future__ import annotations

from pathlib import Path

from src.data.gsm8k import DEFAULT_MATH_SYSTEM_PROMPT, extract_gsm8k_ground_truth, load_gsm8k_splits


def prepare_gsm8k_parquet(
    output_dir: str | Path,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = 256,
) -> tuple[Path, Path]:
    """Download GSM8K and write `train.parquet` and `test.parquet` in `verl` format."""
    import pandas as pd

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.parquet"
    test_path = out / "test.parquet"

    train_rows, eval_rows = load_gsm8k_splits(
        max_train_samples=max_train_samples,
        max_eval_samples=max_eval_samples,
    )

    def _convert(rows: list[dict], split: str) -> pd.DataFrame:
        converted = []
        for idx, row in enumerate(rows):
            gt = extract_gsm8k_ground_truth(row["answer"])
            converted.append(
                {
                    "data_source": "club_gsm8k_rlvr",
                    "prompt": [
                        {"role": "system", "content": DEFAULT_MATH_SYSTEM_PROMPT},
                        {"role": "user", "content": row["question"].strip()},
                    ],
                    "ability": "math",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": gt,
                    },
                    "extra_info": {"split": split, "index": idx},
                }
            )
        return pd.DataFrame(converted)

    _convert(train_rows, "train").to_parquet(train_path, index=False)
    _convert(eval_rows, "test").to_parquet(test_path, index=False)
    return train_path, test_path
