"""Starter 04: Distributed Tensor-Parallel Inference & GSM8K Evaluation with vLLM on Modal.

Why Tensor Parallelism (TP) instead of FSDP for Inference?
----------------------------------------------------------
See `docs/assets/tensor_parallelism.svg` for the full visual breakdown!

  - During **Training (FSDP)**: We process huge batches of long sequences and store massive
    gradients + Adam optimizer states. Sharding layers and running `AllGather` per layer is
    compute-bound and hides communication cleanly.
  - During **Inference (vLLM TP)**: Autoregressive decoding generates 1 token at a time and is
    *memory-bandwidth bound*. Instead of gathering whole weight matrices on every token,
    **Tensor Parallelism** splits each Attention block (by attention heads) and MLP block
    (column-parallel up-proj -> GeLU/SiLU -> row-parallel down-proj) permanently across GPUs,
    synchronizing only the small activation vector via a single fast NVLink `AllReduce` per block!

Two modes in this single file
-----------------------------
1. **Batch GSM8K Evaluation** (measure accuracy before & after SFT / GRPO / PPO!):
       # Evaluate base Qwen2.5-1.5B-Instruct
       modal run starters/04_vllm_eval_and_serve.py

       # Evaluate your trained GRPO checkpoint saved on the Modal Volume!
       modal run starters/04_vllm_eval_and_serve.py --model-path /checkpoints/qwen25-1.5b-grpo-rlvr-gsm8k/final

2. **OpenAI-Compatible Live API Server** (auto-scales to zero when idle!):
       modal deploy starters/04_vllm_eval_and_serve.py
"""

from __future__ import annotations

import os
import subprocess

import modal

from modal_infra.images import build_vllm_image
from modal_infra.storage import CHECKPOINTS_VOLUME, HF_CACHE_VOLUME, VOLUME_MOUNTS, get_optional_secrets
from src.data.gsm8k import DEFAULT_MATH_SYSTEM_PROMPT, extract_gsm8k_ground_truth, load_gsm8k_splits
from src.rewards.math_verifier import extract_predicted_answer, format_reward, math_accuracy_reward

app = modal.App("club-starter-04-vllm-tp-inference")
image = build_vllm_image()

# Tensor Parallel size MUST divide the model's number of KV attention heads evenly!
# Qwen2.5-1.5B has 12 query heads and 2 KV heads -> TP=2 divides cleanly!
# (For 1-GPU serving of small models, set TP_SIZE=1 and GPU_SPEC="L40S:1".)
TP_SIZE = 2
GPU_SPEC = f"L40S:{TP_SIZE}"
VLLM_PORT = 8000

# Model served by `modal deploy` (change to a `/checkpoints/.../final` path to serve your trained model!)
SERVED_MODEL = os.environ.get("SERVED_MODEL_PATH", "Qwen/Qwen2.5-1.5B-Instruct")


# ---------------------------------------------------------------------------
# Mode 1: Distributed Tensor-Parallel Batch Evaluation on GSM8K
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes=VOLUME_MOUNTS,
    secrets=get_optional_secrets(use_hf_secret=False),
    timeout=60 * 30,
)
def evaluate_gsm8k_vllm(
    model_path: str,
    num_samples: int = 200,
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> dict:
    """Evaluate a HuggingFace model or Volume checkpoint on GSM8K using Tensor-Parallel vLLM."""
    from vllm import LLM, SamplingParams

    # Reload Volumes so checkpoints freshly written by Starter 01/02/03 are visible!
    HF_CACHE_VOLUME.reload()
    CHECKPOINTS_VOLUME.reload()

    _, test_rows = load_gsm8k_splits(max_train_samples=0, max_eval_samples=num_samples)

    print(
        f"[vLLM Eval] Loading '{model_path}' with tensor_parallel_size={TP_SIZE} on {GPU_SPEC}...",
        flush=True,
    )
    # `tensor_parallel_size=TP_SIZE` spawns TP_SIZE GPU workers inside this Modal container
    # connected over NCCL/NVLink, splitting every Transformer layer's matrices across GPUs!
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TP_SIZE,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()

    prompts: list[str] = []
    ground_truths: list[str] = []
    for row in test_rows:
        messages = [
            {"role": "system", "content": DEFAULT_MATH_SYSTEM_PROMPT},
            {"role": "user", "content": row["question"].strip()},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt)
        ground_truths.append(extract_gsm8k_ground_truth(row["answer"]))

    sampling = SamplingParams(
        temperature=temperature,
        top_p=1.0 if temperature == 0.0 else 0.95,
        max_tokens=max_tokens,
    )

    # vLLM Continuous Batching + PagedAttention processes all `num_samples` prompts at peak GPU util!
    outputs = llm.generate(prompts, sampling)
    completions = [out.outputs[0].text for out in outputs]

    acc_scores = math_accuracy_reward(completions, ground_truths)
    fmt_scores = format_reward(completions, ground_truths)

    accuracy = sum(acc_scores) / max(len(acc_scores), 1)
    format_rate = sum(fmt_scores) / max(len(fmt_scores), 1)

    preview = []
    for i in range(min(3, len(test_rows))):
        preview.append(
            {
                "question": test_rows[i]["question"][:140],
                "ground_truth": ground_truths[i],
                "predicted": extract_predicted_answer(completions[i]),
                "correct": bool(acc_scores[i] > 0.5),
            }
        )

    HF_CACHE_VOLUME.commit()
    return {
        "model_path": model_path,
        "tensor_parallel_size": TP_SIZE,
        "num_samples": len(test_rows),
        "gsm8k_accuracy": accuracy,
        "format_compliance": format_rate,
        "sample_predictions": preview,
    }


# ---------------------------------------------------------------------------
# Mode 2: Serverless OpenAI-Compatible Tensor-Parallel vLLM Web Server
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes=VOLUME_MOUNTS,
    secrets=get_optional_secrets(use_hf_secret=False),
    # Scale down to 0 GPUs after 5 minutes of inactivity so idle endpoints cost $0!
    scaledown_window=300,
    timeout=60 * 15,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=60 * 10)
def serve_vllm() -> None:
    """Launch an OpenAI-compatible Tensor-Parallel vLLM server proxied by Modal.

    How Modal aligns with distributed inference serving:
      - `@modal.web_server(port=8000)` exposes the container's port 8000 over HTTPS.
      - Binding `--host 0.0.0.0` (NOT 127.0.0.1) allows Modal's edge router to forward requests.
      - `@modal.concurrent(max_inputs=32)` lets Modal route up to 32 simultaneous requests into
        the SAME vLLM container so PagedAttention can dynamically batch them together!
      - `--tensor-parallel-size 2` shards the model across both GPUs in the container.
    """
    HF_CACHE_VOLUME.reload()
    CHECKPOINTS_VOLUME.reload()

    cmd = [
        "vllm",
        "serve",
        SERVED_MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--tensor-parallel-size",
        str(TP_SIZE),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.85",
        "--served-model-name",
        "club-math-model",
    ]
    print(f"[vLLM Server] Starting: {' '.join(cmd)}", flush=True)
    subprocess.Popen(cmd)


@app.local_entrypoint()
def main(
    model_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
    num_samples: int = 200,
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> None:
    """Run Tensor-Parallel GSM8K evaluation on Modal and print a clean summary."""
    result = evaluate_gsm8k_vllm.remote(
        model_path=model_path,
        num_samples=num_samples,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    print("\n" + "=" * 62)
    print(f"GSM8K Evaluation Results ({result['model_path']})")
    print("=" * 62)
    print(f"  Tensor Parallel Size : {result['tensor_parallel_size']} GPUs")
    print(f"  Test Samples         : {result['num_samples']}")
    print(f"  GSM8K Accuracy       : {result['gsm8k_accuracy'] * 100:.2f}%")
    print(f"  Format Compliance    : {result['format_compliance'] * 100:.2f}%")
    print("-" * 62)
    for idx, sample in enumerate(result["sample_predictions"], 1):
        status = "PASS" if sample["correct"] else "FAIL"
        print(
            f"  [{idx}] {status} | GT={sample['ground_truth']} | Pred={sample['predicted']}\n"
            f"      Q: {sample['question']}..."
        )
    print("=" * 62)
