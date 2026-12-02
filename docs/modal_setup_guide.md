# Modal Account & Environment Setup Guide

This guide walks club members from zero to launching their first multi-GPU distributed LLM
training job on [Modal](https://modal.com/). Every member uses their own personal Modal
account so you have full control over your credits, volumes, and checkpoints.

---

## 1. Create a Modal Account

1. Go to [https://modal.com](https://modal.com) and sign up (GitHub or Google login works great).
2. Modal provides **free monthly starter compute credits** (and students/researchers can also
   check Modal's academic/startup credit programs).
3. Verify your workspace name in the top-left of the Modal Dashboard.

---

## 2. Install the Modal CLI & Authenticate

On your laptop (macOS, Linux, or WSL2 — no local GPU required!):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install modal
```

Authenticate your machine with your Modal account:

```bash
modal token new
```

Your browser will open to confirm the token. Once confirmed, Modal writes credentials to
`~/.modal.toml` (never commit this file to Git!).

Quick sanity check:

```bash
modal profile current
```

---

## 3. Optional: Configure Secrets (HuggingFace & Weights & Biases)

> **Good news for beginners:** You do **NOT** need any secrets to run the default Qwen + GSM8K
> Starters (`Qwen/Qwen2.5-1.5B-Instruct` and `openai/gsm8k` are public!). Come back to this
> section when you want to train **gated models** (like Meta Llama-3) or log live loss/reward
> curves to **Weights & Biases**.

### Option A: Create Secrets in the Modal Dashboard (Recommended)

1. Open [https://modal.com/secrets](https://modal.com/secrets) → **Create new secret**.
2. For HuggingFace gated models:
   - Choose **Hugging Face** template (or Custom with key `HF_TOKEN`).
   - Name the secret **`huggingface-secret`**.
3. For Weights & Biases experiment tracking:
   - Choose **Weights & Biases** template (key `WANDB_API_KEY`).
   - Name the secret **`wandb-secret`**.

### Option B: Create Secrets via CLI

```bash
modal secret create huggingface-secret HF_TOKEN=hf_your_token_here
modal secret create wandb-secret WANDB_API_KEY=your_wandb_key_here
```

Then flip `USE_HF_SECRET = True` or `USE_WANDB_SECRET = True` in any `intermediate/*.py` template
(or in `get_optional_secrets(...)` in `starters/*.py`).

---

## 4. Working with Persistent Modal Volumes

This repository automatically provisions two Volumes in your Modal account on your first run:

| Volume Name | Container Mount Path | Purpose |
| :--- | :--- | :--- |
| `club-llm-hf-cache` | `/hf-cache` | Caches HuggingFace models, tokenizers, GSM8K, and vLLM compiled graphs |
| `club-llm-checkpoints` | `/checkpoints` | Stores your SFT, GRPO, PPO, and `verl` checkpoints + `metrics.jsonl` logs |

### Useful Volume CLI Commands

```bash
# List all saved training runs and checkpoints
modal volume ls club-llm-checkpoints

# Inspect files inside a specific run
modal volume ls club-llm-checkpoints qwen25-1.5b-grpo-rlvr-gsm8k

# Download a run's metrics.jsonl locally to plot training curves
modal volume get club-llm-checkpoints qwen25-1.5b-grpo-rlvr-gsm8k/metrics.jsonl ./metrics.jsonl

# Download an entire fine-tuned HuggingFace checkpoint to your laptop
modal volume get club-llm-checkpoints qwen25-1.5b-grpo-rlvr-gsm8k/final ./local_ckpt

# Delete old checkpoints to keep your Volume tidy
modal volume rm -r club-llm-checkpoints old-experiment-name
```

---

## 5. Monitoring Jobs & Staying Within Free Credits

```mermaid
flowchart LR
    A["modal run script.py"] --> B["Container Boots (~10-30s)<br/>Image Layers Cached"]
    B --> C["GPUs Billed Per Second<br/>While Training Runs"]
    C --> D["Volume .commit()<br/>Checkpoints Saved"]
    D --> E["Container Terminates<br/>Billing Drops to $0"]
```

### Best Practices for Club Members

1. **Always smoke-test first with a tiny model & few steps:**
   ```bash
   modal run starters/01_sft_gsm8k.py \
     --model-name Qwen/Qwen2.5-0.5B-Instruct \
     --max-train-samples 256 \
     --max-steps 20
   ```
2. **Detached runs (`--detach`)** keep running even if you close your laptop lid:
   ```bash
   modal run --detach starters/02_grpo_rlvr_gsm8k.py
   ```
3. **Check active apps / stop anything you no longer need:**
   ```bash
   modal app list
   modal app stop <app-id-or-name>
   ```
4. **Watch live GPU utilization & memory** in the [Modal Dashboard](https://modal.com/apps) →
   click your running App → **Containers** tab. If GPU memory is <50% during SFT, you can safely
   increase `per_device_batch_size` for higher throughput!
5. **Remember `modal deploy` vs `modal run`:**
   - `modal run` runs a batch job and automatically exits when finished.
   - `modal deploy` (used for Starter 04's live vLLM server) keeps an HTTPS endpoint registered.
     Because we set `scaledown_window=300`, idle GPUs shut down after 5 minutes ($0 idle cost),
     and you can remove the endpoint anytime with `modal app stop club-starter-04-vllm-tp-inference`.
