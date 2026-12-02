# Modal Distributed LLM Lab

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch FSDP](https://img.shields.io/badge/PyTorch-FSDP%20%7C%20NCCL-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/docs/stable/fsdp.html)
[![Modal](https://img.shields.io/badge/Cloud%20GPUs-Modal-00D26A)](https://modal.com/)
[![vLLM](https://img.shields.io/badge/Inference-vLLM%20TP-6366F1)](https://docs.vllm.ai/)
[![verl](https://img.shields.io/badge/RL%20Scaling-verl-F59E0B)](https://github.com/volcengine/verl)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **A hands-on, open-source learning repository for DSS members to master distributed LLM post-training (`SFT`, `GRPO + RLVR`, `PPO`) and Tensor-Parallel inference (`vLLM`) on cloud GPUs using [Modal](https://modal.com/).**

---

## Why This Repository?

Learning distributed GPU computing can feel intimidating when you have to wrestle with Slurm queues, CUDA mismatches, multi-node SSH, and opaque RL frameworks all at once.

This repository is structured as a **3-tier learning ladder** on top of serverless cloud GPUs via **Modal**, where every line of Modal infrastructure is explicitly annotated to show how it maps to **PyTorch Distributed (`torchrun`, `NCCL`, `FSDP`)**, **Tensor Parallelism (`vLLM`)**, and **Ray (`verl`)**:

| Tier | Folder | What You Learn |
| :--- | :--- | :--- |
| **Tier 1: Starters** | [`starters/`](starters/) | One-command distributed **SFT**, **GRPO + RLVR**, **PPO**, and **Tensor-Parallel vLLM eval/serving** for `Qwen2.5-1.5B-Instruct` on **GSM8K**. |
| **Tier 2: Intermediate** | [`intermediate/`](intermediate/) | Extensive Modal setup (images, Volumes, Secrets, `torchrun`, and `@modal.clustered` multi-node RDMA) is **pre-wired** — you edit a clean `USER TRAINING CONFIGURATION` block & write custom reward functions! |
| **Tier 3: Production RL (`verl`)** | [`verl_examples/`](verl_examples/) | See how production libraries like **`verl`** combine **FSDP + vLLM + Ray HybridEngine** on the exact same Modal GPUs for 5–20× faster RLVR rollouts. |

---

## End-to-End Learning Pipeline

```mermaid
flowchart LR
    A["Base Model<br/>Qwen2.5-1.5B-Instruct"] --> B["Starter 01: FSDP SFT<br/>Teach &lt;think&gt; + &lt;answer&gt; on GSM8K"]
    B --> C["Modal Volume<br/>/checkpoints/.../final"]
    C --> D["Starter 02: FSDP GRPO + RLVR<br/>Verifiable Math Rewards"]
    C --> E["Starter 03: FSDP PPO<br/>Actor + Value Head + GAE"]
    C --> F["Tier 3: verl GRPO<br/>FSDP + vLLM HybridEngine"]
    D --> G["Starter 04: vLLM TP=2<br/>Batch GSM8K Eval &amp; Live API"]
    E --> G
    F --> G
```

---

## Visual Guide to Distributed Training & Inference

> For mathematical derivations, collective operations (`AllGather`, `ReduceScatter`, `AllReduce`), and memory formulas, read the companion handbook: **[`docs/distributed_concepts.md`](docs/distributed_concepts.md)**.

### 1. Memory Sharding: DDP vs. FSDP (ZeRO-2 & ZeRO-3)

![Memory Sharding Comparison: DDP vs FSDP ZeRO-2 vs FSDP Full Shard](docs/assets/ddp_vs_fsdp_sharding.svg)

### 2. Inside One FSDP Layer (`AllGather` → Forward/Backward → `ReduceScatter`)

![FSDP Layer Forward and Backward Collectives](docs/assets/fsdp_forward_backward.svg)

### 3. Tensor Parallelism (Used by vLLM for Fast Distributed Inference)

![Tensor Parallelism Column and Row Parallel MLP](docs/assets/tensor_parallelism.svg)

### 4. How Modal Aligns with PyTorch Distributed & Multi-Node Clusters

![How Modal Infrastructure Aligns with PyTorch Distributed and vLLM](docs/assets/modal_distributed_architecture.svg)

### 5. Post-Training Algorithms: SFT vs. PPO vs. GRPO + RLVR

![Post-Training Comparison: SFT vs PPO vs GRPO with RLVR](docs/assets/rlvr_grpo_vs_ppo.svg)

---

## Prerequisites & Setup (5 Minutes)

DSS members should use their **own Modal account** (Modal includes free monthly starter compute credits — plenty for smoke tests and small Qwen runs!). However, a club wide account can also likely be configured and used.

> Full illustrated walkthrough (including optional HuggingFace & Weights & Biases Secrets, inspecting Volumes, and avoiding runaway GPU costs): **[`docs/modal_setup_guide.md`](docs/modal_setup_guide.md)**.

### 1. Clone & Install the Modal CLI

```bash
git clone https://github.com/<your-club>/modal-distributed-llm-lab.git
cd modal-distributed-llm-lab

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(You do **not** need a local GPU or local PyTorch/CUDA install on your laptop to run Modal jobs — Modal builds and caches the CUDA container in the cloud!)*

### 2. Authenticate Your Modal Account

```bash
modal token new
```

This opens your browser to link your personal Modal workspace. Modal automatically creates the shared persistent Volumes (`club-llm-hf-cache` and `club-llm-checkpoints`) on your very first run.

### 3. Verify Everything Locally (Optional, CPU-Only)

Run our fast local unit tests to verify the RLVR math verifier, GRPO group advantage math, PPO GAE math, and SFT label masking:

```bash
pytest -v
```

---

## Quickstart: Run the Starters

### Starter 01 — Distributed FSDP SFT on GSM8K

Teaches `Qwen/Qwen2.5-1.5B-Instruct` to reason step-by-step inside `<think>...</think>` and output its final answer inside `<answer>...</answer>` across **2× L40S GPUs** using FSDP `FULL_SHARD`:

```bash
# Default run (2x L40S, 2,000 GSM8K examples, 1 epoch)
modal run starters/01_sft_gsm8k.py

# Cheap 2-minute smoke test (~$0.15 in credits)
modal run starters/01_sft_gsm8k.py \
  --model-name Qwen/Qwen2.5-0.5B-Instruct \
  --max-train-samples 512 \
  --max-steps 30
```

### Starter 02 — Distributed FSDP GRPO + RLVR on GSM8K

Samples a group of `G=4` completions per math problem, grades them with our deterministic numeric verifier (`src/rewards/math_verifier.py`), normalizes group advantages, and updates the FSDP-sharded policy against a frozen FSDP reference model:

```bash
# Start from base Qwen2.5-1.5B-Instruct
modal run starters/02_grpo_rlvr_gsm8k.py

# Or chain directly from your Starter 01 SFT checkpoint stored on the Modal Volume!
modal run starters/02_grpo_rlvr_gsm8k.py \
  --model-name /checkpoints/qwen25-1.5b-sft-gsm8k/final
```

### Starter 03 — Distributed FSDP PPO (Actor + Value Head + GAE)

Compare classic PPO (with a learned token-level Value Head and Generalized Advantage Estimation) directly against GRPO:

```bash
modal run starters/03_ppo_gsm8k.py
```

### Starter 04 — Tensor-Parallel vLLM Evaluation & Serverless Serving

Compare GSM8K test accuracy before and after post-training using **2-GPU Tensor Parallelism** in vLLM:

```bash
# Evaluate base model
modal run starters/04_vllm_eval_and_serve.py \
  --model-path Qwen/Qwen2.5-1.5B-Instruct

# Evaluate your GRPO checkpoint from the shared Modal Volume!
modal run starters/04_vllm_eval_and_serve.py \
  --model-path /checkpoints/qwen25-1.5b-grpo-rlvr-gsm8k/final
```

Deploy an auto-scaling **OpenAI-compatible HTTPS endpoint** (scales to 0 GPUs when idle!):

```bash
modal deploy starters/04_vllm_eval_and_serve.py
```

### Tier 2 — Intermediate Configurable Templates

Ready to swap models, tune FSDP sharding (`FULL_SHARD` vs. `SHARD_GRAD_OP` vs. `HYBRID_SHARD`), test custom RLVR reward functions, or try **multi-node clustered training** (`@modal.clustered`)? Edit the top config block in any file under [`intermediate/`](intermediate/):

```bash
modal run intermediate/custom_sft_template.py
modal run intermediate/custom_grpo_template.py
modal run intermediate/custom_ppo_template.py
modal run intermediate/multinode_cluster_template.py
```

### Tier 3 — Scaling RLVR with `verl` (FSDP + vLLM + Ray)

See why production RL teams use `verl` to eliminate the rollout bottleneck — and switch between GRPO and PPO with a single flag:

```bash
modal run verl_examples/modal_verl_grpo_gsm8k.py
modal run verl_examples/modal_verl_grpo_gsm8k.py --adv-estimator gae
```

---

## How Modal Maps to Distributed Training Primitives

Every script in `modal_infra/` and `starters/` is heavily commented to connect cloud primitives directly to PyTorch Distributed:

| Modal Primitive | Distributed Systems Equivalent | Where to Read the Code |
| :--- | :--- | :--- |
| `modal.Image` + `.add_local_python_source()` | Identical Docker/CUDA/NCCL environment across all nodes + code sync | [`modal_infra/images.py`](modal_infra/images.py) |
| `modal.Volume` (`/hf-cache`, `/checkpoints`) | Shared Lustre/NFS filesystem across ephemeral GPU workers (`reload()` / `commit()`) | [`modal_infra/storage.py`](modal_infra/storage.py) |
| `@app.function(gpu="L40S:2")` | Single-node multi-GPU machine (`WORLD_SIZE=2`, intra-node NVLink/PCIe NCCL) | [`modal_infra/launcher.py`](modal_infra/launcher.py) |
| `@modal.clustered(size=N, rdma=True)` | Multi-node HPC cluster with InfiniBand/RoCE RDMA | [`intermediate/multinode_cluster_template.py`](intermediate/multinode_cluster_template.py) |
| `modal.Cluster.from_context()` | Supplies `--node-rank` (`container_rank()`) & `--master-addr` (`container_ips()[0]`) to `torchrun` | [`modal_infra/launcher.py`](modal_infra/launcher.py) |
| `@modal.web_server` + `@modal.concurrent` | Serverless load-balanced OpenAI API over Tensor-Parallel vLLM | [`starters/04_vllm_eval_and_serve.py`](starters/04_vllm_eval_and_serve.py) |

---

## Repository Structure

```text
modal-distributed-llm-lab/
├── README.md                              # Project overview & quickstart
├── docs/
│   ├── modal_setup_guide.md               # Step-by-step Modal account, CLI, Secrets & budget guide
│   ├── distributed_concepts.md            # Deep dive: FSDP, ZeRO, TP, Collectives, SFT/PPO/GRPO
│   └── assets/                            # Custom SVG architecture diagrams
├── src/
│   ├── distributed/fsdp_utils.py          # torch.distributed init, FSDP wrapping, HF checkpoint saving
│   ├── data/gsm8k.py                      # GSM8K chat formatting, assistant-only label masking
│   ├── rewards/math_verifier.py           # RLVR exact numeric verifier + format & composite rewards
│   ├── trainers/
│   │   ├── config.py                      # Typed SFTConfig, GRPOConfig, PPOConfig, DistributedConfig
│   │   ├── base.py                        # BaseFSDPTrainer (logging, W&B, cosine LR, grad clipping)
│   │   ├── sft.py                         # Generic FSDP SFTTrainer
│   │   ├── grpo.py                        # Generic FSDP GRPOTrainer + pure math primitives
│   │   └── ppo.py                         # Generic FSDP PPOTrainer (ValueHead + GAE)
│   └── runners/train_entry.py             # torchrun entrypoint executed inside Modal containers
├── modal_infra/
│   ├── images.py                          # Cached CUDA/PyTorch, vLLM, and verl Modal Images
│   ├── storage.py                         # Persistent Modal Volumes & optional Secrets
│   └── launcher.py                        # Single-node & multi-node (@modal.clustered) torchrun launchers
├── starters/                              # Tier 1: Batteries-included GSM8K + Qwen starter scripts
├── intermediate/                          # Tier 2: Pre-wired Modal templates with clean user config blocks
├── verl_examples/                         # Tier 3: Production-style GRPO/PPO with verl (FSDP + vLLM)
└── tests/                                 # Local CPU unit tests for rewards & RL math
```

---

## Club Budget & GPU Sizing Cheat Sheet

Modal bills **per second** only while containers are running (and scales to `$0` automatically when a script finishes!).

| Experiment | Suggested `GPU_SPEC` | Sharding / TP | Approx. Runtime |
| :--- | :--- | :--- | :--- |
| Smoke test (`Qwen2.5-0.5B`, 30 steps) | `A10G:2` or `L40S:2` | `FULL_SHARD` | ~2–3 min |
| Starter 01 SFT (`Qwen2.5-1.5B`, 2k rows) | `L40S:2` | `FULL_SHARD` | ~6–10 min |
| Starter 02 GRPO (`Qwen2.5-1.5B`, 60 steps) | `L40S:2` | `FULL_SHARD` | ~15–25 min |
| Starter 04 vLLM Eval (200 GSM8K problems) | `L40S:2` | `TP=2` | ~1–2 min |
| Tier 3 `verl` GRPO (`Qwen2.5-1.5B`, 2 epochs) | `L40S:2` or `A100-80GB:4` | FSDP + vLLM TP | ~10–15 min |
| Multi-node 7B–14B SFT (`@modal.clustered`) | `2 x A100-80GB:4` | `HYBRID_SHARD` | Depends on steps |

> **Credit safety tip:** Every remote function in this repository sets an explicit `timeout` (2–4 hours) and `scaledown_window=300` on web servers so forgotten jobs cannot run forever. Always check active runs with `modal app list`!

---

## Contributing & Club Challenges

Great next projects for club members to open PRs on:
- Add **LoRA / QLoRA** support inside `src/distributed/fsdp_utils.py` (`use_orig_params=True` is already enabled!).
- Implement a **code-execution RLVR verifier** (e.g., MBPP / HumanEval unit tests) in `src/rewards/`.
- Benchmark `NO_SHARD` vs. `SHARD_GRAD_OP` vs. `FULL_SHARD` peak VRAM and tokens/sec on `Qwen2.5-3B` and submit a chart to `docs/`!

Licensed under the [MIT License](LICENSE).
