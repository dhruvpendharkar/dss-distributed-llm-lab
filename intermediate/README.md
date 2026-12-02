# Intermediate Templates (Pre-Wired Modal Infrastructure)

Once you've run the [Starter scripts](../starters/) and understand the basics, use these
templates for your own club projects, experiments, and benchmarks.

## How These Files Are Structured

Every template is split into two clear halves:

1. **Top Half — `USER TRAINING CONFIGURATION` (Edit Freely!)**
   - Pick your model (`Qwen2.5`, `Qwen3`, `Llama-3`, or a checkpoint in `/checkpoints/...`).
   - Tune FSDP sharding (`FULL_SHARD`, `SHARD_GRAD_OP`, `HYBRID_SHARD`, `NO_SHARD`), batch size,
     learning rate, KL penalty, group size, and GAE parameters.
   - Define your own **custom RLVR reward function** directly in `custom_grpo_template.py` or
     `custom_ppo_template.py`!
2. **Bottom Half — Pre-Wired Modal Infrastructure (Ready Out of the Box)**
   - Container image, CUDA/NCCL environment, persistent Volumes, Secrets, GPU allocation,
     and `torchrun` single-node or `@modal.clustered` multi-node launching are already wired up.

## Available Templates

| File | Purpose | Default Compute |
| :--- | :--- | :--- |
| `custom_sft_template.py` | Configurable FSDP SFT experiment | `L40S:2` (single node) |
| `custom_grpo_template.py` | Configurable FSDP GRPO + custom RLVR reward function | `L40S:2` (single node) |
| `custom_ppo_template.py` | Configurable FSDP PPO (Actor-Critic + GAE) | `L40S:2` (single node) |
| `multinode_cluster_template.py` | Multi-node `@modal.clustered` + RDMA + `HYBRID_SHARD` FSDP | `2 nodes x A100-80GB:2` (4 GPUs across 2 nodes) |

## Running a Template

```bash
modal run intermediate/custom_grpo_template.py
```

For multi-node clustered runs (great when scaling to 7B–32B models):

```bash
modal run intermediate/multinode_cluster_template.py
```
