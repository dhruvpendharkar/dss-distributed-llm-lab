# Tier 3: Scaling Post-Training with `verl` on Modal

After learning how GRPO and PPO work from first principles in `src/trainers/` (PyTorch FSDP +
HuggingFace `.generate()`), you will quickly notice the biggest bottleneck in RL post-training:

> **Autoregressive rollout generation takes ~70–85% of total RL wall-clock time** when using
> HuggingFace `.generate()` directly!

Production post-training libraries like **[`verl`](https://github.com/volcengine/verl)**
(Volcano Engine Reinforcement Learning) solve this using a **HybridEngine** built on **Ray**:
the *same* GPUs switch seamlessly between **vLLM** (for ultra-fast PagedAttention rollout
generation) and **PyTorch FSDP** (for sharded policy gradient updates), resharding weights in
GPU memory in milliseconds!

## Side-by-Side Comparison: Pure PyTorch FSDP vs. `verl`

| Dimension | Our PyTorch FSDP (`src/trainers/grpo.py`) | `verl` (`verl_examples/modal_verl_grpo_gsm8k.py`) |
| :--- | :--- | :--- |
| **Goal** | Maximum readability & educational clarity (~250 lines) | Maximum RL throughput & production ergonomics |
| **Rollout Engine** | HuggingFace `model.generate()` + `FSDP.summon_full_params` | **vLLM** / **SGLang** with Tensor Parallelism & Continuous Batching |
| **Orchestrator** | `torchrun` (`RANK` / `LOCAL_RANK` / `WORLD_SIZE`) | **Ray** worker groups (`ActorRolloutRefWorker`, `CriticWorker`) |
| **Weight Sync** | Same FSDP module used directly | HybridEngine zero-copy GPU resharding (FSDP ↔ vLLM TP) |
| **Switching Algorithms** | Pick `GRPOTrainer` or `PPOTrainer` | One Hydra flag: `algorithm.adv_estimator=grpo` vs `gae` (PPO) vs `rloo` |
| **Speed on GSM8K** | Great for 0.5B–1.5B learning runs | **5–20× faster** rollout throughput; scales cleanly to 7B–70B+ |

## Files in This Folder

1. `prepare_gsm8k_verl.py` — Converts HuggingFace `openai/gsm8k` into the Parquet schema `verl` expects.
2. `gsm8k_reward_verl.py` — Pluggable `verl` custom reward function reusing our exact `src/rewards/math_verifier.py` verifier!
3. `modal_verl_grpo_gsm8k.py` — End-to-end Modal script that prepares the Parquet data, spins up a local Ray cluster inside a multi-GPU Modal container, and launches `verl.trainer.main_ppo` with GRPO + vLLM rollouts.

## Quickstart

```bash
# Default: 2x L40S (or 4x L40S / A100-80GB), Qwen2.5-1.5B-Instruct, GRPO with vLLM rollouts
modal run verl_examples/modal_verl_grpo_gsm8k.py
```

Want to switch `verl` from **GRPO** to **PPO**? Just pass `--adv-estimator gae`!

```bash
modal run verl_examples/modal_verl_grpo_gsm8k.py --adv-estimator gae
```
