# Distributed LLM Training & Inference Concepts

This companion guide explains the distributed systems mechanics behind every trainer and
inference script in `modal-distributed-llm-lab`.

---

## 1. Why Distributed GPUs? The Memory Math of LLM Training

Why can't we train a 7B model on a single 24 GB GPU even though 7B × 2 bytes (bf16) = 14 GB?

Because **weights are only a small fraction of training VRAM**! With mixed-precision `bf16`
AdamW, every trainable parameter $\Psi$ requires:

| Component | Precision | Bytes / Param | 1.5B Model | 7B Model |
| :--- | :--- | :---: | :---: | :---: |
| Model weights | `bf16` | 2 B | 3.0 GB | 14.0 GB |
| Gradients | `bf16` | 2 B | 3.0 GB | 14.0 GB |
| AdamW master copy of weights | `fp32` | 4 B | 6.0 GB | 28.0 GB |
| AdamW 1st moment ($m$, momentum) | `fp32` | 4 B | 6.0 GB | 28.0 GB |
| AdamW 2nd moment ($v$, variance) | `fp32` | 4 B | 6.0 GB | 28.0 GB |
| **Total Static Memory (excl. activations)** | — | **16 B** | **24.0 GB** | **112.0 GB** |

On top of that:
- **Activations** scale with `batch_size × seq_len × num_layers × hidden_size` (which is why we
  enable **activation checkpointing** in `src/distributed/fsdp_utils.py`, trading ~30% extra
  compute for massive activation VRAM savings!).
- **RLVR (GRPO / PPO)** also holds a frozen **Reference Model** (and KV caches during rollouts).

---

## 2. The Four Core NCCL Collective Operations

Distributed PyTorch (`torch.distributed`) and vLLM communicate across GPUs via **NCCL** using
four fundamental collective operations:

```mermaid
flowchart TB
    subgraph Collectives["Core GPU Collective Operations (N = 4 GPUs)"]
        direction LR
        AG["AllGather<br/>Each GPU holds 1/N shard<br/>→ Every GPU gets FULL tensor<br/>(Used by FSDP before fwd/bwd)"]
        RS["ReduceScatter<br/>Each GPU has full local grads<br/>→ Sum across GPUs &amp; keep 1/N slice<br/>(Used by FSDP after backward)"]
        AR["AllReduce<br/>Each GPU has partial tensor<br/>→ Every GPU gets global SUM<br/>(= ReduceScatter + AllGather)<br/>(Used by DDP &amp; Tensor Parallelism)"]
        BC["Broadcast<br/>Rank 0 sends tensor<br/>→ All GPUs receive identical copy<br/>(Used at init / weight sync)"]
    end
```

---

## 3. Data Parallelism (DDP) vs. FSDP (ZeRO-2, ZeRO-3, Hybrid Shard)

![DDP vs FSDP ZeRO-2 vs FSDP ZeRO-3 Memory Layout](assets/ddp_vs_fsdp_sharding.svg)

### How FSDP Executes a Transformer Layer

In [`src/distributed/fsdp_utils.py`](../src/distributed/fsdp_utils.py), we wrap each individual
Transformer decoder layer (e.g., `Qwen2DecoderLayer`) using `transformer_auto_wrap_policy`:

![FSDP Forward and Backward Collectives](assets/fsdp_forward_backward.svg)

### Choosing `sharding_strategy` in This Repo

| Strategy | Shards What? | Comms Volume | When to Use |
| :--- | :--- | :--- | :--- |
| `NO_SHARD` (DDP) | Nothing | $2\Psi$ (1× AllReduce) | Tiny models (`0.5B`) where memory is abundant |
| `SHARD_GRAD_OP` (ZeRO-2) | Gradients + Optimizer | $2\Psi$ (same as DDP!) | `1.5B–3B` models on `L40S` / `A100` for max speed |
| `FULL_SHARD` (ZeRO-3) | Params + Gradients + Optimizer | $3\Psi$ (+1 AllGather) | Default! Fits larger models & RL policy+ref pairs |
| `HYBRID_SHARD` (HSDP) | `FULL_SHARD` intra-node, DDP inter-node | Fast NVLink + low RDMA | Multi-node `@modal.clustered(size=N)` jobs! |

> **Pro tip (`model.no_sync()`):** Look at [`src/trainers/sft.py`](../src/trainers/sft.py) — during
> gradient accumulation, wrapping intermediate micro-steps in `self.model.no_sync()` skips
> `ReduceScatter` until the final accumulation micro-step!

---

## 4. Tensor Parallelism (TP) — Why vLLM Uses It for Inference

During training, **FSDP** shines because large batches keep GPUs compute-bound and overlap
`AllGather` with matrix multiplications.

During **inference**, generating tokens autoregressively is *memory-bandwidth bound* — gathering
full layer weights on every single output token would be painfully slow. Instead, **Tensor
Parallelism** slices every Transformer layer *horizontally/vertically* so each GPU permanently
holds $1/T$ of every weight matrix:

![Tensor Parallelism in Transformer MLP and Attention](assets/tensor_parallelism.svg)

### Mathematical Identity Behind Column + Row Parallelism

For a 2-layer MLP $Y = \sigma(X W_1) W_2$:
1. Split $W_1 = [A_0 \mid A_1]$ along **columns** (each GPU computes $Z_k = \sigma(X A_k)$ independently — elementwise $\sigma$ requires **zero** communication!).
2. Split $W_2 = \begin{bmatrix} B_0 \\ B_1 \end{bmatrix}$ along **rows** (each GPU computes its partial matrix product $Y_k = Z_k B_k$).
3. Run **one** `AllReduce`: $Y = Y_0 + Y_1 = Z_0 B_0 + Z_1 B_1 = \sigma(X W_1) W_2$ — mathematically identical to the unsharded MLP!

Because TP executes **2 `AllReduce`s per Transformer layer** (one after Attention, one after MLP),
TP requires ultra-low-latency **NVLink** and is almost always kept **within a single node** (e.g.,
`tensor_parallel_size=2`, `4`, or `8` inside one Modal container).

---

## 5. Multi-Dimensional Parallelism (3D / 4D Parallelism Overview)

When frontier labs train 70B–600B+ models across hundreds of GPUs, they combine these orthogonal axes:

- **DP / FSDP (Data & Parameter Sharding):** Splits batches and shards weights/optimizer states across replicas.
- **TP (Tensor Parallelism):** Splits individual matmuls & attention heads *inside* an NVLink node.
- **PP (Pipeline Parallelism):** Assigns groups of consecutive layers (e.g., layers 0–15 on Node 0, 16–31 on Node 1) to reduce per-node weights and cross-node comms.
- **CP / SP (Context / Sequence Parallelism):** Splits very long sequences (32k–1M tokens) across GPUs using Ring Attention or Ulysses All-to-All.

---

## 6. Post-Training: SFT vs. PPO vs. GRPO + RLVR

![SFT vs PPO vs GRPO with RLVR](assets/rlvr_grpo_vs_ppo.svg)

### SFT (Supervised Fine-Tuning)
Minimizes negative log-likelihood on curated assistant responses (masking prompt tokens with `-100`):
$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$$

### PPO (Proximal Policy Optimization)
Uses a learned token-level Value Head $V_\phi(s_t)$ and shapes per-token rewards with a KL penalty against frozen $\pi_{\text{ref}}$, adding the verifiable reward $R(x, y)$ at the terminal token:
$$r_t = -\beta \left(\log \pi_{\text{old}}(y_t \mid s_t) - \log \pi_{\text{ref}}(y_t \mid s_t)\right) + \mathbb{1}[t = T] R(x, y)$$
Computes Generalized Advantage Estimation (GAE) $\hat{A}_t$ backwards from $T \to 1$, then optimizes clipped policy loss + clipped value loss (`src/trainers/ppo.py`).

### GRPO + RLVR (Group Relative Policy Optimization)
Eliminates the Value Network completely! For each prompt $q$, sample $G$ completions $\{o_1, \dots, o_G\}$, score each with a deterministic verifier $r_i = R(q, o_i)$ (`src/rewards/math_verifier.py`), and compute group-normalized advantages:
$$\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$
Then optimize the clipped surrogate objective with the non-negative Schulman KL estimator (`src/trainers/grpo.py`):
$$\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}\left[\min\left(\rho_{i,t}\hat{A}_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\right]$$

### Why Graduate to `verl` After Learning on PyTorch FSDP?
In pure PyTorch FSDP (`starters/02_grpo_rlvr_gsm8k.py`), HuggingFace `.generate()` handles rollouts without PagedAttention or continuous batching. **`verl`** (`verl_examples/`) runs **vLLM Tensor Parallelism** during the rollout phase and **PyTorch FSDP** during the gradient update phase on the *same* Modal GPUs via Ray — cutting wall-clock time dramatically while optimizing the exact same GRPO/PPO equations!
