.PHONY: help test lint sft grpo ppo eval serve verl

help:
	@echo "Modal Distributed LLM Lab — Common Commands"
	@echo "============================================"
	@echo "  make test   - Run local CPU unit tests (no GPU/Modal required)"
	@echo "  make lint   - Run ruff syntax & style checks"
	@echo "  make sft    - Launch Starter 01: Distributed FSDP SFT on GSM8K"
	@echo "  make grpo   - Launch Starter 02: Distributed FSDP GRPO + RLVR on GSM8K"
	@echo "  make ppo    - Launch Starter 03: Distributed FSDP PPO on GSM8K"
	@echo "  make eval   - Launch Starter 04: Tensor-Parallel vLLM GSM8K evaluation"
	@echo "  make serve  - Deploy Starter 04: OpenAI-compatible vLLM web server"
	@echo "  make verl   - Launch Tier 3: verl GRPO + vLLM RLVR on GSM8K"

test:
	pytest -v

lint:
	ruff check src modal_infra starters intermediate verl_examples tests

sft:
	modal run starters/01_sft_gsm8k.py

grpo:
	modal run starters/02_grpo_rlvr_gsm8k.py

ppo:
	modal run starters/03_ppo_gsm8k.py

eval:
	modal run starters/04_vllm_eval_and_serve.py

serve:
	modal deploy starters/04_vllm_eval_and_serve.py

verl:
	modal run verl_examples/modal_verl_grpo_gsm8k.py
