#!/usr/bin/env bash
# Full pipeline: splits -> baseline -> SFT -> preferences -> DPO -> GRPO -> comparison.
# Usage: bash scripts/run_pipeline.sh [model]   (default: Qwen/Qwen2.5-1.5B-Instruct)
# For a quick, cheaper run on a Colab T4: bash scripts/run_pipeline.sh Qwen/Qwen2.5-0.5B-Instruct
set -euo pipefail
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
SKIP_GRPO="${SKIP_GRPO:-0}"

python -m cpt.prepare_data
python -m cpt.evaluate --model "$MODEL" --name base

python -m cpt.train_sft --model "$MODEL" --out outputs/sft
python -m cpt.evaluate --model "$MODEL" --adapter outputs/sft --name sft

python -m cpt.build_preferences --model "$MODEL" --adapter outputs/sft
python -m cpt.train_dpo --model "$MODEL" --sft-adapter outputs/sft --out outputs/dpo
python -m cpt.evaluate --model "$MODEL" --adapter outputs/sft outputs/dpo --name dpo

RUNS="base sft dpo"
if [ "$SKIP_GRPO" != "1" ]; then
  python -m cpt.train_grpo --model "$MODEL" --sft-adapter outputs/sft --out outputs/grpo
  python -m cpt.evaluate --model "$MODEL" --adapter outputs/sft outputs/grpo --name grpo
  RUNS="$RUNS grpo"
fi

python -m cpt.compare --runs $RUNS --baseline base
