#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source .venv/bin/activate
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
export WANDB_ENTITY="${WANDB_ENTITY:-fawwazamin29-university-of-dhaka}"
export WANDB_PROJECT="${WANDB_PROJECT:-mopd}"
export WANDB_RUN_GROUP=rlla-qwen2.5-1.5b-reverse-top16-3seeds
export PYTHONUNBUFFERED=1
exec python suite.py --experiment reverse-topk --published-teachers --gpus 8 "$@"
