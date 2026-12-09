#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

toolrl=.cache/ToolRL
mkdir -p .cache
if [[ ! -d "$toolrl/.git" ]]; then
    git clone --filter=blob:none --no-checkout --depth 1 https://github.com/qiancheng0/ToolRL.git "$toolrl"
fi
git -C "$toolrl" sparse-checkout set dataset/rlla_4k verl/utils/reward_score
git -C "$toolrl" fetch --depth 1 origin 8cee13ec0ca72f0461da372a93a6fd8140dbb840
git -C "$toolrl" checkout --detach FETCH_HEAD
python benchmark_eval.py --prepare
