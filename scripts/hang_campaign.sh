#!/bin/bash
# Detach the Omni eval campaign from the login session.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${MM_EVAL_ROOT:-$HERE}"
PY="${MM_EVAL_PYTHON:-python3}"
METRIC_PY="${MM_EVAL_METRIC_PYTHON:-$ROOT/.venv-metrics/bin/python}"
LOGDIR="$ROOT/logs"
mkdir -p "$LOGDIR" "${TMPDIR:-$ROOT/.tmp}"
export MM_EVAL_ROOT="$ROOT"
export MM_EVAL_DATA="${MM_EVAL_DATA:-$ROOT/data_local}"
export MM_EVAL_GPUS="${MM_EVAL_GPUS:-0}"
export HF_HOME="${HF_HOME:-$ROOT/.hf}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TMPDIR="${TMPDIR:-$ROOT/.tmp}"
export PYTHONNOUSERSITE=1
cd "$ROOT"
setsid nohup "$PY" scripts/run_campaign.py \
    --models qwen2.5-omni-7b qwen2.5-omni-3b lfm3-omni-2b edgein-omni-2b minicpm-o-4.5 \
    --old --new \
    > "$LOGDIR/campaign_full.log" 2>&1 < /dev/null &
echo "CAMPAIGN_PID $!"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
setsid nohup "$METRIC_PY" scripts/score_watch.py \
    > "$LOGDIR/score_watch.log" 2>&1 < /dev/null &
echo "SCORE_PID $!"
