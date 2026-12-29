#!/usr/bin/env bash
# Create a portable eval environment and fetch the same datasets.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
export MM_EVAL_ROOT="${MM_EVAL_ROOT:-$HERE}"
export MM_EVAL_DATA="${MM_EVAL_DATA:-$HERE/data_local}"
export HF_HOME="${HF_HOME:-$HERE/.hf}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export TMPDIR="${TMPDIR:-$HERE/.tmp}"
mkdir -p "$MM_EVAL_DATA" "$HF_HOME" "$TMPDIR" "$MM_EVAL_ROOT/runs" "$MM_EVAL_ROOT/metrics" "$MM_EVAL_ROOT/data/wmt24pp"

pick_python() {
  if [[ -n "${MM_EVAL_PYTHON:-}" && -x "$MM_EVAL_PYTHON" ]]; then
    return
  fi
  if [[ -x /root/data-tmp/hongliangli/miniconda3/envs/coh-agent/bin/python ]]; then
    export MM_EVAL_PYTHON=/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/bin/python
    export MM_EVAL_SITE=/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/lib/python3.10/site-packages
    export PYTHONPATH="$MM_EVAL_SITE${PYTHONPATH:+:$PYTHONPATH}"
    export MM_EVAL_ROOT="${MM_EVAL_ROOT_FORCE:-/root/data-fs/hongliangli/mm_eval}"
    export MM_EVAL_DATA="${MM_EVAL_DATA_FORCE:-/root/data-tmp/hongliangli/mm_eval_data}"
    export HF_HOME="${HF_HOME_FORCE:-/root/data-tmp/hongliangli/hf}"
    return
  fi
  if command -v python3 >/dev/null 2>&1; then
    if [[ ! -x "$HERE/.venv/bin/python" ]]; then
      python3 -m venv "$HERE/.venv"
    fi
    export MM_EVAL_PYTHON="$HERE/.venv/bin/python"
    return
  fi
  echo "No Python interpreter found. Set MM_EVAL_PYTHON." >&2
  exit 1
}

pick_python
if [[ -n "${MM_EVAL_SITE:-}" ]]; then
  export PYTHONPATH="$MM_EVAL_SITE${PYTHONPATH:+:$PYTHONPATH}"
fi

"$MM_EVAL_PYTHON" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if ! "$MM_EVAL_PYTHON" -c "import transformers,datasets,sacrebleu" >/dev/null 2>&1; then
  "$MM_EVAL_PYTHON" -m pip install -r "$HERE/requirements-eval.txt"
fi
# COMET pins an older transformers than current Omni inference. Keep it isolated.
if [[ -z "${MM_EVAL_METRIC_PYTHON:-}" ]]; then
  if [[ ! -x "$HERE/.venv-metrics/bin/python" ]]; then
    "$MM_EVAL_PYTHON" -m venv "$HERE/.venv-metrics"
    "$HERE/.venv-metrics/bin/python" -m pip install -U pip
    "$HERE/.venv-metrics/bin/python" -m pip install -r "$HERE/requirements-metrics.txt"
  fi
  export MM_EVAL_METRIC_PYTHON="$HERE/.venv-metrics/bin/python"
fi
"$MM_EVAL_METRIC_PYTHON" "$HERE/scripts/download_metrics.py"
"$MM_EVAL_PYTHON" "$HERE/scripts/fetch_data.py"
echo "BOOTSTRAP_DONE root=$MM_EVAL_ROOT data=$MM_EVAL_DATA python=$MM_EVAL_PYTHON"
