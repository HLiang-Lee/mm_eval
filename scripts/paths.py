"""Portable paths for the Omni eval suite.

Every location can be overridden with environment variables. If the current
8-GPU server directories exist, they stay the default so existing runs keep
working. On any other machine the defaults fall back to this repository.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_ROOT = "/root/data-fs/hongliangli/mm_eval"
SERVER_DATA = "/root/data-tmp/hongliangli/mm_eval_data"
SERVER_PYTHON = "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/bin/python"
SERVER_HF = "/root/data-tmp/hongliangli/hf"
SERVER_SITE = "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/lib/python3.10/site-packages"


def _default(server_path, fallback):
    return server_path if os.path.exists(server_path) else fallback


ROOT = os.environ.get("MM_EVAL_ROOT", _default(SERVER_ROOT, HERE))
DATA = os.environ.get("MM_EVAL_DATA", _default(SERVER_DATA, os.path.join(HERE, "data_local")))
PYTHON = os.environ.get(
    "MM_EVAL_PYTHON",
    SERVER_PYTHON if os.path.exists(SERVER_PYTHON) else sys.executable,
)
HF_HOME = os.environ.get("HF_HOME", _default(SERVER_HF, os.path.join(HERE, ".hf")))
WMT_DIR = os.environ.get("MM_EVAL_WMT", os.path.join(ROOT, "data", "wmt24pp"))
MMLU_DIR = os.environ.get("MM_EVAL_MMLU", os.path.join(ROOT, "data", "mmlu_prox"))
RUNS = os.path.join(ROOT, "runs")
MODELS = os.path.join(ROOT, "models")
METRIC_DIR = os.environ.get("MM_EVAL_METRICS", os.path.join(ROOT, "metrics"))
SITE = os.environ.get(
    "MM_EVAL_SITE",
    SERVER_SITE if os.path.isdir(SERVER_SITE) else "",
)


def gpus():
    raw = os.environ.get("MM_EVAL_GPUS", "0")
    return [int(item) for item in raw.split(",") if item.strip()]


def apply_runtime_env():
    """Make the current process see the same packages the eval jobs use."""
    if SITE and os.path.isdir(SITE):
        current = os.environ.get("PYTHONPATH", "")
        parts = [SITE] + [item for item in current.split(os.pathsep) if item and item != SITE]
        os.environ["PYTHONPATH"] = os.pathsep.join(parts)
        if SITE not in sys.path:
            sys.path.insert(0, SITE)
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("HF_HOME", HF_HOME)
    os.environ.setdefault("HF_ENDPOINT", os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("MM_EVAL_DATA", DATA)
    os.environ.setdefault("MM_EVAL_ROOT", ROOT)
