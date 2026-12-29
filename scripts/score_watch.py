"""Score finished translation runs with COMET and MetricX-24.

Runs on CPU so the six eval GPUs stay on inference. Failures stay out of
the denominator. A slice is scored only after every expected line is present.
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

METRIC_PY = os.environ.get(
    "MM_EVAL_METRIC_PYTHON",
    "/root/data-tmp/hongliangli/mm_eval_metrics/bin/python"
    if os.path.exists("/root/data-tmp/hongliangli/mm_eval_metrics/bin/python")
    else os.path.join(paths.ROOT, ".venv-metrics", "bin", "python"),
)
OUT = os.path.join(paths.ROOT, "metrics", "scores")
TASKS = ("wmt24pp", "mmtit", "fleurs_s2tt")


def line_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def expected(task, config):
    if task == "wmt24pp":
        src = os.path.join(paths.WMT_DIR, f"{config}.jsonl")
        n = 0
        if os.path.exists(src):
            with open(src, encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("is_bad_source"):
                        continue
                    n += 1
        return n
    return line_count(os.path.join(paths.DATA, task, f"{config}.jsonl"))


def finished_configs(model, task):
    folder = os.path.join(paths.RUNS, task, model)
    if not os.path.isdir(folder):
        return []
    configs = set()
    for name in os.listdir(folder):
        if name.endswith(".jsonl") and "_shard" in name:
            configs.add(name.split("_shard", 1)[0])
    ready = []
    for config in sorted(configs):
        want = expected(task, config)
        if want <= 0:
            continue
        shards = [
            os.path.join(folder, item)
            for item in os.listdir(folder)
            if item.startswith(config + "_shard") and item.endswith(".jsonl")
        ]
        have = sum(line_count(path) for path in shards)
        if have >= want:
            ready.append(config)
    return ready


def already_scored(path):
    if not os.path.exists(path):
        return False
    try:
        rows = json.load(open(path, encoding="utf-8"))
    except Exception:
        return False
    return bool(rows) and all("comet" in row and "metricx24" in row for row in rows)


def score_one(model, task, config):
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"{task}__{model}__{config}.json")
    if already_scored(out):
        return False
    cmd = [
        METRIC_PY,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "score_mt.py"),
        "--runs", paths.RUNS,
        "--task", task,
        "--model", model,
        "--config", config,
        "--metrics", "bleu,chrf,comet,metricx",
        "--cpu",
        "--out", out,
    ]
    env = os.environ.copy()
    env["HF_HOME"] = paths.HF_HOME
    env["MM_EVAL_ROOT"] = paths.ROOT
    env["MM_EVAL_DATA"] = paths.DATA
    env["TMPDIR"] = os.environ.get("TMPDIR", os.path.join(paths.ROOT, ".tmp"))
    print("SCORE", model, task, config, flush=True)
    proc = subprocess.run(cmd, env=env)
    print("SCORE_DONE", model, task, config, "code", proc.returncode, flush=True)
    return True


def models():
    found = set()
    for task in TASKS:
        folder = os.path.join(paths.RUNS, task)
        if os.path.isdir(folder):
            found.update(os.listdir(folder))
    return sorted(found)


def main():
    while True:
        progressed = False
        for model in models():
            for task in TASKS:
                for config in finished_configs(model, task):
                    if score_one(model, task, config):
                        progressed = True
        if not progressed:
            print("SCORE_IDLE", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
