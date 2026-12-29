"""Run every local WMT24++ pair for one model on the current GPU."""
import os
import subprocess
import sys

ROOT = "/root/data-fs/hongliangli/mm_eval"
PY = "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/bin/python"
FIRST = ["en-zh_CN", "en-de_DE", "en-ja_JP", "en-fr_FR"]


def pairs():
    folder = os.path.join(ROOT, "data", "wmt24pp")
    found = []
    for name in os.listdir(folder):
        if name.endswith(".jsonl"):
            found.append(name[: -len(".jsonl")])
    rest = sorted(name for name in found if name not in FIRST)
    return [name for name in FIRST if name in found] + rest


def main():
    model = sys.argv[1]
    env = os.environ.copy()
    for config in pairs():
        out = os.path.join(ROOT, "runs", "wmt24pp", model, f"{config}_shard0.jsonl")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        print("START", config, flush=True)
        code = subprocess.call(
            [
                PY, os.path.join(ROOT, "scripts", "infer_text.py"),
                "--model", os.path.join(ROOT, "models", model),
                "--family", "generic",
                "--task", "wmt24pp",
                "--config", config,
                "--shard", "0",
                "--nshards", "1",
                "--out", out,
            ],
            env=env,
        )
        print("DONE", config, code, flush=True)
        if code != 0:
            break


if __name__ == "__main__":
    main()
