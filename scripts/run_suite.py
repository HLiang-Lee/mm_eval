"""Launch one model across prepared tasks on the GPUs named by MM_EVAL_GPUS.

Finished shard lines are resumed. This launcher does not stop other users'
processes. Set CUDA devices explicitly before starting.
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

TASKS = [
    ("infer_text.py", "mmlu_prox", "en"),
    ("infer_text.py", "mmlu_prox", "zh"),
    ("infer_text.py", "wmt24pp", "en-zh_CN"),
    ("infer_mm.py", "exams_v", "full"),
    ("infer_mm.py", "mmtit", "other2en"),
    ("infer_mm.py", "mmtit", "other2zh_full"),
    ("infer_mm.py", "fleurs_slu", "full"),
    ("infer_mm.py", "fleurs_slu", "dash"),
    ("infer_mm.py", "fleurs_asr", "dash"),
    ("infer_mm.py", "fleurs_s2tt", "en_zh"),
    ("infer_mm.py", "fleurs_s2tt", "dash_xx_en"),
    ("infer_mm.py", "fleurs_s2tt", "dash_en_xx"),
    ("infer_mm.py", "fleurs_s2tt", "dash_xx_zh"),
    ("infer_mm.py", "mmau_pro", "full"),
    ("infer_mm.py", "sea_speech", "asr_zh_full"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--family", default="generic")
    parser.add_argument("--nshards", type=int, default=1)
    args = parser.parse_args()
    gpus = paths.gpus()
    if not gpus:
        raise SystemExit("MM_EVAL_GPUS is empty")
    jobs = []
    slot = 0
    for script, task, config in TASKS:
        for shard in range(args.nshards):
            gpu = gpus[slot % len(gpus)]
            slot += 1
            out = os.path.join(paths.RUNS, task, args.model_id, f"{config}_shard{shard}.jsonl")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            cmd = [
                paths.PYTHON,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), script),
                "--model", args.model_path,
                "--family", args.family,
                "--task", task,
                "--config", config,
                "--shard", str(shard),
                "--nshards", str(args.nshards),
                "--out", out,
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["MM_EVAL_DATA"] = paths.DATA
            env["MM_EVAL_ROOT"] = paths.ROOT
            if paths.SITE:
                env["PYTHONPATH"] = paths.SITE + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            log = os.path.join(paths.ROOT, "logs", f"{args.model_id}_{task}_{config}_{shard}.log")
            os.makedirs(os.path.dirname(log), exist_ok=True)
            handle = open(log, "w", encoding="utf-8")
            print("START", gpu, task, config, shard, flush=True)
            jobs.append(subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT))
            while sum(job.poll() is None for job in jobs) >= len(gpus):
                time.sleep(5)
    code = 0
    for job in jobs:
        code = job.wait() or code
    print("SUITE_DONE", code, flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
