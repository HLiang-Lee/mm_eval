"""Keep the Omni eval GPUs busy.

Finished shard lines are resumed. This launcher does not stop other users'
processes.
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

WMT_DASH = [
    "en-zh_CN", "en-es_MX", "en-fr_FR", "en-de_DE", "en-ja_JP", "en-ar_EG", "en-ru_RU",
    "en-pt_BR", "en-it_IT", "en-vi_VN", "en-hi_IN", "en-tr_TR", "en-fa_IR", "en-th_TH",
    "en-id_ID", "en-fil_PH", "en-he_IL", "en-bn_IN", "en-ur_PK",
]
MMLU_DASH = [
    "en", "zh", "es", "fr", "de", "ja", "ar", "ru", "pt", "it", "vi", "hi", "th", "id", "bn", "ur",
]
ZTTS_DASH = [
    "en", "zh", "es", "fr", "de", "ja", "ar", "ru", "pt", "it", "vi", "hi", "tr", "fa", "th", "id", "ms", "fil", "he",
]
TTS_MODELS = {"qwen2.5-omni-3b", "qwen2.5-omni-7b", "lfm3-omni-2b", "edgein-omni-2b"}

MODELS = {
    "qwen2.5-omni-7b": (
        "/root/data-fs/hongliangli/omni_bench/models/Qwen2.5-Omni-7B",
        "qwen2.5-omni",
    ),
    "minicpm-o-4.5": (
        "/root/data-fs/hongliangli/omni_bench/models/MiniCPM-o-4_5",
        "generic",
    ),
    "qwen2.5-omni-3b": (
        "/root/data-fs/hongliangli/omni_bench/models/Qwen2.5-Omni-3B",
        "qwen2.5-omni",
    ),
    "lfm3-omni-2b": (
        "/root/data-fs/hongliangli/mm_eval/models/lfm3-omni-2b",
        "generic",
    ),
    "edgein-omni-2b": (
        "/root/data-fs/hongliangli/mm_eval/models/edgein-omni-2b",
        "generic",
    ),
}


def line_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def mmlu_count(config):
    candidates = [
        os.path.join(paths.MMLU_DIR, config, "test-00000-of-00001.parquet"),
        os.path.join(paths.DATA, "hf", "MMLU-ProX", config, "test-00000-of-00001.parquet"),
    ]
    hub_root = os.path.join(paths.HF_HOME, "hub", "datasets--li-lab--MMLU-ProX", "snapshots")
    if os.path.isdir(hub_root):
        for snap in os.listdir(hub_root):
            candidates.append(os.path.join(hub_root, snap, config, "test-00000-of-00001.parquet"))
    for path in candidates:
        if os.path.exists(path):
            import pyarrow.parquet as pq
            return pq.ParquetFile(path).metadata.num_rows
    return 0


def expected(task, config):
    if task == "mmlu_prox":
        return mmlu_count(config)
    if task == "wmt24pp":
        src = os.path.join(paths.WMT_DIR, f"{config}.jsonl")
        n = 0
        if os.path.exists(src):
            import json
            with open(src, encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("is_bad_source"):
                        continue
                    n += 1
        return n
    if task == "ztts2":
        return line_count(os.path.join(paths.DATA, "ztts2", f"{config}.jsonl"))
    return line_count(os.path.join(paths.DATA, task, f"{config}.jsonl"))


def jobs_for(model_id, include_old, include_new):
    jobs = []
    if include_old:
        for config in MMLU_DASH:
            jobs.append(("infer_text.py", "mmlu_prox", config, 2))
        for config in WMT_DASH:
            jobs.append(("infer_text.py", "wmt24pp", config, 1))
        jobs.append(("infer_mm.py", "exams_v", "full", 2))
        jobs.append(("infer_mm.py", "mmtit", "other2en", 1))
        jobs.append(("infer_mm.py", "mmtit", "other2zh_full", 1))
        jobs.append(("infer_mm.py", "fleurs_slu", "full", 2))
        jobs.append(("infer_mm.py", "fleurs_s2tt", "en_zh", 1))
        jobs.append(("infer_mm.py", "fleurs_s2tt", "zh_en", 1))
        jobs.append(("infer_mm.py", "fleurs_s2tt", "en_de", 1))
        jobs.append(("infer_mm.py", "fleurs_s2tt", "de_en", 1))
        jobs.append(("infer_mm.py", "mmau_pro", "full", 2))
        jobs.append(("infer_mm.py", "sea_speech", "asr_zh_full", 1))
        if model_id in TTS_MODELS:
            for lang in ZTTS_DASH:
                jobs.append(("infer_tts.py", "ztts2", f"clean_{lang}", 1))
    if include_new:
        if os.path.exists(os.path.join(paths.DATA, "fleurs_slu", "dash.jsonl")):
            jobs.append(("infer_mm.py", "fleurs_slu", "dash", 2))
        if os.path.exists(os.path.join(paths.DATA, "fleurs_asr", "dash.jsonl")):
            jobs.append(("infer_mm.py", "fleurs_asr", "dash", 2))
        for config in ("dash_xx_en", "dash_en_xx", "dash_xx_zh"):
            if os.path.exists(os.path.join(paths.DATA, "fleurs_s2tt", f"{config}.jsonl")):
                jobs.append(("infer_mm.py", "fleurs_s2tt", config, 2))
    ready = []
    model_path, family = MODELS[model_id]
    for script, task, config, nshards in jobs:
        want = expected(task, config)
        if want <= 0:
            print("SKIP_EMPTY", model_id, task, config, flush=True)
            continue
        folder = os.path.join(paths.RUNS, task, model_id)
        have_total = 0
        if os.path.isdir(folder):
            for name in os.listdir(folder):
                if name.startswith(config + "_shard") and name.endswith(".jsonl"):
                    have_total += line_count(os.path.join(folder, name))
        # Older runs used a different shard split. A finished slice stays finished.
        if have_total >= want:
            continue
        for shard in range(nshards):
            out = os.path.join(folder, f"{config}_shard{shard}.jsonl")
            have = line_count(out)
            shard_want = want // nshards + (1 if shard < want % nshards else 0)
            if have >= shard_want:
                continue
            ready.append((script, model_id, model_path, family, task, config, shard, nshards, out))
    return ready


def launch(job, gpu):
    script, model_id, model_path, family, task, config, shard, nshards, out = job
    os.makedirs(os.path.dirname(out), exist_ok=True)
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), script)
    if script == "infer_tts.py":
        cmd = [paths.PYTHON, script_path, "--model", model_id, "--config", config, "--out", out]
    else:
        cmd = [
            paths.PYTHON, script_path,
            "--model", model_path, "--family", family, "--task", task, "--config", config,
            "--shard", str(shard), "--nshards", str(nshards), "--out", out,
        ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["MM_EVAL_DATA"] = paths.DATA
    env["MM_EVAL_ROOT"] = paths.ROOT
    env["MM_EVAL_WMT"] = paths.WMT_DIR
    env["MM_EVAL_MMLU"] = paths.MMLU_DIR
    env["PYTHONNOUSERSITE"] = "1"
    path_parts = []
    if paths.SITE:
        path_parts.append(paths.SITE)
    if script == "infer_tts.py":
        path_parts.append("/root/data-tmp/hongliangli/.local/lib/python3.10/site-packages")
    if env.get("PYTHONPATH"):
        path_parts.append(env["PYTHONPATH"])
    if path_parts:
        env["PYTHONPATH"] = os.pathsep.join(path_parts)
    env.setdefault("HF_HOME", paths.HF_HOME)
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env.setdefault("TMPDIR", "/root/data-tmp/hongliangli/tmp")
    log = os.path.join(paths.ROOT, "logs", f"camp_{model_id}_{task}_{config}_{shard}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    handle = open(log, "w", encoding="utf-8")
    print("START", gpu, model_id, task, config, shard, flush=True)
    return subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT), handle, gpu, job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--old", action="store_true")
    parser.add_argument("--new", action="store_true")
    args = parser.parse_args()
    gpus = paths.gpus()
    queue = []
    for model_id in args.models:
        queue.extend(jobs_for(model_id, args.old, args.new))
    print("QUEUE", len(queue), "GPUS", gpus, flush=True)
    running = []
    free = list(gpus)
    while queue or running:
        while queue and free:
            gpu = free.pop(0)
            running.append(launch(queue.pop(0), gpu))
        time.sleep(5)
        still = []
        for proc, handle, gpu, job in running:
            code = proc.poll()
            if code is None:
                still.append((proc, handle, gpu, job))
                continue
            handle.close()
            print("DONE", gpu, job[1], job[4], job[5], job[6], "code", code, flush=True)
            free.append(gpu)
        running = still
    print("CAMPAIGN_DONE", flush=True)


if __name__ == "__main__":
    main()
