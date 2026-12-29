"""Keep free GPUs on LFM3-Omni-2B only.

Other models stay out of the queue. A job already running or already complete
is left alone. Cards that already have a process, including the vLLM service,
are not interrupted.
"""
import glob
import json
import os
import subprocess
import time

ROOT = "/root/data-fs/hongliangli/mm_eval"
DATA = "/root/data-tmp/hongliangli/mm_eval_data"
PY = "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/bin/python"
MMLU_TOTAL = 11759
HEADLINE = ["en-zh_CN", "en-de_DE", "en-ja_JP", "en-fr_FR"]
# Different modalities first, so the first free cards cover more than one direction.
MM_ORDER = [
    ("exams_v", "test"),
    ("mmtit", "other2en"),
    ("fleurs_slu", "mix"),
    ("covost2", "en_zh-CN"),
    ("mmau_pro", "mcq"),
    ("sea_speech", "asr_zh"),
    ("mmtit", "other2zh"),
    ("covost2", "en_de"),
    ("covost2", "de_en"),
    ("covost2", "zh-CN_en"),
]
# These checkpoints do not produce usable text on the current transformers build.
SKIP = {
    "phi-4-multimodal-instruct",
    "chroma-4b",
    "lfm2.5-audio-1.5b",
    "d1-omni-2b",
}
# Only this model may be launched. Other checkpoints are not queued.
BATCHES = [
    ["lfm3-omni-2b"],
]


def all_gpus():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    return [int(line.strip()) for line in proc.stdout.splitlines() if line.strip()]


def gpu_busy(index):
    proc = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    return bool(proc.stdout.strip())


def model_path(model):
    path = model.get("local") or os.path.join(ROOT, "models", model["id"])
    if os.path.exists(os.path.join(path, "config.json")):
        return path
    return None


def line_count(paths):
    total = 0
    for path in paths:
        if "smoke" in os.path.basename(path):
            continue
        with open(path, encoding="utf-8") as handle:
            total += sum(1 for line in handle if line.strip())
    return total


def wmt_pairs():
    folder = os.path.join(ROOT, "data", "wmt24pp")
    found = []
    if not os.path.isdir(folder):
        return []
    for name in os.listdir(folder):
        if name.endswith(".jsonl"):
            found.append(name[: -len(".jsonl")])
    rest = sorted(name for name in found if name not in HEADLINE)
    return [name for name in HEADLINE if name in found] + rest


def wmt_expected(config, cache):
    if config not in cache:
        count = 0
        path = os.path.join(ROOT, "data", "wmt24pp", f"{config}.jsonl")
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if not json.loads(line).get("is_bad_source"):
                    count += 1
        cache[config] = count
    return cache[config]


def mm_manifest():
    path = os.path.join(DATA, "manifest.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def done(model_id, task, config, cache, manifest):
    if task == "mmlu_prox":
        paths = glob.glob(os.path.join(ROOT, "runs", task, model_id, "*shard*.jsonl"))
        return line_count(paths) >= MMLU_TOTAL
    paths = glob.glob(os.path.join(ROOT, "runs", task, model_id, f"{config}_shard*.jsonl"))
    if task == "wmt24pp":
        return line_count(paths) >= wmt_expected(config, cache)
    expected = int(manifest.get(f"{task}/{config}", 0))
    return expected > 0 and line_count(paths) >= expected


def running_jobs():
    proc = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True)
    found = set()
    for line in proc.stdout.splitlines():
        if "infer_text.py" not in line and "infer_mm.py" not in line:
            continue
        parts = line.split()
        task = config = model = ""
        for index, part in enumerate(parts):
            if part == "--task" and index + 1 < len(parts):
                task = parts[index + 1]
            elif part == "--config" and index + 1 < len(parts):
                config = parts[index + 1]
            elif part == "--model" and index + 1 < len(parts):
                model = os.path.basename(parts[index + 1].rstrip("/"))
        if task and config and model:
            found.add((model, task, config))
    return found


def ordered_models(models):
    by_id = {model["id"]: model for model in models}
    ordered = []
    seen = set()
    for batch in BATCHES:
        for model_id in batch:
            model = by_id.get(model_id)
            if model is None or model_id in seen:
                continue
            ordered.append(model)
            seen.add(model_id)
    return ordered


def jobs(models, pairs, manifest):
    batch1_ids = set(BATCHES[0])
    batch1 = []
    later = []
    for model in ordered_models(models):
        if model["id"] in batch1_ids:
            batch1.append(model)
        else:
            later.append(model)
    ordered = []
    for model in batch1:
        for config in ("en", "zh"):
            ordered.append((model, "mmlu_prox", config))
        for config in pairs:
            ordered.append((model, "wmt24pp", config))
    for model in batch1:
        for task, config in MM_ORDER:
            if int(manifest.get(f"{task}/{config}", 0)) > 0:
                ordered.append((model, task, config))
    for model in later:
        for config in ("en", "zh"):
            ordered.append((model, "mmlu_prox", config))
        for config in pairs:
            ordered.append((model, "wmt24pp", config))
    return ordered


def main():
    registry = json.load(open(os.path.join(ROOT, "registry.json"), encoding="utf-8"))
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/lib/python3.10/site-packages",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HUB_DISABLE_XET": "1",
        "HF_HOME": "/root/data-tmp/hongliangli/hf",
        "TMPDIR": "/root/data-tmp/hongliangli/tmp",
        "TRITON_CACHE_DIR": "/root/data-tmp/hongliangli/triton-cache",
        "MM_EVAL_DATA": DATA,
    })
    env["PATH"] = "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/bin:" + env.get("PATH", "")
    models = []
    for model in registry["models"]:
        if "text" not in model["modalities"] or model["id"] in SKIP:
            continue
        path = model_path(model)
        if path is None:
            continue
        model = dict(model)
        model["path"] = path
        models.append(model)
    pairs = wmt_pairs()
    cache = {}
    while True:
        active = running_jobs()
        gpus = all_gpus()
        free_gpus = [gpu for gpu in gpus if not gpu_busy(gpu)]
        manifest = mm_manifest()
        print(f"POOL {gpus} FREE {free_gpus}", flush=True)
        pending = 0
        announced = False
        for model, task, config in jobs(models, pairs, manifest):
            aliases = {model["id"], os.path.basename(model["path"].rstrip("/"))}
            if any((name, task, config) in active for name in aliases):
                continue
            if done(model["id"], task, config, cache, manifest):
                continue
            pending += 1
            if not announced:
                print(f"NEXT {model['id']} {task} {config}", flush=True)
                announced = True
            if not free_gpus:
                continue
            free = free_gpus.pop(0)
            out = os.path.join(ROOT, "runs", task, model["id"], f"{config}_shard0.jsonl")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            log = os.path.join(ROOT, "logs", f"{model['id']}_{task}_{config}.log")
            script = "infer_text.py" if task in ("mmlu_prox", "wmt24pp") else "infer_mm.py"
            cmd = [
                PY, os.path.join(ROOT, "scripts", script),
                "--model", model["path"], "--family", model["family"],
                "--task", task, "--config", config,
                "--shard", "0", "--nshards", "1", "--out", out,
            ]
            subprocess.Popen(
                cmd,
                env={**env, "CUDA_VISIBLE_DEVICES": str(free)},
                stdout=open(log, "a", encoding="utf-8"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            active.add((model["id"], task, config))
            print(f"START gpu{free} {model['id']} {task} {config}", flush=True)
            time.sleep(20)
        print(f"PENDING {pending} STILL_FREE {free_gpus}", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
