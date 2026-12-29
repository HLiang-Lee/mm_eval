"""Keep GPUs 2-7 busy across the full-set benches.

Stops the MMAU-only chains, then runs Qwen, LFM, EdgeIn, and Kanana on
MMAU-Pro, EXAMS-V, MMTIT Chinese, FLEURS language ID, and SEA Chinese
as each full jsonl becomes available. Finished shard lines are resumed.
"""
import glob
import os
import subprocess
import time

ROOT = "/root/data-fs/hongliangli/mm_eval"
DATA = "/root/data-tmp/hongliangli/mm_eval_data"
PY = "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/bin/python"
GPUS = [2, 3, 4, 5, 6, 7]
MODELS = [
    ("qwen2.5-omni-3b", "/root/data-fs/hongliangli/omni_bench/models/Qwen2.5-Omni-3B", "qwen2.5-omni"),
    ("lfm3-omni-2b", os.path.join(ROOT, "models", "lfm3-omni-2b"), "generic"),
    ("edgein-omni-2b", os.path.join(ROOT, "models", "edgein-omni-2b"), "generic"),
    ("kanana-2-o-1.3b", os.path.join(ROOT, "models", "kanana-2-o-1.3b"), "generic"),
]
# nshards is fixed for MMAU because those shard files already exist.
SPECS = [
    ("mmau_pro", "full", 6),
    ("exams_v", "full", 2),
    ("mmtit", "other2zh_full", 1),
    ("fleurs_slu", "full", 2),
    ("sea_speech", "asr_zh_full", 1),
]
ENV = {
    "PYTHONPATH": "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/lib/python3.10/site-packages",
    "HF_ENDPOINT": "https://hf-mirror.com",
    "HF_HUB_DISABLE_XET": "1",
    "HF_HOME": "/root/data-tmp/hongliangli/hf",
    "HF_HUB_CACHE": "/root/data-tmp/hongliangli/.cache/huggingface/hub",
    "TMPDIR": "/root/data-tmp/hongliangli/tmp",
    "TRITON_CACHE_DIR": "/root/data-tmp/hongliangli/triton-cache",
    "MM_EVAL_DATA": DATA,
    "EDGEIN_SRC": "/root/data-tmp/hongliangli/src/EdgeIn-Omni-2B",
    "PATH": "/root/data-tmp/hongliangli/miniconda3/envs/coh-agent/bin:" + os.environ.get("PATH", ""),
}
TTS_LANGS = [
    "zh", "de", "ja", "fr", "es", "it", "ko", "pt", "nl",
    "ar", "da", "el", "fi", "he", "pl", "sv", "tr",
]


def line_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def source_path(task, config):
    return os.path.join(DATA, task, f"{config}.jsonl")


def shard_total(task, config, shard, nshards):
    path = source_path(task, config)
    total = 0
    index = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and index % nshards == shard:
                total += 1
            if line.strip():
                index += 1
    return total


def out_path(task, model_id, config, shard):
    return os.path.join(ROOT, "runs", task, model_id, f"{config}_shard{shard}.jsonl")


class Adopted:
    def __init__(self, pid):
        self.pid = pid
        self.returncode = None

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            self.returncode = 0
            return 0
        return None


def takeover():
    """Only stop the old MMAU-only shell chains. Live infer processes stay."""
    proc = subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True, text=True)
    pids = []
    for line in proc.stdout.splitlines():
        if "mmau_full_gpu" not in line or "run_cross_queue.py" in line:
            continue
        pid = line.strip().split()[0]
        if pid.isdigit():
            pids.append(int(pid))
    for pid in pids:
        try:
            os.kill(pid, 15)
            print(f"STOP {pid}", flush=True)
        except ProcessLookupError:
            pass
    if pids:
        time.sleep(5)


def busy_gpus():
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    uuids = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    listing = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    busy = set()
    for line in listing.stdout.splitlines():
        index, uuid, memory = [part.strip() for part in line.split(",")]
        used = int(memory.split()[0])
        if uuid in uuids or used > 4000:
            busy.add(int(index))
    return busy


def interleave(jobs):
    buckets = {}
    order = []
    for job in jobs:
        buckets.setdefault(job["task"], []).append(job)
    tasks = [spec[0] for spec in SPECS]
    while any(buckets.get(task) for task in tasks):
        for task in tasks:
            bucket = buckets.get(task)
            if bucket:
                order.append(bucket.pop(0))
    return order


def build_jobs():
    jobs = []
    for task, config, nshards in SPECS:
        path = source_path(task, config)
        if not os.path.exists(path):
            continue
        for shard in range(nshards):
            for model_id, model_path, family in MODELS:
                jobs.append({
                    "task": task,
                    "config": config,
                    "nshards": nshards,
                    "shard": shard,
                    "model_id": model_id,
                    "model_path": model_path,
                    "family": family,
                    "fails": 0,
                })
    return jobs


def job_key(job):
    return (job["task"], job["config"], job["model_id"], job["shard"])


def finished(job):
    expected = shard_total(job["task"], job["config"], job["shard"], job["nshards"])
    return expected > 0 and line_count(out_path(job["task"], job["model_id"], job["config"], job["shard"])) >= expected


def launch(job, gpu):
    out = out_path(job["task"], job["model_id"], job["config"], job["shard"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log = os.path.join(
        ROOT, "logs",
        f"cross_{job['task']}_{job['model_id']}_s{job['shard']}.log",
    )
    cmd = [
        PY, os.path.join(ROOT, "scripts", "infer_mm.py"),
        "--model", job["model_path"], "--family", job["family"],
        "--task", job["task"], "--config", job["config"],
        "--shard", str(job["shard"]), "--nshards", str(job["nshards"]),
        "--out", out,
    ]
    env = os.environ.copy()
    env.update(ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    handle = open(log, "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"START gpu{gpu} {job['model_id']} {job['task']} {job['config']} shard{job['shard']} pid{proc.pid}", flush=True)
    return proc


def tts_source(lang):
    return os.path.join(DATA, "ztts2", f"clean_{lang}.jsonl")


def tts_out(lang):
    return os.path.join(ROOT, "runs", "ztts2", "edgein-omni-2b", f"clean_{lang}_shard0.jsonl")


def tts_done(lang):
    return line_count(tts_out(lang)) >= line_count(tts_source(lang)) > 0


def tts_jobs():
    jobs = []
    for lang in TTS_LANGS:
        if not os.path.exists(tts_source(lang)) or tts_done(lang):
            continue
        jobs.append({
            "kind": "tts",
            "task": "ztts2",
            "config": f"clean_{lang}",
            "model_id": "edgein-omni-2b",
            "lang": lang,
            "fails": 0,
        })
    return jobs


def launch_tts(job, gpu):
    out = tts_out(job["lang"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log = os.path.join(ROOT, "logs", f"cross_tts_edgein_{job['lang']}.log")
    cmd = [
        PY, os.path.join(ROOT, "scripts", "infer_tts.py"),
        "--model", "edgein-omni-2b",
        "--config", job["config"],
        "--out", out,
    ]
    env = os.environ.copy()
    env.update(ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    handle = open(log, "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"START gpu{gpu} edgein-omni-2b ztts2 {job['config']} pid{proc.pid}", flush=True)
    return proc


def adopt(running):
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    listing = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    uuid_to_gpu = {}
    for line in listing.stdout.splitlines():
        index, uuid = [part.strip() for part in line.split(",")]
        uuid_to_gpu[uuid] = int(index)
    for line in apps.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid_text = [part.strip() for part in line.split(",")]
        gpu = uuid_to_gpu.get(uuid)
        if gpu not in GPUS or not pid_text.isdigit():
            continue
        cmd = subprocess.run(["ps", "-p", pid_text, "-o", "cmd="], capture_output=True, text=True).stdout
        if "infer_mm.py" not in cmd and "infer_tts.py" not in cmd:
            continue
        if "infer_tts.py" in cmd:
            lang = ""
            parts = cmd.split()
            for index, part in enumerate(parts):
                if part == "--config" and index + 1 < len(parts) and parts[index + 1].startswith("clean_"):
                    lang = parts[index + 1].split("_", 1)[1]
            if not lang:
                continue
            job = {"kind": "tts", "task": "ztts2", "config": f"clean_{lang}", "model_id": "edgein-omni-2b", "lang": lang, "fails": 0}
        else:
            fields = {}
            parts = cmd.split()
            for index, part in enumerate(parts):
                if part in ("--task", "--config", "--shard", "--model") and index + 1 < len(parts):
                    fields[part] = parts[index + 1]
            if not {"--task", "--config", "--shard", "--model"} <= set(fields):
                continue
            model_id = os.path.basename(fields["--model"].rstrip("/"))
            family = "qwen2.5-omni" if model_id == "qwen2.5-omni-3b" else "generic"
            model_path = fields["--model"]
            job = {
                "kind": "mm",
                "task": fields["--task"],
                "config": fields["--config"],
                "shard": int(fields["--shard"]),
                "nshards": 1,
                "model_id": model_id,
                "model_path": model_path,
                "family": family,
                "fails": 0,
            }
            for task, config, nshards in SPECS:
                if task == job["task"] and config == job["config"]:
                    job["nshards"] = nshards
        running[gpu] = (Adopted(int(pid_text)), job)
        print(f"ADOPT gpu{gpu} pid{pid_text} {job['model_id']} {job['task']} {job['config']}", flush=True)


def job_done(job):
    if job.get("kind") == "tts":
        return tts_done(job["lang"])
    return finished(job)


def main():
    takeover()
    known = set()
    queue = []
    running = {}
    parked = []
    adopt(running)
    for _proc, job in running.values():
        if job.get("kind") != "tts":
            known.add(job_key(job))
    while True:
        added = []
        for job in build_jobs():
            key = job_key(job)
            if key in known:
                continue
            known.add(key)
            added.append(job)
            print(f"ADD {job['model_id']} {job['task']} {job['config']} shard{job['shard']}", flush=True)
        if added:
            queue = interleave(queue + added)
        still = []
        for gpu, (proc, job) in list(running.items()):
            if proc.poll() is None:
                continue
            if job.get("kind") == "tts":
                grew = line_count(tts_out(job["lang"]))
            else:
                grew = line_count(out_path(job["task"], job["model_id"], job["config"], job["shard"]))
            print(f"EXIT gpu{gpu} {job['model_id']} {job['task']} code{proc.returncode} lines{grew}", flush=True)
            if not job_done(job):
                job["fails"] += 1
                if job["fails"] >= 2:
                    parked.append(job)
                    print(f"PARK {job['model_id']} {job['task']} {job['config']}", flush=True)
                elif job.get("kind") == "tts":
                    still.append(job)
                else:
                    still.append(job)
            del running[gpu]
        queue = still + queue
        busy = busy_gpus()
        free = [gpu for gpu in GPUS if gpu not in busy and gpu not in running]
        launched = False
        deferred = []
        while free and queue:
            job = queue.pop(0)
            if finished(job):
                print(f"DONE {job['model_id']} {job['task']} {job['config']} shard{job['shard']}", flush=True)
                continue
            if not os.path.exists(source_path(job["task"], job["config"])):
                deferred.append(job)
                continue
            gpu = free.pop(0)
            running[gpu] = (launch(job, gpu), job)
            launched = True
            time.sleep(2)
        queue = deferred + queue
        busy = busy_gpus()
        free = [gpu for gpu in GPUS if gpu not in busy and gpu not in running]
        if free and not any(not finished(job) and os.path.exists(source_path(job["task"], job["config"])) for job in queue):
            for job in tts_jobs():
                if not free:
                    break
                if any(item.get("kind") == "tts" and item.get("lang") == job["lang"] for _proc, item in running.values()):
                    continue
                gpu = free.pop(0)
                running[gpu] = (launch_tts(job, gpu), job)
                launched = True
                time.sleep(2)
        missing = [spec for spec in SPECS if not os.path.exists(source_path(spec[0], spec[1]))]
        primary_done = (
            not missing
            and not queue
            and not any(job.get("kind") != "tts" for _proc, job in running.values())
            and len(known) >= len(MODELS) * sum(spec[2] for spec in SPECS)
        )
        if primary_done and not running and not tts_jobs():
            print(f"QUEUE_DONE parked={len(parked)}", flush=True)
            return
        if not launched:
            time.sleep(5)


if __name__ == "__main__":
    main()
