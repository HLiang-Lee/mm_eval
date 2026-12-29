"""Keep eval GPUs busy. GPU 0 stays empty. GPUs 2-3 are reserved for Qwen3-Omni.

Adopts already running infer jobs, then fills any idle dispatch card from the queue.
Does not stop other users' processes.
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import run_campaign as rc

MODELS_5SHOT = [
    "qwen2.5-omni-3b",
    "lfm3-omni-2b",
    "edgein-omni-2b",
    "qwen2.5-omni-7b",
    "minicpm-o-4.5",
    "qwen3-omni",
]
QWEN3 = (
    "/root/data-fs/hongliangli/models/Qwen3-Omni-30B-A3B-Instruct",
    "generic",
)
TTS_RERUN = ["clean_es", "clean_fr", "clean_de", "clean_hi", "clean_it", "clean_tr", "clean_fil", "clean_he"]


def gpu_list():
    # GPU 0 stays empty. GPUs 2-3 serve Qwen3-Omni on port 33112.
    raw = os.environ.get("MM_EVAL_GPUS", "1,4,5,6,7")
    return [int(item) for item in raw.split(",") if item.strip()]


def parse_cmd(cmd):
    parts = cmd.split()
    info = {"cmd": cmd}
    for index, part in enumerate(parts):
        if part in ("--out", "--model", "--task", "--config", "--shard", "--nshards", "--family") and index + 1 < len(parts):
            info[part[2:]] = parts[index + 1]
    return info


def live_infer():
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if (
            "infer_text.py" not in cmd
            and "infer_mm.py" not in cmd
            and "infer_tts.py" not in cmd
            and "infer_mmlu_5shot.py" not in cmd
            and "infer_mmlu_5shot_letter.py" not in cmd
        ):
            continue
        if "hongliangli" not in cmd and "/mm_eval/" not in cmd:
            continue
        info = parse_cmd(cmd)
        info["pid"] = int(pid)
        found.append(info)
    return found


def pid_gpu(pid):
    try:
        env = open(f"/proc/{pid}/environ", "rb").read().split(b"\x00")
    except OSError:
        return None
    for item in env:
        if item.startswith(b"CUDA_VISIBLE_DEVICES="):
            value = item.decode().split("=", 1)[1].split(",")[0].strip()
            if value.isdigit():
                return int(value)
    return None


def shard_done(path, want):
    return rc.line_count(path) >= want


def existing_nshards(folder, config):
    found = set()
    if not os.path.isdir(folder):
        return 0
    prefix = config + "_shard"
    for name in os.listdir(folder):
        if name.startswith(prefix) and name.endswith(".jsonl"):
            mid = name[len(prefix) : -6]
            if mid.isdigit():
                found.add(int(mid))
    return (max(found) + 1) if found else 0


def slice_have(folder, config):
    have_total = 0
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            if name.startswith(config + "_shard") and name.endswith(".jsonl"):
                have_total += rc.line_count(os.path.join(folder, name))
    return have_total


def add_shards(queue, script, model_id, model_path, family, task, config, nshards, folder):
    want = rc.mmlu_count(config) if task in ("mmlu_prox_5shot", "mmlu_prox_5shot_letter") else rc.expected(task, config)
    if want <= 0:
        return
    have_total = slice_have(folder, config)
    if have_total >= want:
        return
    for shard in range(nshards):
        out = os.path.join(folder, f"{config}_shard{shard}.jsonl")
        shard_want = want // nshards + (1 if shard < want % nshards else 0)
        if rc.line_count(out) >= shard_want:
            continue
        queue.append((script, model_id, model_path, family, task, config, shard, nshards, out))


def strip_tts_errors(path):
    if not os.path.exists(path):
        return
    import json

    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    keep = [row for row in rows if row.get("wer") is not None and not row.get("error")]
    if len(keep) == len(rows):
        return
    with open(path, "w", encoding="utf-8") as handle:
        for row in keep:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("STRIP_TTS", path, "kept", len(keep), "dropped", len(rows) - len(keep), flush=True)


def build_queue(n_gpu, strip_tts=False):
    queue = []
    models = dict(rc.MODELS)
    models["qwen3-omni"] = QWEN3
    # Finish the in-flight 0-shot campaign first, including MiniCPM remainder.
    for model_id in ["minicpm-o-4.5", "qwen2.5-omni-7b", "qwen2.5-omni-3b", "lfm3-omni-2b", "edgein-omni-2b"]:
        model_path, family = models[model_id]
        jobs = rc.jobs_for(model_id, True, True)
        seen = set()
        for script, _mid, _mp, _fam, task, config, shard, nshards, out in jobs:
            if task == "ztts2":
                continue
            key = (task, config)
            if key in seen:
                continue
            seen.add(key)
            folder = os.path.dirname(out)
            add_shards(queue, script, model_id, model_path, family, task, config, nshards, folder)
    # Official 5-shot MMLU-ProX. Keep 7 shards so in-flight files stay valid.
    nshards = 7
    # Finish a partially written official 5-shot language before switching settings.
    partial_5shot = set()
    for model_id in MODELS_5SHOT:
        model_path, family = models[model_id]
        for config in rc.MMLU_DASH:
            folder = os.path.join(paths.RUNS, "mmlu_prox_5shot", model_id)
            have = slice_have(folder, config)
            want = rc.mmlu_count(config)
            if 0 < have < want:
                partial_5shot.add((model_id, config))
                add_shards(queue, "infer_mmlu_5shot.py", model_id, model_path, family, "mmlu_prox_5shot", config, nshards, folder)
    # 5-shot letter-only control. Same examples as official 5-shot, no CoT.
    for model_id in MODELS_5SHOT:
        model_path, family = models[model_id]
        for config in rc.MMLU_DASH:
            folder = os.path.join(paths.RUNS, "mmlu_prox_5shot_letter", model_id)
            add_shards(
                queue,
                "infer_mmlu_5shot_letter.py",
                model_id,
                model_path,
                family,
                "mmlu_prox_5shot_letter",
                config,
                nshards,
                folder,
            )
    for model_id in MODELS_5SHOT:
        model_path, family = models[model_id]
        for config in rc.MMLU_DASH:
            folder = os.path.join(paths.RUNS, "mmlu_prox_5shot", model_id)
            if (model_id, config) in partial_5shot:
                continue
            add_shards(queue, "infer_mmlu_5shot.py", model_id, model_path, family, "mmlu_prox_5shot", config, nshards, folder)
    # Qwen3 0-shot dashboard cells are still empty.
    model_path, family = QWEN3
    for config in rc.MMLU_DASH:
        folder = os.path.join(paths.RUNS, "mmlu_prox", "qwen3-omni")
        add_shards(queue, "infer_text.py", "qwen3-omni", model_path, family, "mmlu_prox", config, nshards, folder)
    # 7B TTS slices that look finished only because CUDA errors filled the file.
    for config in TTS_RERUN:
        folder = os.path.join(paths.RUNS, "ztts2", "qwen2.5-omni-7b")
        out = os.path.join(folder, f"{config}_shard0.jsonl")
        if strip_tts:
            strip_tts_errors(out)
        want = rc.expected("ztts2", config)
        if rc.line_count(out) < want:
            queue.append(("infer_tts.py", "qwen2.5-omni-7b", models["qwen2.5-omni-7b"][0], "qwen2.5-omni", "ztts2", config, 0, 1, out))
    return queue


def launch(job, gpu):
    script, model_id, model_path, family, task, config, shard, nshards, out = job
    os.makedirs(os.path.dirname(out), exist_ok=True)
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), script)
    if script == "infer_tts.py":
        cmd = [paths.PYTHON, script_path, "--model", model_id, "--config", config, "--out", out]
    elif script in ("infer_mmlu_5shot.py", "infer_mmlu_5shot_letter.py"):
        cmd = [
            paths.PYTHON, script_path,
            "--model", model_path, "--family", family, "--config", config,
            "--shard", str(shard), "--nshards", str(nshards), "--out", out,
        ]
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
    log = os.path.join(paths.ROOT, "logs", f"pool_{model_id}_{task}_{config}_{shard}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    handle = open(log, "w", encoding="utf-8")
    print("START", gpu, model_id, task, config, shard, flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
    return {"proc": proc, "handle": handle, "gpu": gpu, "job": job, "pid": proc.pid, "adopted": False}


def util_line():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
    except Exception as exc:
        return f"UTIL_ERR {exc}"
    parts = []
    for line in out.strip().splitlines():
        index, util, mem = [item.strip() for item in line.split(",")]
        parts.append(f"{index}:{util}%/{mem}MiB")
    return "UTIL " + " ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adopt", action="store_true")
    args = parser.parse_args()
    gpus = gpu_list()
    queue = build_queue(len(gpus), strip_tts=True)
    running = []
    busy = set()
    claimed_out = set()
    if args.adopt:
        for info in live_infer():
            gpu = pid_gpu(info["pid"])
            out = info.get("out")
            if gpu is None or not out:
                continue
            running.append({
                "proc": None,
                "handle": None,
                "gpu": gpu,
                "job": ("adopted", info.get("model"), "", "", info.get("task"), info.get("config"), info.get("shard"), info.get("nshards"), out),
                "pid": info["pid"],
                "adopted": True,
            })
            busy.add(gpu)
            claimed_out.add(out)
            print("ADOPT", gpu, info["pid"], out, flush=True)
    queue = [job for job in queue if job[8] not in claimed_out]
    print("QUEUE", len(queue), "GPUS", gpus, "BUSY", sorted(busy), flush=True)
    last_util = 0
    while queue or running:
        free = [gpu for gpu in gpus if gpu not in busy]
        while queue and free:
            gpu = free.pop(0)
            job = queue.pop(0)
            if job[8] in claimed_out:
                continue
            item = launch(job, gpu)
            running.append(item)
            busy.add(gpu)
            claimed_out.add(job[8])
        time.sleep(5)
        still = []
        for item in running:
            alive = False
            if item["adopted"]:
                alive = os.path.exists(f"/proc/{item['pid']}")
            else:
                code = item["proc"].poll()
                alive = code is None
                if not alive:
                    item["handle"].close()
                    print("DONE", item["gpu"], item["job"][1], item["job"][4], item["job"][5], item["job"][6], "code", code, flush=True)
            if alive:
                still.append(item)
                continue
            if item["adopted"]:
                print("DONE_ADOPT", item["gpu"], item["pid"], item["job"][8], flush=True)
            busy.discard(item["gpu"])
            claimed_out.discard(item["job"][8])
        running = still
        now = time.time()
        if now - last_util >= 60:
            print(util_line(), "RUN", len(running), "LEFT", len(queue), flush=True)
            last_util = now
            # Rebuild leftover queue so finished adopted shards are not relaunched
            # and newly freed work is visible. Keep unstarted jobs only.
            fresh = build_queue(len(gpus), strip_tts=False)
            running_out = {item["job"][8] for item in running}
            queue = [job for job in fresh if job[8] not in running_out]
    print("POOL_DONE", flush=True)


if __name__ == "__main__":
    main()
