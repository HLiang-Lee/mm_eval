"""Download the same evaluation sets used by this suite and materialize jsonl.

Safe to rerun. Existing prepared files are left in place. FLEURS is fetched
only for the configs this suite actually uses, not the full 102-language dump.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import fleurs_dash

paths.apply_runtime_env()
HF = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
DATASETS = [
    ("google/wmt24pp", "dataset"),
    ("li-lab/MMLU-ProX", "dataset"),
    ("MBZUAI/EXAMS-V", "dataset"),
    ("VirtualLUO/MMTIT_Bench", "dataset"),
    ("gamma-lab-umd/MMAU-Pro", "dataset"),
    ("hf-audio/ztts2_eval_mini", "dataset"),
    ("MERaLiON/sea_audiobench_datasets_ASR", "dataset"),
    ("google/fleurs", "dataset"),
]
FLEURS = fleurs_dash.configs()
TTS_LANGS = [
    "en", "zh", "de", "es", "fr", "it", "ja", "pt", "ar",
    "hi", "tr", "id", "th", "fil", "vi", "he", "ms", "fa", "ru",
]


def have(path):
    return os.path.exists(path) and os.path.getsize(path) > 0


def snapshot(repo, dest, repo_type="dataset"):
    os.makedirs(dest, exist_ok=True)
    marker = os.path.join(dest, ".download_ok")
    if os.path.exists(marker):
        print("HAVE", repo, dest, flush=True)
        return
    env = os.environ.copy()
    env["HF_ENDPOINT"] = HF
    env["HF_HUB_DISABLE_XET"] = "1"
    env["HF_HOME"] = paths.HF_HOME
    code = (
        "from huggingface_hub import snapshot_download; "
        "snapshot_download(%r, repo_type=%r, local_dir=%r)"
        % (repo, repo_type, dest)
    )
    print("GET", repo, flush=True)
    subprocess.check_call([paths.PYTHON, "-c", code], env=env)
    open(marker, "w", encoding="utf-8").write(repo)


def run_prepare(script, *args):
    cmd = [paths.PYTHON, os.path.join(os.path.dirname(os.path.abspath(__file__)), script), *args]
    print("RUN", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["MM_EVAL_DATA"] = paths.DATA
    env["MM_EVAL_ROOT"] = paths.ROOT
    subprocess.check_call(cmd, env=env)


def fetch_fleurs():
    marker = os.path.join(paths.DATA, "hf", "fleurs", ".download_dash_ok")
    if os.path.exists(marker):
        print("HAVE fleurs configs", flush=True)
        return
    code = (
        "from datasets import load_dataset\n"
        "for name in %r:\n"
        "    load_dataset('google/fleurs', name, split='test')\n"
        "    print('FLEURS', name, flush=True)\n"
    ) % (FLEURS,)
    env = os.environ.copy()
    env["HF_ENDPOINT"] = HF
    env["HF_HOME"] = paths.HF_HOME
    subprocess.check_call([paths.PYTHON, "-c", code], env=env)
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    open(marker, "w", encoding="utf-8").write("fleurs")


def print_sources():
    print("HF_ENDPOINT", HF, flush=True)
    print("Official Hub: https://huggingface.co", flush=True)
    print("China mirror: https://hf-mirror.com", flush=True)
    for repo, repo_type in DATASETS:
        kind = "datasets" if repo_type == "dataset" else "models"
        print("SRC", repo, f"https://huggingface.co/{kind}/{repo}", f"{HF}/{kind}/{repo}", flush=True)


def materialize_wmt():
    os.makedirs(paths.WMT_DIR, exist_ok=True)
    missing = []
    from datasets import get_dataset_config_names, load_dataset

    try:
        configs = get_dataset_config_names("google/wmt24pp")
    except Exception:
        configs = []
    if not configs:
        configs = [
            name[:-6]
            for name in os.listdir(paths.WMT_DIR)
            if name.endswith(".jsonl")
        ]
    for config in configs:
        dest = os.path.join(paths.WMT_DIR, f"{config}.jsonl")
        if have(dest):
            continue
        missing.append(config)
        print("WMT", config, flush=True)
        frame = load_dataset("google/wmt24pp", config, split="train")
        with open(dest, "w", encoding="utf-8") as handle:
            for row in frame:
                handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    if not missing:
        print("HAVE wmt24pp jsonl", flush=True)


def main():
    os.makedirs(paths.DATA, exist_ok=True)
    os.makedirs(paths.WMT_DIR, exist_ok=True)
    print_sources()
    hf_root = os.path.join(paths.DATA, "hf")
    snapshot("google/wmt24pp", paths.WMT_DIR)
    materialize_wmt()
    snapshot("li-lab/MMLU-ProX", os.path.join(hf_root, "MMLU-ProX"))
    snapshot("MBZUAI/EXAMS-V", os.path.join(hf_root, "EXAMS-V"))
    snapshot("VirtualLUO/MMTIT_Bench", os.path.join(hf_root, "MMTIT_Bench"))
    snapshot("gamma-lab-umd/MMAU-Pro", os.path.join(hf_root, "MMAU-Pro"))
    snapshot("hf-audio/ztts2_eval_mini", os.path.join(hf_root, "ztts2_eval_mini"))
    snapshot("MERaLiON/sea_audiobench_datasets_ASR", os.path.join(hf_root, "sea_audiobench_datasets_ASR"))
    fetch_fleurs()

    prepared = {
        "exams": os.path.join(paths.DATA, "exams_v", "full.jsonl"),
        "mmtit_zh": os.path.join(paths.DATA, "mmtit", "other2zh_full.jsonl"),
        "mmtit_en": os.path.join(paths.DATA, "mmtit", "other2en.jsonl"),
        "fleurs": os.path.join(paths.DATA, "fleurs_slu", "full.jsonl"),
        "fleurs_lid_dash": os.path.join(paths.DATA, "fleurs_slu", "dash.jsonl"),
        "fleurs_asr": os.path.join(paths.DATA, "fleurs_asr", "dash.jsonl"),
        "fleurs_s2tt": os.path.join(paths.DATA, "fleurs_s2tt", "dash_xx_en.jsonl"),
        "sea": os.path.join(paths.DATA, "sea_speech", "asr_zh_full.jsonl"),
        "mmau": os.path.join(paths.DATA, "mmau_pro", "full.jsonl"),
    }
    if not have(prepared["mmau"]):
        run_prepare("prepare_mmau_full.py")
    if not all(have(path) for path in (prepared["exams"], prepared["mmtit_zh"], prepared["fleurs"], prepared["sea"])):
        run_prepare("prepare_full_rest.py", "all")
    if not have(prepared["mmtit_en"]):
        run_prepare("prepare_mm.py")
    if not all(have(path) for path in (prepared["fleurs_lid_dash"], prepared["fleurs_asr"], prepared["fleurs_s2tt"])):
        run_prepare("prepare_fleurs_dash.py")
    missing_tts = [
        lang for lang in TTS_LANGS
        if not have(os.path.join(paths.DATA, "ztts2", f"clean_{lang}.jsonl"))
    ]
    if missing_tts:
        run_prepare("prepare_tts.py", "--langs", *missing_tts)

    manifest = {}
    for dirpath, _, files in os.walk(paths.DATA):
        for name in files:
            if name.endswith(".jsonl"):
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as handle:
                    manifest[os.path.relpath(path, paths.DATA)] = sum(1 for line in handle if line.strip())
    out = os.path.join(paths.DATA, "manifest.lock.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print("FETCH_DONE", out, flush=True)


if __name__ == "__main__":
    main()
