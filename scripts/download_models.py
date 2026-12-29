"""Download model weights. ModelScope first, then hf-mirror.

Skip a model that already has config.json. Override paths with MM_EVAL_ROOT,
MM_EVAL_PYTHON, and HF_HOME.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()


def ready(path):
    return os.path.exists(os.path.join(path, "config.json"))


def main():
    registry = json.load(open(os.path.join(paths.ROOT, "registry.json"), encoding="utf-8"))
    os.makedirs(paths.MODELS, exist_ok=True)
    env = os.environ.copy()
    env["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    env["HF_HUB_DISABLE_XET"] = "1"
    env["HF_HOME"] = paths.HF_HOME
    for model in registry["models"]:
        dest = model.get("local") or os.path.join(paths.MODELS, model["id"])
        if ready(dest):
            print("HAVE", model["id"], dest, flush=True)
            continue
        os.makedirs(dest, exist_ok=True)
        print("GET", model["id"], model["hub"], flush=True)
        ms = subprocess.run(
            ["modelscope", "download", "--model", model["hub"], "--local_dir", dest],
            env=env,
        )
        if ms.returncode == 0 and ready(dest):
            print("OK_MS", model["id"], flush=True)
            continue
        hf = subprocess.run(
            [
                paths.PYTHON,
                "-c",
                "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])",
                model["hub"],
                dest,
            ],
            env=env,
        )
        print("HF", model["id"], hf.returncode, flush=True)


if __name__ == "__main__":
    sys.exit(main())
