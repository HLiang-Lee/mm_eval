"""Download COMET and MetricX-24 scoring models into the local HF cache."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()

COMET_MODEL = os.environ.get("MM_EVAL_COMET", "Unbabel/wmt22-comet-da")
METRICX_MODEL = os.environ.get("MM_EVAL_METRICX", "google/metricx-24-hybrid-xl-v2p6")
METRICX_TOKENIZER = os.environ.get("MM_EVAL_METRICX_TOKENIZER", "google/mt5-xl")


def main():
    os.makedirs(paths.METRIC_DIR, exist_ok=True)
    from huggingface_hub import snapshot_download

    for repo in (METRICX_TOKENIZER, METRICX_MODEL):
        print("GET", repo, flush=True)
        snapshot_download(
            repo,
            local_dir=os.path.join(paths.METRIC_DIR, repo.replace("/", "--")),
            ignore_patterns=["*.msgpack", "*.h5", "tf_model*", "flax_model*", "rust_model*"],
        )
    try:
        from comet import download_model

        print("GET", COMET_MODEL, flush=True)
        print("COMET", download_model(COMET_MODEL), flush=True)
    except Exception as exc:
        print("COMET_SKIP", type(exc).__name__, exc, flush=True)
        snapshot_download(COMET_MODEL)
    print("METRICS_DONE", flush=True)


if __name__ == "__main__":
    main()
