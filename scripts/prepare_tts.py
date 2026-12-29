"""Materialize ZTTS2-Eval mini clean text panels.

The official rows also carry a prompt clip for zero-shot voice cloning.
This slice keeps the sentence text only. Synthesis uses each model's own
speaker, and the score is intelligibility (WER / CER), not speaker similarity.
"""
import argparse
import json
import os
import sys

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()
DATA = paths.DATA
DEFAULT_LANGS = ("en", "zh")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--langs", nargs="+", default=list(DEFAULT_LANGS))
    args = parser.parse_args()
    out_dir = os.path.join(DATA, "ztts2")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    counts = {}
    if os.path.exists(manifest_path):
        counts.update(json.load(open(manifest_path, encoding="utf-8")))
    for lang in args.langs:
        remote = f"clean/{lang}-00000-of-00001.parquet"
        local = hf_hub_download("hf-audio/ztts2_eval_mini", remote, repo_type="dataset")
        table = pq.read_table(local, columns=["id", "text", "prompt_text"])
        path = os.path.join(out_dir, f"clean_{lang}.jsonl")
        rows = table.to_pylist()
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                text = str(row["text"] or "").strip()
                if not text:
                    continue
                handle.write(json.dumps({
                    "qid": f"clean_{lang}:{row['id']}",
                    "text": text,
                    "lang": lang,
                    "prompt_text": str(row.get("prompt_text") or ""),
                }, ensure_ascii=False) + "\n")
        counts[f"clean_{lang}"] = sum(1 for line in open(path, encoding="utf-8") if line.strip())
        print(f"wrote {path} {counts[f'clean_{lang}']}", flush=True)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(counts, handle)
    print("PREPARE_TTS_DONE", {lang: counts.get(f"clean_{lang}") for lang in args.langs}, flush=True)


if __name__ == "__main__":
    main()
