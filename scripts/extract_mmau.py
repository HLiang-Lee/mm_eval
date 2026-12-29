"""Pull 250 short MMAU-Pro multiple-choice clips out of data.zip.

The current suite scores mmau_pro/full.jsonl. This short sample is kept only
for the older capped run.
"""
import json
import os
import sys
import zipfile

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()

LETTERS = "ABCDEFGHIJ"
DATA = paths.DATA
HF_HOME = paths.HF_HOME
ZIP = os.path.join(DATA, "hf", "MMAU-Pro", "data.zip")
AUDIO = os.path.join(DATA, "mmau_pro", "audio")
LIMIT = 250


def find_parquet():
    roots = [
        os.path.join(DATA, "hf", "MMAU-Pro"),
        os.path.join(HF_HOME, "hub", "datasets--gamma-lab-umd--MMAU-Pro", "snapshots"),
    ]
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            if "test.parquet" in files:
                return os.path.join(dirpath, "test.parquet")
    raise SystemExit("MMAU-Pro test.parquet not found. Run scripts/fetch_data.py first.")


def main():
    rows = pq.read_table(find_parquet()).to_pylist()
    picked = []
    for record in rows:
        choices = record.get("choices") or []
        answer = record.get("answer")
        audio_paths = record.get("audio_path") or []
        if not choices or answer is None or len(audio_paths) != 1:
            continue
        if str(record.get("length_type") or "").lower() != "short":
            continue
        try:
            gold_index = [str(choice) for choice in choices].index(str(answer))
        except ValueError:
            continue
        if gold_index >= len(LETTERS):
            continue
        picked.append((record, gold_index, str(audio_paths[0]).lstrip("./")))
        if len(picked) >= LIMIT:
            break
    archive = zipfile.ZipFile(ZIP)
    names = set(archive.namelist())
    os.makedirs(AUDIO, exist_ok=True)
    written = []
    missing = 0
    for record, gold_index, remote in picked:
        member = remote if remote in names else "data/" + remote.split("/")[-1]
        if member not in names:
            missing += 1
            continue
        sample_id = str(record.get("id"))
        ext = member.rsplit(".", 1)[-1]
        path = os.path.join(AUDIO, sample_id + "." + ext)
        if not os.path.exists(path):
            with archive.open(member) as source, open(path, "wb") as target:
                target.write(source.read())
        choices = list(record["choices"])[:10]
        options = "\n".join(
            LETTERS[index] + ". " + str(choice) for index, choice in enumerate(choices)
        )
        question = str(record.get("question") or "")
        written.append({
            "qid": "mcq:" + sample_id,
            "gold": LETTERS[gold_index],
            "prompt": question + "\n\nReply with the option letter only.\n" + options,
            "audio": path,
            "max_new": 32,
            "task": "mmau_pro",
            "config": "mcq",
        })
    out = os.path.join(DATA, "mmau_pro", "mcq.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for row in written:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest_path = os.path.join(DATA, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    manifest["mmau_pro/mcq"] = len(written)
    temporary = manifest_path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, manifest_path)
    print("wrote", len(written), "missing", missing, flush=True)


if __name__ == "__main__":
    main()
