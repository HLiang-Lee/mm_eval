"""Materialize the full MMAU-Pro closed-set test, not the 250-item short sample.

Open-ended rows with no choices are left out of the letter-accuracy file.
Rows whose answer cannot be mapped to one option are left out and counted.
Audio is extracted once, shortest files first, including multi-clip questions.
"""
import json
import os
import sys
import zipfile

import pyarrow.parquet as pq

LETTERS = "ABCDEFGHIJ"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()
DATA = paths.DATA
HF_HOME = paths.HF_HOME
AUDIO = os.path.join(DATA, "mmau_pro", "audio")


def find_file(names, roots):
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for name in names:
                if name in files:
                    return os.path.join(dirpath, name)
    return ""


PARQUET = find_file(
    ["test.parquet"],
    [
        os.path.join(DATA, "hf", "MMAU-Pro"),
        os.path.join(HF_HOME, "hub", "datasets--gamma-lab-umd--MMAU-Pro"),
    ],
)
ZIP = find_file(
    ["data.zip"],
    [
        os.path.join(DATA, "hf", "MMAU-Pro"),
        os.path.join(HF_HOME, "hub", "datasets--gamma-lab-umd--MMAU-Pro"),
    ],
)


def norm(text):
    return " ".join(str(text).split())


def gold_index(choices, answer):
    raw = [str(choice) for choice in choices]
    answer_text = str(answer)
    if answer_text in raw:
        return raw.index(answer_text)
    normalized = [norm(choice) for choice in raw]
    target = norm(answer_text)
    if target in normalized:
        return normalized.index(target)
    if len(target) == 1 and target in LETTERS and LETTERS.index(target) < len(raw):
        return LETTERS.index(target)
    hits = [
        index
        for index, choice in enumerate(normalized)
        if choice and (target.startswith(choice) or choice.startswith(target))
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def member_name(path, names):
    remote = str(path).lstrip("./")
    if remote in names:
        return remote
    fallback = "data/" + remote.split("/")[-1]
    if fallback in names:
        return fallback
    return None


def main():
    rows = pq.read_table(PARQUET).to_pylist()
    archive = zipfile.ZipFile(ZIP)
    names = set(archive.namelist())
    sizes = {info.filename: info.file_size for info in archive.infolist()}
    os.makedirs(AUDIO, exist_ok=True)
    prepared = []
    skipped = {"open": 0, "unmapped": 0, "missing_audio": 0, "too_many": 0}
    for record in rows:
        choices = list(record.get("choices") or [])
        answer = record.get("answer")
        paths = list(record.get("audio_path") or [])
        if not choices or answer is None:
            skipped["open"] += 1
            continue
        index = gold_index(choices, answer)
        if index is None:
            skipped["unmapped"] += 1
            continue
        if index >= len(LETTERS):
            skipped["too_many"] += 1
            continue
        members = []
        missing = False
        total_size = 0
        for path in paths:
            member = member_name(path, names)
            if member is None:
                missing = True
                break
            members.append(member)
            total_size += sizes.get(member, 0)
        if missing or not members:
            skipped["missing_audio"] += 1
            continue
        sample_id = str(record.get("id"))
        local_paths = []
        for member in members:
            ext = member.rsplit(".", 1)[-1]
            local_paths.append(os.path.join(AUDIO, sample_id + "_" + os.path.basename(member)))
            if ext and not local_paths[-1].endswith("." + ext):
                local_paths[-1] = os.path.join(AUDIO, sample_id + "_" + os.path.basename(member))
        options = "\n".join(
            LETTERS[choice_index] + ". " + str(choice)
            for choice_index, choice in enumerate(choices[:10])
        )
        question = str(record.get("question") or "")
        if len(local_paths) > 1:
            question = f"You will hear {len(local_paths)} audio clips in order.\n" + question
        prepared.append({
            "qid": "full:" + sample_id,
            "gold": LETTERS[index],
            "prompt": question + "\n\nReply with the option letter only.\n" + options,
            "audio": local_paths if len(local_paths) > 1 else local_paths[0],
            "max_new": 32,
            "task": "mmau_pro",
            "config": "full",
            "allow_long": True,
            "_members": members,
            "_paths": local_paths,
            "_size": total_size,
        })
    prepared.sort(key=lambda row: row["_size"])
    needed = {}
    for row in prepared:
        for member, path in zip(row["_members"], row["_paths"]):
            needed.setdefault(member, path)
    extracted = 0
    reused = 0
    for member, path in needed.items():
        if os.path.exists(path) and os.path.getsize(path) > 0:
            reused += 1
    for info in archive.infolist():
        path = needed.get(info.filename)
        if path is None or (os.path.exists(path) and os.path.getsize(path) > 0):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with archive.open(info) as source, open(path, "wb") as target:
            target.write(source.read())
        extracted += 1
        if extracted % 400 == 0:
            print(f"extracted {extracted}", flush=True)
    out = os.path.join(DATA, "mmau_pro", "full.jsonl")
    with open(out, "w", encoding="utf-8") as handle:
        for row in prepared:
            row.pop("_members")
            row.pop("_paths")
            row.pop("_size")
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"PREPARE_DONE closed={len(prepared)} extracted={extracted} reused={reused} "
        f"open={skipped['open']} unmapped={skipped['unmapped']} "
        f"missing={skipped['missing_audio']} too_many={skipped['too_many']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
