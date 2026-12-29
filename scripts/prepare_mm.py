"""Materialize capped multimodal subsets on local disk.

Image benches use a real slice of the official set. Speech benches are capped
because the full audio releases are too large to finish on the free GPUs before
noon. Counts are written to manifest.json, which the scheduler treats as the
denominator.
"""
import json
import os
import random
import sys
import traceback

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()
DATA = paths.DATA
MANIFEST = os.path.join(DATA, "manifest.json")

FLEURS = [
    ("en_us", "English"),
    ("cmn_hans_cn", "Chinese"),
    ("de_de", "German"),
    ("fr_fr", "French"),
    ("ja_jp", "Japanese"),
    ("es_419", "Spanish"),
    ("ar_eg", "Arabic"),
    ("ru_ru", "Russian"),
]
FLEURS_PER_LANG = 80
COVOST = [
    ("en_zh-CN", "Chinese"),
    ("en_de", "German"),
    ("de_en", "English"),
    ("zh-CN_en", "English"),
]
COVOST_PER_PAIR = 200
EXAMS_N = 600
MMTIT_ZH_N = 400
MMAU_N = 250
SEA_N = 250


def load_manifest():
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def save_manifest(manifest):
    os.makedirs(DATA, exist_ok=True)
    temporary = MANIFEST + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, MANIFEST)


def write_rows(task, config, rows):
    folder = os.path.join(DATA, task)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{config}.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = load_manifest()
    manifest[f"{task}/{config}"] = len(rows)
    save_manifest(manifest)
    print(f"WROTE {task}/{config} {len(rows)}", flush=True)


def save_wave(path, array, sampling_rate):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, array, sampling_rate)


def prepare_exams():
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    folder = snapshot_download(
        "MBZUAI/EXAMS-V",
        repo_type="dataset",
        allow_patterns=["data/test-*"],
        local_dir=os.path.join(DATA, "hf", "EXAMS-V"),
    )
    files = []
    for root, _, names in os.walk(folder):
        for name in names:
            if name.endswith(".parquet") and "/test" in (root + "/" + name).replace("\\", "/"):
                files.append(os.path.join(root, name))
    files.sort()
    if not files:
        raise RuntimeError(f"no EXAMS-V test parquet under {folder}")
    frame = load_dataset("parquet", data_files={"test": files}, split="test")
    buckets = {}
    for index, language in enumerate(frame["language"]):
        buckets.setdefault(language, []).append(index)
    rng = random.Random(0)
    for indexes in buckets.values():
        rng.shuffle(indexes)
    order = []
    while len(order) < EXAMS_N and any(buckets.values()):
        for language in sorted(buckets):
            if buckets[language]:
                order.append(buckets[language].pop())
            if len(order) >= EXAMS_N:
                break
    image_dir = os.path.join(DATA, "exams_v", "images")
    os.makedirs(image_dir, exist_ok=True)
    rows = []
    for index in order:
        row = frame[int(index)]
        sample_id = str(row["sample_id"])
        image_path = os.path.join(image_dir, f"{sample_id}.jpg")
        if not os.path.exists(image_path):
            row["image"].convert("RGB").save(image_path, quality=90)
        gold = str(row["answer_key"]).strip().upper()[:1]
        rows.append({
            "qid": f"test:{sample_id}",
            "gold": gold,
            "prompt": "The image is a multiple-choice exam question. Reply with the option letter only.",
            "image": image_path,
            "max_new": 32,
            "task": "exams_v",
            "config": "test",
            "language": row.get("language"),
        })
    write_rows("exams_v", "test", rows)


def prepare_mmtit():
    import zipfile

    from huggingface_hub import snapshot_download

    folder = snapshot_download(
        "VirtualLUO/MMTIT_Bench",
        repo_type="dataset",
        local_dir=os.path.join(DATA, "hf", "MMTIT_Bench"),
    )
    annotation = None
    images_zip = None
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            if name == "annotation.jsonl":
                annotation = path
            elif name == "images.zip":
                images_zip = path
    if annotation is None or images_zip is None:
        raise RuntimeError(f"MMTIT annotation or images.zip missing in {folder}")
    image_dir = os.path.join(DATA, "mmtit", "images")
    if not os.path.isdir(image_dir) or not os.listdir(image_dir):
        os.makedirs(image_dir, exist_ok=True)
        with zipfile.ZipFile(images_zip) as archive:
            archive.extractall(image_dir)
    flat = {}
    for root, _, names in os.walk(image_dir):
        for name in names:
            flat[name] = os.path.join(root, name)
    records = []
    with open(annotation, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    records.sort(key=lambda row: row["image_id"])
    english = []
    chinese = []
    for row in records:
        image_path = flat.get(row["image_id"])
        if image_path is None:
            continue
        base = {
            "image": image_path,
            "max_new": 256,
            "task": "mmtit",
        }
        english.append({
            **base,
            "qid": f"other2en:{row['image_id']}",
            "gold": row["translation_en"],
            "prompt": "Translate all visible text in the image into English. Output the translation only.",
            "config": "other2en",
        })
        chinese.append({
            **base,
            "qid": f"other2zh:{row['image_id']}",
            "gold": row["translation_zh"],
            "prompt": "把图片中的全部可见文字翻译成中文，只输出译文。",
            "config": "other2zh",
        })
    write_rows("mmtit", "other2en", english)
    write_rows("mmtit", "other2zh", chinese[:MMTIT_ZH_N])


def prepare_fleurs():
    from datasets import load_dataset

    letters = "ABCDEFGH"
    options = "\n".join(f"{letters[index]}. {name}" for index, (_, name) in enumerate(FLEURS))
    prompt = (
        "Which language is spoken in the audio? Reply with the option letter only.\n\n" + options
    )
    rows = []
    for index, (config, name) in enumerate(FLEURS):
        frame = load_dataset("google/fleurs", config, split="test")
        take = min(FLEURS_PER_LANG, len(frame))
        audio_dir = os.path.join(DATA, "fleurs_slu", "audio", config)
        for row_index in range(take):
            row = frame[row_index]
            audio = row["audio"]
            sample_id = str(row.get("id", row_index))
            path = os.path.join(audio_dir, f"{sample_id}.wav")
            if not os.path.exists(path):
                save_wave(path, audio["array"], audio["sampling_rate"])
            rows.append({
                "qid": f"{config}:{sample_id}",
                "gold": letters[index],
                "prompt": prompt,
                "audio": path,
                "max_new": 32,
                "task": "fleurs_slu",
                "config": "mix",
                "language": name,
            })
        print(f"FLEURS {config} {take}", flush=True)
    write_rows("fleurs_slu", "mix", rows)


FLEURS_S2TT = [
    ("en_zh", "en_us", "cmn_hans_cn", "Chinese"),
    ("en_de", "en_us", "de_de", "German"),
    ("de_en", "de_de", "en_us", "English"),
    ("zh_en", "cmn_hans_cn", "en_us", "English"),
]


def prepare_fleurs_s2tt():
    """Speech-to-text translation on the FLEURS test sentences shared by both languages."""
    from datasets import load_dataset

    frames = {}
    for _config, source, target, _name in FLEURS_S2TT:
        for lang in (source, target):
            if lang not in frames:
                frames[lang] = load_dataset("google/fleurs", lang, split="test")
    by_id = {
        lang: {int(row["id"]): row for row in frame}
        for lang, frame in frames.items()
    }
    for config, source, target, name in FLEURS_S2TT:
        rows = []
        skipped = 0
        for sentence_id in sorted(set(by_id[source]) & set(by_id[target])):
            src = by_id[source][sentence_id]
            gold = str(by_id[target][sentence_id].get("raw_transcription") or "").strip()
            if not gold:
                skipped += 1
                continue
            audio = src["audio"]
            samples = int(src.get("num_samples") or len(audio["array"]))
            rate = int(audio["sampling_rate"])
            if samples > 45 * rate:
                skipped += 1
                continue
            path = os.path.join(DATA, "fleurs_s2tt", "audio", source, f"{sentence_id}.wav")
            if not os.path.exists(path):
                origin = src.get("path") or ""
                if origin and os.path.exists(origin):
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    os.symlink(origin, path)
                else:
                    save_wave(path, audio["array"], rate)
            rows.append({
                "qid": f"{config}:{sentence_id}",
                "gold": gold,
                "prompt": f"Translate the speech into {name}. Output the translation only.",
                "audio": path,
                "max_new": 256,
                "task": "fleurs_s2tt",
                "config": config,
            })
        write_rows("fleurs_s2tt", config, rows)
        print(f"FLEURS-S2TT {config} {len(rows)} skipped {skipped}", flush=True)


def prepare_covost():
    from datasets import load_dataset

    for config, target in COVOST:
        try:
            frame = load_dataset("facebook/covost2", config, split="test", streaming=True)
            audio_dir = os.path.join(DATA, "covost2", "audio", config)
            rows = []
            for row in frame:
                if len(rows) >= COVOST_PER_PAIR:
                    break
                audio = row["audio"]
                sample_id = str(row.get("id", len(rows)))
                path = os.path.join(audio_dir, f"{sample_id}.wav")
                if not os.path.exists(path):
                    save_wave(path, audio["array"], audio["sampling_rate"])
                rows.append({
                    "qid": f"{config}:{sample_id}",
                    "gold": row["translation"],
                    "prompt": f"Translate the speech into {target}. Output the translation only.",
                    "audio": path,
                    "max_new": 256,
                    "task": "covost2",
                    "config": config,
                })
            write_rows("covost2", config, rows)
        except Exception:
            print(f"FAIL covost2/{config}", flush=True)
            traceback.print_exc()


def prepare_mmau():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files("gamma-lab-umd/MMAU-Pro", repo_type="dataset")
    parquet_names = [name for name in files if name.endswith(".parquet")]
    if not parquet_names:
        raise RuntimeError("MMAU-Pro has no parquet")
    parquet_names.sort(key=lambda name: (0 if "test" in name else 1, len(name)))
    local = hf_hub_download("gamma-lab-umd/MMAU-Pro", parquet_names[0], repo_type="dataset")
    table = pq.read_table(local)
    rows = []
    audio_dir = os.path.join(DATA, "mmau_pro", "audio")
    letters = "ABCDEFGHIJ"
    for record in table.to_pylist():
        choices = record.get("choices") or []
        answer = record.get("answer")
        paths = record.get("audio_path") or []
        if not choices or answer is None or len(paths) != 1:
            continue
        if str(record.get("length_type") or "").lower() not in ("short", "very_short", "short-form"):
            continue
        try:
            gold_index = [str(choice) for choice in choices].index(str(answer))
        except ValueError:
            continue
        if gold_index >= len(letters):
            continue
        remote = str(paths[0]).lstrip("./")
        sample_id = str(record.get("id"))
        path = os.path.join(audio_dir, f"{sample_id}.wav")
        if not os.path.exists(path):
            downloaded = hf_hub_download("gamma-lab-umd/MMAU-Pro", remote, repo_type="dataset")
            os.makedirs(audio_dir, exist_ok=True)
            os.symlink(downloaded, path)
        option_lines = "\n".join(f"{letters[index]}. {choice}" for index, choice in enumerate(choices[:10]))
        rows.append({
            "qid": f"mcq:{sample_id}",
            "gold": letters[gold_index],
            "prompt": f"{record.get('question')}\n\nReply with the option letter only.\n{option_lines}",
            "audio": path,
            "max_new": 32,
            "task": "mmau_pro",
            "config": "mcq",
        })
        if len(rows) >= MMAU_N:
            break
    if not rows:
        raise RuntimeError("MMAU-Pro short multiple-choice subset is empty")
    write_rows("mmau_pro", "mcq", rows)


def prepare_sea():
    from datasets import load_dataset

    frame = load_dataset("MERaLiON/sea_audiobench_datasets_ASR", "asr_fleurs_zh_30", split="train")
    audio_dir = os.path.join(DATA, "sea_speech", "audio")
    rows = []
    take = min(SEA_N, len(frame))
    for index in range(take):
        row = frame[index]
        audio = row["context"] if "context" in row else row["audio"]
        path = os.path.join(audio_dir, f"{index:05d}.wav")
        if not os.path.exists(path):
            save_wave(path, audio["array"], audio["sampling_rate"])
        instruction = row.get("instruction") or "Transcribe the speech."
        rows.append({
            "qid": f"asr_zh:{index}",
            "gold": row.get("answer") or row.get("text") or "",
            "prompt": instruction,
            "audio": path,
            "max_new": 256,
            "task": "sea_speech",
            "config": "asr_zh",
        })
    write_rows("sea_speech", "asr_zh", rows)


STEPS = [
    ("exams_v", prepare_exams),
    ("mmtit", prepare_mmtit),
    ("fleurs_slu", prepare_fleurs),
    ("covost2", prepare_covost),
    ("mmau_pro", prepare_mmau),
    ("sea_speech", prepare_sea),
]


def main():
    os.makedirs(DATA, exist_ok=True)
    for name, function in STEPS:
        print(f"START {name}", flush=True)
        try:
            function()
        except Exception:
            print(f"FAIL {name}", flush=True)
            traceback.print_exc()
    print("PREPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
