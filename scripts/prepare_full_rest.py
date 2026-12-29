"""Write the full slices that were previously capped.

Does not touch the old subset jsonl. New configs are full / other2zh_full / asr_zh_full.
"""
import json
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()
DATA = paths.DATA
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


def write_jsonl(task, config, rows):
    folder = os.path.join(DATA, task)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{config}.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"READY {task} {config} {len(rows)}", flush=True)


def save_wave(path, array, sampling_rate):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, array, sampling_rate)


def prepare_mmtit_zh():
    image_dir = os.path.join(DATA, "mmtit", "images")
    flat = {}
    for root, _, names in os.walk(image_dir):
        for name in names:
            flat[name] = os.path.join(root, name)
    annotation = None
    for root, _, names in os.walk(os.path.join(DATA, "hf", "MMTIT_Bench")):
        for name in names:
            if name == "annotation.jsonl":
                annotation = os.path.join(root, name)
    rows = []
    with open(annotation, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            image_path = flat.get(record["image_id"])
            if image_path is None:
                continue
            rows.append({
                "qid": f"other2zh_full:{record['image_id']}",
                "gold": record["translation_zh"],
                "prompt": "把图片中的全部可见文字翻译成中文，只输出译文。",
                "image": image_path,
                "max_new": 256,
                "task": "mmtit",
                "config": "other2zh_full",
            })
    rows.sort(key=lambda row: row["qid"])
    write_jsonl("mmtit", "other2zh_full", rows)


def prepare_exams():
    import glob

    from datasets import load_dataset

    files = sorted(glob.glob(os.path.join(DATA, "hf", "EXAMS-V", "data", "test-*.parquet")))
    frame = load_dataset("parquet", data_files={"test": files}, split="test")
    image_dir = os.path.join(DATA, "exams_v", "images")
    os.makedirs(image_dir, exist_ok=True)
    rows = []
    for index in range(len(frame)):
        row = frame[int(index)]
        sample_id = str(row["sample_id"])
        image_path = os.path.join(image_dir, f"{sample_id}.jpg")
        if not os.path.exists(image_path):
            row["image"].convert("RGB").save(image_path, quality=90)
        rows.append({
            "qid": f"full:{sample_id}",
            "gold": str(row["answer_key"]).strip().upper()[:1],
            "prompt": "The image is a multiple-choice exam question. Reply with the option letter only.",
            "image": image_path,
            "max_new": 32,
            "task": "exams_v",
            "config": "full",
        })
        if (index + 1) % 500 == 0:
            print(f"exams {index + 1}", flush=True)
    write_jsonl("exams_v", "full", rows)


def prepare_fleurs():
    import io

    from datasets import Audio, load_dataset

    letters = "ABCDEFGH"
    options = "\n".join(f"{letters[index]}. {name}" for index, (_, name) in enumerate(FLEURS))
    prompt = "Which language is spoken in the audio? Reply with the option letter only.\n\n" + options
    rows = []
    skipped = 0
    for index, (config, name) in enumerate(FLEURS):
        frame = load_dataset("google/fleurs", config, split="test")
        frame = frame.cast_column("audio", Audio(decode=False))
        audio_dir = os.path.join(DATA, "fleurs_slu", "audio", config)
        kept = 0
        for row_index in range(len(frame)):
            row = frame[row_index]
            sample_id = str(row.get("id", row_index))
            path = os.path.join(audio_dir, f"{sample_id}.wav")
            if not os.path.exists(path):
                payload = row["audio"]
                raw = payload.get("bytes") if isinstance(payload, dict) else None
                try:
                    if raw:
                        wave, rate = sf.read(io.BytesIO(raw), dtype="float32")
                    else:
                        wave, rate = sf.read(payload["path"], dtype="float32")
                    save_wave(path, wave, rate)
                except Exception as exc:
                    skipped += 1
                    print(f"SKIP fleurs {config} {sample_id} {type(exc).__name__}", flush=True)
                    continue
            rows.append({
                "qid": f"full:{config}:{sample_id}",
                "gold": letters[index],
                "prompt": prompt,
                "audio": path,
                "max_new": 32,
                "task": "fleurs_slu",
                "config": "full",
                "allow_long": True,
                "language": name,
            })
            kept += 1
        print(f"fleurs {config} {kept}", flush=True)
    print(f"fleurs skipped {skipped}", flush=True)
    write_jsonl("fleurs_slu", "full", rows)


def prepare_sea():
    from datasets import load_dataset

    frame = load_dataset(
        "MERaLiON/sea_audiobench_datasets_ASR",
        "asr_fleurs_zh_30",
        split="train",
    )
    audio_dir = os.path.join(DATA, "sea_speech", "audio")
    os.makedirs(audio_dir, exist_ok=True)
    rows = []
    for index in range(len(frame)):
        row = frame[index]
        audio = row["context"] if "context" in row else row["audio"]
        path = os.path.join(audio_dir, f"{index:05d}.wav")
        if not os.path.exists(path):
            save_wave(path, audio["array"], audio["sampling_rate"])
        rows.append({
            "qid": f"asr_zh_full:{index}",
            "gold": row.get("answer") or row.get("text") or "",
            "prompt": row.get("instruction") or "Transcribe the speech.",
            "audio": path,
            "max_new": 256,
            "task": "sea_speech",
            "config": "asr_zh_full",
            "allow_long": True,
        })
        if (index + 1) % 200 == 0:
            print(f"sea {index + 1}/{len(frame)}", flush=True)
    write_jsonl("sea_speech", "asr_zh_full", rows)


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("all", "mmtit"):
        prepare_mmtit_zh()
    if step in ("all", "exams"):
        prepare_exams()
    if step in ("all", "sea"):
        prepare_sea()
    if step in ("all", "fleurs"):
        prepare_fleurs()
    print("PREPARE_FULL_DONE", flush=True)


if __name__ == "__main__":
    main()
