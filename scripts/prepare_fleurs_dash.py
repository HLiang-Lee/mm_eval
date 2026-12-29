"""Materialize dashboard FLEURS ASR, 32-way LID, and expanded S2TT.

Does not overwrite fleurs_slu/full.jsonl or the four historical S2TT files.
Audio longer than 45 seconds is skipped for ASR and S2TT, matching the
existing S2TT slice. LID keeps long audio, matching fleurs_slu/full.
"""
import io
import json
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fleurs_dash
import paths

paths.apply_runtime_env()
DATA = paths.DATA
MAX_SECONDS = 45


def write_jsonl(task, config, rows):
    folder = os.path.join(DATA, task)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{config}.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"READY {task}/{config} {len(rows)}", flush=True)
    return path


def save_wave(path, array, sampling_rate):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, array, sampling_rate)


def existing_wave(config, sample_id):
    candidates = [
        os.path.join(DATA, "fleurs_slu", "audio", config, f"{sample_id}.wav"),
        os.path.join(DATA, "fleurs_asr", "audio", config, f"{sample_id}.wav"),
        os.path.join(DATA, "fleurs_s2tt", "audio", config, f"{sample_id}.wav"),
    ]
    for path in candidates:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
    return ""


def materialize_wave(row, config, sample_id):
    found = existing_wave(config, sample_id)
    if found:
        return found
    path = os.path.join(DATA, "fleurs_asr", "audio", config, f"{sample_id}.wav")
    payload = row["audio"]
    raw = payload.get("bytes") if isinstance(payload, dict) else None
    if raw:
        wave, rate = sf.read(io.BytesIO(raw), dtype="float32")
    elif isinstance(payload, dict) and payload.get("path") and os.path.exists(payload["path"]):
        wave, rate = sf.read(payload["path"], dtype="float32")
    elif isinstance(payload, dict) and payload.get("array") is not None:
        wave, rate = payload["array"], payload["sampling_rate"]
    else:
        raise RuntimeError(f"no audio for {config}:{sample_id}")
    save_wave(path, wave, rate)
    return path


def duration_seconds(row, path):
    samples = row.get("num_samples")
    rate = None
    audio = row.get("audio")
    if isinstance(audio, dict):
        rate = audio.get("sampling_rate")
    if samples and rate:
        return float(samples) / float(rate)
    info = sf.info(path)
    return float(info.frames) / float(info.samplerate)


def local_test_parquet(config):
    roots = [
        os.path.join(os.environ.get("HF_HOME", ""), "hub", "datasets--google--fleurs"),
        os.path.join(DATA, "hf", "fleurs"),
    ]
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, names in os.walk(root):
            if os.path.basename(dirpath) != config:
                continue
            for name in names:
                if name.startswith("test") and name.endswith(".parquet"):
                    return os.path.join(dirpath, name)
    return ""


def download_test_parquet(config):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "google/fleurs",
        f"parquet-data/{config}/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    print(f"GET test {config}", flush=True)
    return path


def load_frames():
    from datasets import Audio, load_dataset

    frames = {}
    for config, _iso, _en, _zh, _aliases in fleurs_dash.LANGS:
        path = local_test_parquet(config)
        if not path:
            path = download_test_parquet(config)
        frame = load_dataset("parquet", data_files={"test": path}, split="test")
        frame = frame.cast_column("audio", Audio(decode=False))
        frames[config] = frame
        print(f"LOAD {config} {len(frame)}", flush=True)
    return frames


def prepare_asr(frames):
    dash = []
    counts = {}
    for config, iso, english, chinese, _aliases in fleurs_dash.LANGS:
        rows = []
        skipped = 0
        frame = frames[config]
        for row_index in range(len(frame)):
            row = frame[row_index]
            sample_id = str(row.get("id", row_index))
            gold = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
            if not gold:
                skipped += 1
                continue
            try:
                path = materialize_wave(row, config, sample_id)
                seconds = duration_seconds(row, path)
            except Exception as exc:
                skipped += 1
                print(f"SKIP asr {config} {sample_id} {type(exc).__name__}", flush=True)
                continue
            if seconds > MAX_SECONDS:
                skipped += 1
                continue
            item = {
                "qid": f"asr:{config}:{sample_id}",
                "gold": gold,
                "prompt": "Transcribe the speech in the original language. Output the transcription only.",
                "audio": path,
                "max_new": 256,
                "task": "fleurs_asr",
                "config": iso,
                "language": chinese,
                "language_en": english,
                "fleurs_config": config,
            }
            rows.append(item)
            dash.append(item)
        write_jsonl("fleurs_asr", iso, rows)
        counts[iso] = {"n": len(rows), "skipped": skipped}
        print(f"ASR {config} {len(rows)} skipped {skipped}", flush=True)
    write_jsonl("fleurs_asr", "dash", dash)
    return counts


def prepare_lid(frames):
    names = ", ".join(english for _c, _i, english, _z, _a in fleurs_dash.LANGS)
    prompt = (
        "Which language is spoken in the audio? "
        "Reply with the English language name only. "
        f"Choose one of: {names}."
    )
    rows = []
    skipped = 0
    for config, iso, english, chinese, _aliases in fleurs_dash.LANGS:
        frame = frames[config]
        kept = 0
        for row_index in range(len(frame)):
            row = frame[row_index]
            sample_id = str(row.get("id", row_index))
            try:
                path = materialize_wave(row, config, sample_id)
            except Exception as exc:
                skipped += 1
                print(f"SKIP lid {config} {sample_id} {type(exc).__name__}", flush=True)
                continue
            rows.append({
                "qid": f"lid:{config}:{sample_id}",
                "gold": english,
                "prompt": prompt,
                "audio": path,
                "max_new": 32,
                "task": "fleurs_slu",
                "config": "dash",
                "allow_long": True,
                "language": chinese,
                "language_en": english,
                "iso": iso,
                "fleurs_config": config,
            })
            kept += 1
        print(f"LID {config} {kept}", flush=True)
    print(f"LID skipped {skipped}", flush=True)
    write_jsonl("fleurs_slu", "dash", rows)
    return len(rows)


def index_by_id(frame):
    found = {}
    for row_index in range(len(frame)):
        row = frame[row_index]
        found[int(row["id"])] = row
    return found


def prepare_s2tt(frames):
    indexed = {config: index_by_id(frame) for config, frame in frames.items()}
    groups = {"dash_xx_en": [], "dash_en_xx": [], "dash_xx_zh": []}
    per_dir = {}
    for src_config, src_iso, _src_en, _src_zh, _src_alias in fleurs_dash.LANGS:
        for tgt_config, tgt_iso, tgt_en, tgt_zh, _tgt_alias in fleurs_dash.LANGS:
            if src_iso == tgt_iso:
                continue
            if tgt_iso not in ("en", "zh") and src_iso != "en":
                continue
            if src_iso == "en" and tgt_iso == "en":
                continue
            direction = f"{src_iso}_{tgt_iso}"
            rows = []
            skipped = 0
            shared = sorted(set(indexed[src_config]) & set(indexed[tgt_config]))
            for sentence_id in shared:
                src = indexed[src_config][sentence_id]
                gold = str(indexed[tgt_config][sentence_id].get("raw_transcription") or "").strip()
                source_text = str(src.get("raw_transcription") or "").strip()
                if not gold:
                    skipped += 1
                    continue
                try:
                    path = materialize_wave(src, src_config, str(sentence_id))
                    seconds = duration_seconds(src, path)
                except Exception as exc:
                    skipped += 1
                    print(f"SKIP s2tt {direction} {sentence_id} {type(exc).__name__}", flush=True)
                    continue
                if seconds > MAX_SECONDS:
                    skipped += 1
                    continue
                prompt = f"Translate the speech into {tgt_en}. Output the translation only."
                if tgt_iso == "zh":
                    prompt = "把这段语音翻译成中文，只输出译文。"
                item = {
                    "qid": f"{direction}:{sentence_id}",
                    "gold": gold,
                    "source": source_text,
                    "prompt": prompt,
                    "audio": path,
                    "max_new": 256,
                    "task": "fleurs_s2tt",
                    "config": direction,
                    "src_lang": src_iso,
                    "tgt_lang": tgt_iso,
                    "language": tgt_zh,
                }
                rows.append(item)
            write_jsonl("fleurs_s2tt", f"dash_{direction}", rows)
            per_dir[direction] = {"n": len(rows), "skipped": skipped}
            if tgt_iso == "en" and src_iso != "en":
                groups["dash_xx_en"].extend(rows)
            if src_iso == "en" and tgt_iso != "en":
                groups["dash_en_xx"].extend(rows)
            if tgt_iso == "zh" and src_iso != "zh":
                groups["dash_xx_zh"].extend(rows)
            print(f"S2TT {direction} {len(rows)} skipped {skipped}", flush=True)
    for name, rows in groups.items():
        write_jsonl("fleurs_s2tt", name, rows)
    return per_dir, {name: len(rows) for name, rows in groups.items()}


def main():
    os.makedirs(DATA, exist_ok=True)
    frames = load_frames()
    asr = prepare_asr(frames)
    lid_n = prepare_lid(frames)
    per_dir, groups = prepare_s2tt(frames)
    summary = {
        "asr": asr,
        "lid_dash": lid_n,
        "s2tt": per_dir,
        "s2tt_groups": groups,
        "missing": list(fleurs_dash.MISSING),
    }
    out = os.path.join(DATA, "fleurs_dash_summary.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("PREPARE_FLEURS_DASH_DONE", out, flush=True)


if __name__ == "__main__":
    main()
