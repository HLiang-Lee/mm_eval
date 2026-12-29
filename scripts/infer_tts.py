"""Text-to-speech intelligibility. One process, one GPU, one language panel.

The model speaks the target sentence with its own speaker. faster-whisper
then transcribes the waveform. English is word error rate, Chinese is
character error rate. Both are stored as percentages (lower is better).
Failures are written with an error field and left out of the mean.
"""
import argparse
import importlib.util
import json
import os
import re
import sys
import unicodedata

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()
DATA = paths.DATA
ROOT = paths.ROOT
SAMPLE_RATE = 24000
SYSTEM = "You are a speech synthesizer. Your entire reply is the user's sentence and nothing else."


def text_module():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "infer_text.py")
    spec = importlib.util.spec_from_file_location("infer_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def done_ids(path):
    found = set()
    if not os.path.exists(path):
        return found
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                found.add(json.loads(line)["qid"])
    return found


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def model_path(model_id):
    registry = json.load(open(os.path.join(ROOT, "registry.json"), encoding="utf-8"))
    for row in registry["models"]:
        if row["id"] != model_id:
            continue
        path = row.get("local") or os.path.join(ROOT, "models", model_id)
        if os.path.exists(os.path.join(path, "config.json")):
            return path, row["family"]
        break
    extras = {
        "qwen2.5-omni-7b": (
            "/root/data-fs/hongliangli/omni_bench/models/Qwen2.5-Omni-7B",
            "qwen2.5-omni",
        ),
    }
    if model_id in extras and os.path.exists(os.path.join(extras[model_id][0], "config.json")):
        return extras[model_id]
    raise SystemExit(f"weights missing for {model_id}")


def normalize(text, lang):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    if lang in CHAR_LANGS:
        return [ch for ch in text if not ch.isspace()]
    return text.split()


def edit_distance(left, right):
    if not left:
        return len(right)
    previous = list(range(len(right) + 1))
    for i, token in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (token != other)))
        previous = current
    return previous[-1]


def error_rate(reference, hypothesis, lang):
    ref = normalize(reference, lang)
    hyp = normalize(hypothesis, lang)
    if not ref:
        return None
    return 100.0 * edit_distance(ref, hyp) / len(ref)


def speak_qwen(model, processor, text):
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": text}]},
    ]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    inputs = processor(
        text=prompt, audio=None, images=None, videos=None,
        return_tensors="pt", padding=True, use_audio_in_video=False,
    )
    inputs = inputs.to(model.device).to(model.dtype)
    n_tok = len(processor.tokenizer(text, add_special_tokens=False)["input_ids"])
    output = model.generate(
        **inputs,
        use_audio_in_video=False,
        speaker="Chelsie",
        generation_mode="audio",
        thinker_max_new_tokens=n_tok + 16,
        thinker_do_sample=False,
        talker_do_sample=True,
        talker_max_new_tokens=min(1024, max(128, n_tok * 20)),
    )
    if not isinstance(output, tuple) or len(output) != 2:
        raise RuntimeError(f"expected text and audio, got {type(output).__name__}")
    text_ids, audio = output
    decoded = processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    if "assistant\n" in decoded:
        decoded = decoded.split("assistant\n", 1)[1]
    wave = audio[0] if isinstance(audio, (list, tuple)) else audio
    wave = wave.detach().float().cpu().numpy().reshape(-1)
    return wave, decoded.strip()


def move_to_model(batch, model):
    moved = {}
    for key, value in batch.items():
        if not torch.is_tensor(value):
            moved[key] = value
            continue
        value = value.to(model.device)
        if value.is_floating_point():
            value = value.to(dtype=model.dtype)
        moved[key] = value
    return moved


LFM_LANGUAGE = {
    "en": "American English",
    "zh": "Chinese",
    "de": "German",
    "ja": "Japanese",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "ko": "Korean",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ar": "Arabic",
    "da": "Danish",
    "el": "Greek",
    "fi": "Finnish",
    "he": "Hebrew",
    "pl": "Polish",
    "sv": "Swedish",
    "tr": "Turkish",
}
CHAR_LANGS = {"zh", "ja", "ko", "th"}


def speak_edgein(runtime, text):
    chunks = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in runtime.speak(text)]
    if not chunks:
        raise RuntimeError("empty audio")
    return np.concatenate(chunks), text


def speak_lfm(model, processor, codec, text, lang):
    language = LFM_LANGUAGE.get(lang, lang)
    conversation = [
        {"role": "system", "content": f"Perform TTS in {language} using a female voice."},
        {"role": "user", "content": text},
    ]
    inputs = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    inputs = move_to_model(inputs, model)
    n_tok = len(processor.tokenizer(text, add_special_tokens=False)["input_ids"])
    outputs = model.generate(
        **inputs,
        max_new_tokens=min(1024, max(256, n_tok * 8)),
        generation_mode="audio",
        audio_temperature=0.4,
        audio_repetition_penalty=1.2,
    )
    length = int(outputs.audio_lengths[0])
    if length <= 0:
        raise RuntimeError("empty audio")
    waveform = codec.decode(outputs.audio_codes[:1, :, :length]).audio_values[0]
    wave = waveform.detach().float().cpu().numpy().reshape(-1)
    spoken = ""
    if hasattr(outputs, "sequences"):
        start = inputs["input_ids"].shape[1]
        end = int(outputs.sequence_lengths[0]) if hasattr(outputs, "sequence_lengths") else outputs.sequences.shape[-1]
        spoken = processor.decode(outputs.sequences[0, start:end], skip_special_tokens=True).strip()
    return wave, spoken


def transcribe(asr, wav_path, lang):
    # faster-whisper uses tl for Filipino; the eval files store fil.
    whisper_lang = "tl" if lang == "fil" else lang
    segments, _info = asr.transcribe(wav_path, language=whisper_lang, vad_filter=True)
    return "".join(segment.text for segment in segments).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    items_path = os.path.join(DATA, "ztts2", f"{args.config}.jsonl")
    rows = load_rows(items_path)
    pending = [row for row in rows if row["qid"] not in done_ids(args.out)]
    if args.limit:
        pending = pending[: args.limit]
    print(f"pending {len(pending)} of {len(rows)}", flush=True)
    if not pending:
        return
    path, _family = model_path(args.model)
    module = text_module()
    codec = None
    runtime = None
    if args.model.startswith("qwen2.5-omni"):
        model, processor = module.load_qwen(path)
    elif args.model.startswith("lfm3"):
        model, processor = module.load_generic(path)
        model.eval()
        codec = processor.audio_tokenizer.to(device=model.device).eval()
    elif args.model == "edgein-omni-2b":
        src = os.environ.get("EDGEIN_SRC", "/root/data-tmp/hongliangli/src/EdgeIn-Omni-2B")
        sys.path.insert(0, src)
        from edgeinstant.runtime import load as load_edgein

        runtime = load_edgein(path, device="cuda:0")
        model = processor = None
    else:
        raise SystemExit(f"speech out is not wired for {args.model}")
    from faster_whisper import WhisperModel

    asr = WhisperModel("small", device="cpu", compute_type="int8")
    wav_dir = os.path.join(DATA, "ztts2", "wav", args.model)
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as handle:
        for row in pending:
            record = {"qid": row["qid"], "text": row["text"], "lang": row["lang"], "task": "ztts2", "config": args.config}
            try:
                if args.model.startswith("qwen2.5-omni"):
                    wave, spoken = speak_qwen(model, processor, row["text"])
                elif args.model == "edgein-omni-2b":
                    wave, spoken = speak_edgein(runtime, row["text"])
                else:
                    wave, spoken = speak_lfm(model, processor, codec, row["text"], row["lang"])
                record["spoken_text"] = spoken
                if wave.size == 0 or float(np.max(np.abs(wave))) < 1e-4:
                    raise RuntimeError("empty audio")
                wav_path = os.path.join(wav_dir, row["qid"].replace(":", "_") + ".wav")
                sf.write(wav_path, wave, SAMPLE_RATE)
                hypothesis = transcribe(asr, wav_path, row["lang"])
                rate = error_rate(row["text"], hypothesis, row["lang"])
                record.update({"wav": wav_path, "hyp": hypothesis, "wer": rate})
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}:{exc}"
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(record["qid"], record.get("wer", record.get("error")), flush=True)


if __name__ == "__main__":
    main()
