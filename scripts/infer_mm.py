"""Image / audio inference. One process, one GPU, one task config.

Items live in $MM_EVAL_DATA/{task}/{config}.jsonl.
Each row has qid, gold, prompt, task, config, and optional image / audio paths.
Decision tasks store the extracted option letter and a hit flag. Translation tasks
store the raw prediction; chrF is computed later.
"""
import argparse
import importlib.util
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fleurs_dash
import paths
from extract_choice import extract_choice

paths.apply_runtime_env()
DATA = paths.DATA
DECISION = {"exams_v", "fleurs_slu", "mmau_pro"}
MAX_AUDIO_SECONDS = 45
NON_ALNUM = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")


def text_module():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "infer_text.py")
    spec = importlib.util.spec_from_file_location("infer_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def done_ids(path):
    found = set()
    if not os.path.exists(path):
        return found
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                found.add(json.loads(line)["qid"])
    return found


def load_image(path):
    from PIL import Image

    return Image.open(path).convert("RGB")


def load_wave(path):
    import librosa

    wave, _ = librosa.load(path, sr=16000, mono=True)
    return wave


def move_inputs(inputs, model):
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    moved = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            value = value.to(device)
            if value.is_floating_point():
                value = value.to(dtype)
        moved[key] = value
    return moved


def decode_new(processor, sequences, prompt_width):
    if hasattr(sequences, "sequences"):
        sequences = sequences.sequences
    if sequences.dim() == 1:
        sequences = sequences.unsqueeze(0)
    piece = sequences[0, prompt_width:]
    if hasattr(processor, "decode"):
        return processor.decode(piece, skip_special_tokens=True).strip()
    return processor.tokenizer.decode(piece, skip_special_tokens=True).strip()


def normalize_lang(text):
    return NON_ALNUM.sub("", (text or "").strip().lower())


def lid_hit(prediction, gold):
    pred = normalize_lang(prediction)
    gold_norm = normalize_lang(gold)
    if not pred:
        return 0
    if pred == gold_norm or gold_norm in pred or pred in gold_norm:
        return 1
    for _config, _iso, english, chinese, aliases in fleurs_dash.LANGS:
        names = {normalize_lang(english), normalize_lang(chinese)}
        names.update(normalize_lang(alias) for alias in aliases)
        if gold_norm in names or normalize_lang(gold) in names:
            return int(any(name and name in pred for name in names if len(name) >= 2))
    return 0


def concat_waves(waves):
    import numpy as np

    if len(waves) == 1:
        return waves[0]
    gap = np.zeros(int(0.4 * 16000), dtype=np.float32)
    parts = []
    for index, wave in enumerate(waves):
        if index:
            parts.append(gap)
        parts.append(np.asarray(wave, dtype=np.float32))
    return np.concatenate(parts)


def generate(model, processor, family, prompt, image, waves, image_path, audio_paths, max_new):
    if family == "qwen2.5-omni":
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        for wave in waves:
            content.append({"type": "audio", "audio": wave})
        content.append({"type": "text", "text": prompt})
        conversation = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = processor(
            text=text,
            audio=waves or None,
            images=[image] if image is not None else None,
            videos=None,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        inputs = move_inputs(inputs, model)
        text_ids = model.generate(
            **inputs,
            use_audio_in_video=False,
            generation_mode="text",
            thinker_max_new_tokens=max_new,
            do_sample=False,
        )
        decoded = processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        if "assistant\n" in decoded:
            decoded = decoded.split("assistant\n", 1)[1]
        return decoded.strip()
    if type(model).__name__.startswith("Lfm"):
        content = []
        if image_path:
            content.append({"type": "image", "image": image_path})
        for audio_path in audio_paths:
            content.append({"type": "audio", "audio": audio_path})
        content.append({"type": "text", "text": prompt})
        conversation = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = move_inputs(inputs, model)
        outputs = model.generate(**inputs, max_new_tokens=max_new, generation_mode="text", do_sample=False)
        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
        start = inputs["input_ids"].shape[1]
        end = outputs.sequence_lengths[0] if hasattr(outputs, "sequence_lengths") else sequences.shape[-1]
        return processor.decode(sequences[0, start:end], skip_special_tokens=True).strip()
    if type(model).__name__.startswith("MiniCPM"):
        content = []
        if image is not None:
            content.append(image)
        for wave in waves:
            content.append(wave)
        content.append(prompt)
        tokenizer = getattr(processor, "tokenizer", processor)
        answer = model.chat(
            msgs=[{"role": "user", "content": content}],
            tokenizer=tokenizer,
            processor=processor,
            max_new_tokens=max_new,
            do_sample=False,
            num_beams=1,
            enable_thinking=False,
            omni_mode=bool(waves),
        )
        return str(answer).strip()
    if type(processor).__name__.startswith("Kanana"):
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        for wave in waves:
            content.append({"type": "audio", "audio": wave})
        content.append({"type": "text", "text": prompt})
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = processor(
            text=text,
            images=[image] if image is not None else None,
            audio=waves or None,
            sampling_rate=16000,
            return_tensors="pt",
        )
        inputs = move_inputs(inputs, model)
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        return decode_new(processor, out, inputs["input_ids"].shape[-1])
    inputs = processor(
        text=prompt,
        images=image,
        audio=concat_waves(waves) if waves else None,
        return_tensors="pt",
        enable_thinking=False,
    )
    inputs = move_inputs(inputs, model)
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return decode_new(processor, out, inputs["input_ids"].shape[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--nshards", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--items", default="")
    args = parser.parse_args()
    source = args.items or os.path.join(DATA, args.task, f"{args.config}.jsonl")
    rows = load_rows(source)
    finished = done_ids(args.out)
    pending = []
    for index, row in enumerate(rows):
        if index % args.nshards != args.shard:
            continue
        if row["qid"] in finished:
            continue
        pending.append(row)
    if args.limit:
        pending = pending[: args.limit]
    print(f"PENDING {len(pending)}", flush=True)
    if not pending:
        print("SHARD_DONE", args.shard, flush=True)
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    module = text_module()
    model, processor = module.load_qwen(args.model) if args.family == "qwen2.5-omni" else module.load_generic(args.model)
    model.eval()
    decision = args.task in DECISION
    with open(args.out, "a", encoding="utf-8") as handle:
        for item in pending:
            record = {key: item[key] for key in ("qid", "gold", "task", "config") if key in item}
            record.setdefault("task", args.task)
            record.setdefault("config", args.config)
            try:
                image = load_image(item["image"]) if item.get("image") else None
                raw_audio = item.get("audio")
                audio_paths = raw_audio if isinstance(raw_audio, list) else ([raw_audio] if raw_audio else [])
                waves = [load_wave(path) for path in audio_paths]
                if not item.get("allow_long"):
                    for wave in waves:
                        if len(wave) > MAX_AUDIO_SECONDS * 16000:
                            raise RuntimeError(f"audio longer than {MAX_AUDIO_SECONDS}s")
                with torch.inference_mode():
                    pred = generate(
                        model,
                        processor,
                        args.family,
                        item["prompt"],
                        image,
                        waves,
                        item.get("image") or "",
                        audio_paths,
                        int(item.get("max_new", 128)),
                    )
                record["prediction"] = pred
                if item.get("language"):
                    record["language"] = item["language"]
                if item.get("source"):
                    record["source"] = item["source"]
                if args.task == "fleurs_slu" and args.config == "dash":
                    record["hit"] = lid_hit(pred, item["gold"])
                elif decision:
                    record["pred_letter"] = extract_choice(pred)
                    record["hit"] = int(record["pred_letter"] == str(item["gold"]).strip().upper()[:1])
                record["status"] = "ok"
            except Exception as exc:
                record["prediction"] = ""
                record["status"] = f"error:{type(exc).__name__}:{exc}"
                torch.cuda.empty_cache()
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"ITEM {record['qid']} {record['status']}", flush=True)
    print("SHARD_DONE", args.shard, flush=True)


if __name__ == "__main__":
    main()
