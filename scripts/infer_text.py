"""Text decision / translation inference. One process, one GPU."""
import argparse
import json
import os
import sys

import torch
from datasets import load_dataset
from transformers.cache_utils import DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
from extract_choice import extract_choice

paths.apply_runtime_env()

if not hasattr(DynamicCache, "get_usable_length"):
    def _get_usable_length(self, seq_length=None, layer_idx=None):
        return self.get_seq_length(layer_idx)

    DynamicCache.get_usable_length = _get_usable_length

LETTERS = "ABCDEFGHIJ"


def done_ids(path):
    found = set()
    if not os.path.exists(path):
        return found
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                found.add(json.loads(line)["qid"])
    return found


def load_qwen(path):
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    )
    processor = Qwen2_5OmniProcessor.from_pretrained(path)
    return model, processor


def load_generic(path):
    import transformers
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if getattr(config, "_attn_implementation", None) == "flash_attention_2":
        config._attn_implementation = "sdpa"
    auto = getattr(config, "auto_map", None) or {}
    try:
        processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    except Exception:
        processor = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    names = []
    for name in ("AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModel"):
        if name in auto or name == "AutoModelForCausalLM" and "AutoModelForCausalLM" in auto:
            names.append(name)
    if not names:
        names = ["AutoModelForCausalLM", "AutoModel"]
    last = None
    for name in names:
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        for extra in ({}, {"attn_implementation": "sdpa"}, {"attn_implementation": "eager"}):
            try:
                model = cls.from_pretrained(
                    path, config=config, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, **extra
                )
                return model, processor
            except Exception as exc:
                last = exc
                if "meta tensors" in str(exc):
                    model = cls.from_pretrained(
                        path,
                        config=config,
                        dtype=torch.bfloat16,
                        trust_remote_code=True,
                        low_cpu_mem_usage=False,
                    )
                    return model.to("cuda"), processor
                if "Flash" not in str(exc) and "attn" not in str(exc).lower():
                    break
    raise last


def generate(model, processor, prompt, family, max_new):
    if family == "qwen2.5-omni":
        conversation = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, audio=None, images=None, videos=None, return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = inputs.to(model.device).to(model.dtype)
        text_ids = model.generate(**inputs, use_audio_in_video=False, generation_mode="text", thinker_max_new_tokens=max_new, do_sample=False)
        decoded = processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        if "assistant\n" in decoded:
            decoded = decoded.split("assistant\n", 1)[1]
        return decoded.strip()
    if type(model).__name__.startswith("Lfm"):
        conversation = [{"role": "user", "content": prompt}]
        inputs = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=max_new, generation_mode="text", do_sample=False)
        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
        start = inputs["input_ids"].shape[1]
        end = outputs.sequence_lengths[0] if hasattr(outputs, "sequence_lengths") else sequences.shape[-1]
        return processor.decode(sequences[0, start:end], skip_special_tokens=True).strip()
    if type(model).__name__.startswith("MiniCPM"):
        tokenizer = getattr(processor, "tokenizer", processor)
        answer = model.chat(
            msgs=[{"role": "user", "content": prompt}],
            tokenizer=tokenizer,
            processor=processor,
            max_new_tokens=max_new,
            do_sample=False,
            num_beams=1,
            enable_thinking=False,
        )
        return str(answer).strip()
    messages = [{"role": "user", "content": prompt}]
    if hasattr(processor, "apply_chat_template"):
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    else:
        text = prompt
    inputs = processor(text, return_tensors="pt")
    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
        if torch.is_tensor(value)
    }
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    new_tokens = out[0][inputs["input_ids"].shape[-1] :]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


def first_existing(candidates):
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return ""


def mmlu_items(config):
    local = os.path.join(paths.MMLU_DIR, config, "test-00000-of-00001.parquet")
    hub_root = os.path.join(paths.HF_HOME, "hub", "datasets--li-lab--MMLU-ProX", "snapshots")
    hub = ""
    if os.path.isdir(hub_root):
        for snap in os.listdir(hub_root):
            candidate = os.path.join(hub_root, snap, config, "test-00000-of-00001.parquet")
            if os.path.exists(candidate):
                hub = candidate
                break
    downloaded = os.path.join(paths.DATA, "hf", "MMLU-ProX", config, "test-00000-of-00001.parquet")
    chosen = first_existing([local, hub, downloaded])
    if chosen:
        frame = load_dataset("parquet", data_files={"test": chosen}, split="test")
    else:
        frame = load_dataset("li-lab/MMLU-ProX", config, split="test")
    items = []
    for row in frame:
        options = []
        for index in range(10):
            value = row.get(f"option_{index}")
            if value is None or str(value).strip() in ("", "N/A"):
                continue
            options.append(f"{LETTERS[index]}. {value}")
        prompt = (
            "Answer the multiple-choice question. Reply with the option letter only.\n\n"
            f"{row['question']}\n" + "\n".join(options)
        )
        items.append({
            "qid": f"{config}:{row['question_id']}",
            "gold": str(row["answer"]).strip().upper()[:1],
            "prompt": prompt,
            "max_new": 128,
            "task": "mmlu_prox",
            "config": config,
        })
    return items


def wmt_items(config):
    local = os.path.join(paths.WMT_DIR, f"{config}.jsonl")
    if os.path.exists(local):
        rows = []
        with open(local, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        frame = rows
    else:
        frame = load_dataset("google/wmt24pp", config, split="train")
    target = config.split("-", 1)[1]
    items = []
    for row in frame:
        if row.get("is_bad_source"):
            continue
        prompt = f"Translate the following English text into {target}. Output the translation only.\n\n{row['source']}"
        items.append({
            "qid": f"{config}:{row['segment_id']}",
            "gold": row["target"],
            "source": row["source"],
            "prompt": prompt,
            "max_new": 256,
            "task": "wmt24pp",
            "config": config,
        })
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--task", required=True, choices=["mmlu_prox", "wmt24pp"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--nshards", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    items = mmlu_items(args.config) if args.task == "mmlu_prox" else wmt_items(args.config)
    finished = done_ids(args.out)
    pending = []
    for index, item in enumerate(items):
        if index % args.nshards != args.shard:
            continue
        if item["qid"] in finished:
            continue
        pending.append(item)
    if args.limit:
        pending = pending[: args.limit]
    print(f"PENDING {len(pending)}", flush=True)
    model, processor = load_qwen(args.model) if args.family == "qwen2.5-omni" else load_generic(args.model)
    with open(args.out, "a", encoding="utf-8") as handle:
        for item in pending:
            record = {key: item[key] for key in ("qid", "gold", "task", "config", "source") if key in item}
            try:
                pred = generate(model, processor, item["prompt"], args.family, item["max_new"])
                record["prediction"] = pred
                if args.task == "mmlu_prox":
                    record["pred_letter"] = extract_choice(pred)
                    record["hit"] = int(record["pred_letter"] == item["gold"])
                record["status"] = "ok"
            except Exception as exc:
                record["prediction"] = ""
                record["status"] = f"error:{type(exc).__name__}:{exc}"
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"ITEM {record['qid']} {record['status']}", flush=True)
    print("SHARD_DONE", args.shard, flush=True)


if __name__ == "__main__":
    main()
