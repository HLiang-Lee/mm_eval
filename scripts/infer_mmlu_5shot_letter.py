"""MMLU-ProX 5-shot letter-only inference. One process, one GPU.

Same five validation examples as official 5-shot, but the model is asked
to reply with the option letter only. No chain-of-thought.
"""
import argparse
import json
import os
import sys

import torch
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mmlu_prox_official as official
import paths
from extract_choice import extract_choice

paths.apply_runtime_env()

from infer_text import generate, load_generic, load_qwen


def done_ids(path):
    found = set()
    if not os.path.exists(path):
        return found
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                found.add(json.loads(line)["qid"])
    return found


def load_split(lang, split):
    path = official.parquet_path(lang, split)
    if path:
        frame = load_dataset("parquet", data_files={split: path}, split=split)
        return [frame[index] for index in range(len(frame))]
    frame = load_dataset("li-lab/MMLU-ProX", lang, split=split)
    return [frame[index] for index in range(len(frame))]


def fewshot_by_subject(rows):
    grouped = {}
    for row in rows:
        key = official.subject_key(row.get("category"))
        grouped.setdefault(key, [])
        if len(grouped[key]) < 5:
            grouped[key].append(row)
    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--nshards", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    test_rows = load_split(args.config, "test")
    shots = fewshot_by_subject(load_split(args.config, "validation"))
    finished = done_ids(args.out)
    pending = []
    for index, row in enumerate(test_rows):
        if index % args.nshards != args.shard:
            continue
        qid = f"{args.config}:{row['question_id']}"
        if qid in finished:
            continue
        pending.append(row)
    if args.limit:
        pending = pending[: args.limit]
    print(f"PENDING {len(pending)}", flush=True)
    if not pending:
        print("SHARD_DONE", args.shard, flush=True)
        return
    model, processor = load_qwen(args.model) if args.family == "qwen2.5-omni" else load_generic(args.model)
    with open(args.out, "a", encoding="utf-8") as handle:
        for row in pending:
            qid = f"{args.config}:{row['question_id']}"
            gold = str(row["answer"]).strip().upper()[:1]
            key = official.subject_key(row.get("category"))
            prompt = official.build_letter_prompt(args.config, row, shots.get(key, []))
            record = {
                "qid": qid,
                "gold": gold,
                "task": "mmlu_prox_5shot_letter",
                "config": args.config,
                "category": row.get("category"),
            }
            try:
                with torch.inference_mode():
                    pred = generate(model, processor, prompt, args.family, 128)
                letter = extract_choice(pred)
                record["prediction"] = pred
                record["pred_letter"] = letter
                record["hit"] = int(letter == gold)
                record["status"] = "ok"
            except Exception as exc:
                record["prediction"] = ""
                record["pred_letter"] = ""
                record["hit"] = 0
                record["status"] = f"error:{type(exc).__name__}:{exc}"
                torch.cuda.empty_cache()
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"ITEM {qid} {record['status']}", flush=True)
    print("SHARD_DONE", args.shard, flush=True)


if __name__ == "__main__":
    main()
