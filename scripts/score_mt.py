"""Score translation runs with sacreBLEU, chrF, COMET, and MetricX-24.

Failures are excluded from the denominator. MetricX-24 is an error score:
lower is better, range 0 to 25. COMET is reported on a 0-100 scale, higher
is better. sacreBLEU and chrF are corpus scores, higher is better.

Chinese targets use sacreBLEU tokenize=zh. Other targets use 13a. chrF is
the sacreBLEU corpus chrF, not the older local sentence chrF.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()

COMET_MODEL = os.environ.get("MM_EVAL_COMET", "Unbabel/wmt22-comet-da")
METRICX_MODEL = os.environ.get("MM_EVAL_METRICX", "google/metricx-24-hybrid-xl-v2p6")
METRICX_TOKENIZER = os.environ.get("MM_EVAL_METRICX_TOKENIZER", "google/mt5-xl")


def local_metric(repo):
    path = os.path.join(paths.METRIC_DIR, repo.replace("/", "--"))
    return path if os.path.isdir(path) else repo
TRANSLATION_TASKS = {"wmt24pp", "fleurs_s2tt", "mmtit"}


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_wmt_sources():
    sources = {}
    if not os.path.isdir(paths.WMT_DIR):
        return sources
    for name in os.listdir(paths.WMT_DIR):
        if not name.endswith(".jsonl"):
            continue
        config = name[:-6]
        for row in read_jsonl(os.path.join(paths.WMT_DIR, name)):
            sources[f"{config}:{row['segment_id']}"] = row.get("source") or ""
    return sources


def load_mmtit_sources():
    sources = {}
    candidates = [
        os.path.join(paths.DATA, "hf", "MMTIT_Bench", "annotation.jsonl"),
        os.path.join(paths.DATA, "mmtit", "annotation.jsonl"),
    ]
    for root, _, names in os.walk(os.path.join(paths.DATA, "hf", "MMTIT_Bench")):
        if "annotation.jsonl" in names:
            candidates.insert(0, os.path.join(root, "annotation.jsonl"))
            break
    for path in candidates:
        if not os.path.exists(path):
            continue
        for row in read_jsonl(path):
            image_id = row.get("image_id") or ""
            sources[image_id] = row.get("parsing_anno") or ""
        break
    return sources


def load_fleurs_sources():
    sources = {}
    folder = os.path.join(paths.DATA, "fleurs_s2tt")
    if not os.path.isdir(folder):
        return sources
    for name in os.listdir(folder):
        if not name.endswith(".jsonl"):
            continue
        for row in read_jsonl(os.path.join(folder, name)):
            qid = row.get("qid")
            source = row.get("source") or ""
            if qid and source and qid not in sources:
                sources[qid] = source
    return sources


def source_of(row, wmt_sources, mmtit_sources, fleurs_sources=None):
    if row.get("source"):
        return row["source"]
    qid = row.get("qid") or ""
    if qid in wmt_sources:
        return wmt_sources[qid]
    if fleurs_sources and qid in fleurs_sources:
        return fleurs_sources[qid]
    image_id = qid.split(":", 1)[-1]
    return mmtit_sources.get(image_id, "")


DASH_CONFIGS = {"dash_en_xx", "dash_xx_en", "dash_xx_zh"}
ISO_ZH = {
    "en": "英语", "zh": "中文", "ja": "日语", "yue": "粤语", "de": "德语", "fr": "法语",
    "it": "意大利语", "es": "西班牙语", "pt": "葡萄牙语", "ru": "俄语", "ar": "阿拉伯语",
    "he": "希伯来语", "tr": "土耳其语", "fa": "波斯语", "hi": "印地语", "bn": "孟加拉语",
    "ur": "乌尔都语", "th": "泰语", "vi": "越南语", "id": "印度尼西亚语", "ms": "马来语",
    "fil": "菲律宾语", "my": "缅甸语", "km": "高棉语", "lo": "老挝语", "mn": "蒙古语",
    "kk": "哈萨克语", "uz": "乌兹别克语", "ky": "吉尔吉斯语", "tg": "塔吉克语",
    "ps": "普什图语", "ckb": "库尔德语",
}


def pair_of(row):
    config = str(row.get("config") or "")
    if "_" in config:
        return config
    qid = str(row.get("qid") or "")
    return qid.split(":", 1)[0]


def bleu_tokenizer(config, gold):
    text = config or ""
    target = text.split("_", 1)[-1] if "_" in text else text
    if target in ("ja", "yue"):
        return "13a"
    if target == "zh" or "zh" in text or any("\u4e00" <= ch <= "\u9fff" for ch in gold[:40]):
        return "zh"
    return "13a"


def surface_scores(hyps, refs, tokenizer):
    import sacrebleu

    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tokenizer).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    return round(bleu, 2), round(chrf, 2)


def comet_scores(sources, hyps, refs, gpu):
    from comet import download_model, load_from_checkpoint

    ckpt = download_model(COMET_MODEL)
    model = load_from_checkpoint(ckpt)
    data = [{"src": src, "mt": hyp, "ref": ref} for src, hyp, ref in zip(sources, hyps, refs)]
    output = model.predict(data, batch_size=8, gpus=1 if gpu else 0)
    scores = output.scores if hasattr(output, "scores") else output["scores"]
    return round(sum(scores) / len(scores) * 100, 2)


def metricx_scores(sources, hyps, refs, gpu, batch_size=4):
    import torch
    from transformers import AutoTokenizer

    from metricx_model import MT5ForRegression

    device = torch.device("cuda" if gpu and torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(local_metric(METRICX_TOKENIZER), use_fast=False)
    model = MT5ForRegression.from_pretrained(local_metric(METRICX_MODEL), torch_dtype="auto")
    model.to(device)
    model.eval()
    texts = [
        f"source: {src} candidate: {hyp} reference: {ref}"
        for src, hyp, ref in zip(sources, hyps, refs)
    ]
    values = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            pieces = []
            for text in texts[start : start + batch_size]:
                encoded = tokenizer(text, max_length=1536, truncation=True, padding=False)
                pieces.append({
                    "input_ids": encoded["input_ids"][:-1],
                    "attention_mask": encoded["attention_mask"][:-1],
                })
            padded = tokenizer.pad(pieces, return_tensors="pt")
            pred = model(
                input_ids=padded["input_ids"].to(device),
                attention_mask=padded["attention_mask"].to(device),
            )
            values.extend(float(item) for item in pred.tolist())
    return round(sum(values) / len(values), 2)


def shard_config(path):
    name = os.path.basename(path)
    if "_shard" in name and name.endswith(".jsonl"):
        return name.split("_shard", 1)[0]
    return ""


def collect(run_dir):
    groups = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "**", "*shard*.jsonl"), recursive=True)):
        if shard_config(path) in DASH_CONFIGS:
            continue
        model = os.path.basename(os.path.dirname(path))
        for row in read_jsonl(path):
            key = (model, row.get("task", ""), row.get("config", ""))
            groups.setdefault(key, []).append(row)
    return groups


def collect_dash(run_dir, model, task, config):
    rows = []
    folder = os.path.join(run_dir, task, model)
    if not os.path.isdir(folder):
        return []
    for name in sorted(os.listdir(folder)):
        if name.startswith(config + "_shard") and name.endswith(".jsonl"):
            rows.extend(read_jsonl(os.path.join(folder, name)))
    groups = {}
    for row in rows:
        pair = pair_of(row)
        src, _, tgt = pair.partition("_")
        if config == "dash_en_xx":
            language = row.get("language") or ISO_ZH.get(tgt, tgt)
        elif config == "dash_xx_en":
            language = ISO_ZH.get(src, src)
        else:
            language = ISO_ZH.get(src, src)
        groups.setdefault((pair, language), []).append(row)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=paths.RUNS)
    parser.add_argument("--task", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--metrics", default="bleu,chrf,comet,metricx")
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    wanted = {item.strip() for item in args.metrics.split(",") if item.strip()}
    wmt_sources = load_wmt_sources()
    mmtit_sources = load_mmtit_sources()
    fleurs_sources = load_fleurs_sources()
    reports = []
    jobs = []
    if args.config in DASH_CONFIGS:
        if args.task and args.task != "fleurs_s2tt":
            jobs = []
        elif args.model:
            for (pair, language), rows in sorted(collect_dash(args.runs, args.model, "fleurs_s2tt", args.config).items()):
                jobs.append((args.model, "fleurs_s2tt", args.config, pair, language, rows))
    else:
        for (model, task, config), rows in sorted(collect(args.runs).items()):
            if args.task and task != args.task:
                continue
            if args.config and config != args.config:
                continue
            if args.model and model != args.model:
                continue
            if task not in TRANSLATION_TASKS:
                continue
            jobs.append((model, task, config, config, None, rows))
    for model, task, config, pair, language, rows in jobs:
        ok = [row for row in rows if row.get("status") == "ok"]
        if args.limit:
            ok = ok[: args.limit]
        if not ok:
            continue
        hyps = [str(row.get("prediction") or "") for row in ok]
        refs = [str(row.get("gold") or "") for row in ok]
        sources = [source_of(row, wmt_sources, mmtit_sources, fleurs_sources) for row in ok]
        report = {
            "model": model,
            "task": task,
            "config": config,
            "n": len(ok),
            "err": len(rows) - len([row for row in rows if row.get("status") == "ok"]),
            "source_missing": sum(1 for src in sources if not src),
        }
        if language:
            report["language"] = language
            report["pair"] = pair
        tokenizer = bleu_tokenizer(pair, refs[0])
        if "bleu" in wanted or "chrf" in wanted:
            bleu, chrf = surface_scores(hyps, refs, tokenizer)
            if "bleu" in wanted:
                report["sacrebleu"] = bleu
            if "chrf" in wanted:
                report["chrf"] = chrf
        if "comet" in wanted:
            report["comet"] = comet_scores(sources, hyps, refs, gpu=not args.cpu)
        if "metricx" in wanted:
            report["metricx24"] = metricx_scores(sources, hyps, refs, gpu=not args.cpu)
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    if args.out:
        folder = os.path.dirname(os.path.abspath(args.out))
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(reports, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
