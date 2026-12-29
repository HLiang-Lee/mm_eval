"""Score ASR jsonl with WER or CER. Failures stay out of the denominator.

Chinese, Cantonese, Japanese, Thai, Lao, Khmer, and Burmese use CER.
Other languages use WER after lowercasing and punctuation stripping.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fleurs_dash
import paths

paths.apply_runtime_env()

PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text, cer):
    text = (text or "").strip().lower()
    text = PUNCT.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if cer:
        return text.replace(" ", "")
    return text


def edit_distance(ref, hyp):
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, left in enumerate(ref, 1):
        cur = [i]
        for j, right in enumerate(hyp, 1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (left != right)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def tokens(text, cer):
    norm = normalize(text, cer)
    if cer:
        return list(norm)
    return norm.split() if norm else []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=paths.RUNS)
    parser.add_argument("--task", default="fleurs_asr")
    parser.add_argument("--model", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    groups = {}
    pattern = os.path.join(args.runs, args.task, "*", "*shard*.jsonl")
    for path in sorted(glob.glob(pattern)):
        model = os.path.basename(os.path.dirname(path))
        if args.model and model != args.model:
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (model, row.get("config", ""))
                groups.setdefault(key, []).append(row)
    reports = []
    for (model, config), rows in sorted(groups.items()):
        ok = [row for row in rows if row.get("status") == "ok"]
        iso = config if config in fleurs_dash.CER_LANGS or config in fleurs_dash.by_iso() else ""
        if config == "dash":
            # dash mixes languages; score each language, then also emit the mix
            by_lang = {}
            for row in ok:
                lang = row.get("config")
                # dash rows keep per-language config in the prepared jsonl, but
                # inference copies the launch config. Recover from qid asr:cmn_hans_cn:id
                qid = row.get("qid") or ""
                parts = qid.split(":")
                fleurs_config = parts[1] if len(parts) >= 3 else ""
                meta = fleurs_dash.by_config().get(fleurs_config)
                lang = meta[1] if meta else "unk"
                by_lang.setdefault(lang, []).append(row)
            for lang, lang_rows in sorted(by_lang.items()):
                reports.append(score_rows(model, lang, lang_rows, len(rows) - len(ok)))
            reports.append(score_rows(model, "dash", ok, len(rows) - len(ok), mixed=True))
            continue
        reports.append(score_rows(model, config, ok, len(rows) - len(ok)))
    for report in reports:
        print(json.dumps(report, ensure_ascii=False), flush=True)
    if args.out:
        folder = os.path.dirname(os.path.abspath(args.out))
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(reports, handle, ensure_ascii=False, indent=2)


def score_rows(model, config, ok, err, mixed=False):
    if mixed:
        # Mixed dash score is a macro average of per-language error rates.
        by_lang = {}
        for row in ok:
            qid = row.get("qid") or ""
            parts = qid.split(":")
            fleurs_config = parts[1] if len(parts) >= 3 else ""
            meta = fleurs_dash.by_config().get(fleurs_config)
            lang = meta[1] if meta else "unk"
            by_lang.setdefault(lang, []).append(row)
        rates = []
        n = 0
        for lang, lang_rows in by_lang.items():
            piece = score_rows(model, lang, lang_rows, 0)
            rates.append(piece["error_rate"])
            n += piece["n"]
        return {
            "model": model,
            "task": "fleurs_asr",
            "config": "dash",
            "n": n,
            "err": err,
            "metric": "macro_error_rate",
            "error_rate": round(sum(rates) / len(rates), 2) if rates else 0.0,
        }
    cer = config in fleurs_dash.CER_LANGS
    distance = 0
    denom = 0
    for row in ok:
        ref = tokens(row.get("gold") or "", cer)
        hyp = tokens(row.get("prediction") or "", cer)
        distance += edit_distance(ref, hyp)
        denom += max(len(ref), 1)
    rate = 0.0 if not ok else 100.0 * distance / denom
    return {
        "model": model,
        "task": "fleurs_asr",
        "config": config,
        "n": len(ok),
        "err": err,
        "metric": "cer" if cer else "wer",
        "error_rate": round(rate, 2),
    }


if __name__ == "__main__":
    main()
