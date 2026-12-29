"""Score finished text jsonl shards. Errors are excluded, not counted as zero.

MMLU-ProX is accuracy. Translation uses sacreBLEU and sacreBLEU chrF.
The older local sentence chrF is printed only as local_chrf.
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()


def local_chrf(pred, gold, n=6, beta=2):
    def grams(text, size):
        chars = list(text)
        return [tuple(chars[i : i + size]) for i in range(len(chars) - size + 1)]

    precisions = []
    for size in range(1, n + 1):
        pred_g = collections.Counter(grams(pred, size))
        gold_g = collections.Counter(grams(gold, size))
        if not pred_g:
            precisions.append(0.0)
            continue
        overlap = sum(min(count, gold_g[gram]) for gram, count in pred_g.items())
        precisions.append(overlap / sum(pred_g.values()))
    recall_g = collections.Counter(grams(gold, 1))
    pred_g = collections.Counter(grams(pred, 1))
    recall = 0.0 if not recall_g else sum(min(count, pred_g[gram]) for gram, count in recall_g.items()) / sum(recall_g.values())
    precision = sum(precisions) / n
    if precision == 0 or recall == 0:
        return 0.0
    beta2 = beta * beta
    return (1 + beta2) * precision * recall / (beta2 * precision + recall)


def bleu_tokenizer(config, gold):
    text = config or ""
    if "zh" in text or any("\u4e00" <= ch <= "\u9fff" for ch in (gold or "")[:40]):
        return "zh"
    return "13a"


def main():
    root = sys.argv[1]
    groups = collections.defaultdict(lambda: {"ok": 0, "err": 0, "hit": 0, "hyps": [], "refs": [], "local": 0.0, "config": ""})
    for path in glob.glob(os.path.join(root, "**", "*shard*.jsonl"), recursive=True):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row["task"], row.get("config", ""), os.path.basename(os.path.dirname(path)))
                groups[key]["config"] = row.get("config", "")
                if row["status"] != "ok":
                    groups[key]["err"] += 1
                    continue
                groups[key]["ok"] += 1
                if row["task"] in ("mmlu_prox", "fleurs_slu", "exams_v", "mmau_pro"):
                    groups[key]["hit"] += row.get("hit", 0)
                else:
                    pred = row.get("prediction", "")
                    gold = row.get("gold", "")
                    groups[key]["hyps"].append(pred)
                    groups[key]["refs"].append(gold)
                    groups[key]["local"] += local_chrf(pred, gold)
    import sacrebleu

    for key, stats in sorted(groups.items()):
        if key[0] in ("mmlu_prox", "fleurs_slu", "exams_v", "mmau_pro"):
            mean = stats["hit"] / stats["ok"] * 100 if stats["ok"] else 0
            print(f"{key[2]}\t{key[0]}\t{key[1]}\tok={stats['ok']}\terr={stats['err']}\taccuracy={mean:.2f}")
            continue
        if not stats["hyps"]:
            print(f"{key[2]}\t{key[0]}\t{key[1]}\tok=0\terr={stats['err']}")
            continue
        tokenizer = bleu_tokenizer(stats["config"], stats["refs"][0])
        bleu = sacrebleu.corpus_bleu(stats["hyps"], [stats["refs"]], tokenize=tokenizer).score
        chrf = sacrebleu.corpus_chrf(stats["hyps"], [stats["refs"]]).score
        local = stats["local"] / stats["ok"] * 100
        print(
            f"{key[2]}\t{key[0]}\t{key[1]}\tok={stats['ok']}\terr={stats['err']}"
            f"\tsacrebleu={bleu:.2f}\tchrf={chrf:.2f}\tlocal_chrf={local:.2f}"
        )


if __name__ == "__main__":
    main()
