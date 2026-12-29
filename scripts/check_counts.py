"""Compare prepared jsonl sizes with the locked expected counts."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

expected_path = os.path.join(paths.ROOT, "data", "expected_counts.json")
if not os.path.exists(expected_path):
    expected_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "expected_counts.json")
expected = json.load(open(expected_path, encoding="utf-8"))
bad = 0
for rel, want in expected.items():
    path = os.path.join(paths.DATA, rel)
    got = 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            got = sum(1 for line in handle if line.strip())
    status = "OK" if got == want else "MISMATCH"
    if status != "OK":
        bad += 1
    print(f"{status}\t{rel}\twant={want}\tgot={got}")
raise SystemExit(1 if bad else 0)
