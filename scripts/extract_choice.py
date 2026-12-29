"""Extract a multiple-choice letter from a model reply.

Prefer an explicit answer over the last A-J character. Long analyses often
walk options in order, so the last letter is frequently a distractor.
"""
import re

LETTERS = "ABCDEFGHIJ"
SINGLE = re.compile(r"^\s*[\(\[]?([A-Ja-j])[\)\].:：]?\s*$")
MARKER = re.compile(
    r"(?:final\s+answer|correct\s+answer|the\s+answer|answer|答案|正确答案|正确选项)"
    r"\s*(?:is|是|为|:|：)\s*[\(\[]?([A-Ja-j])\b",
    re.I,
)
OPTION_MARK = re.compile(
    r"(?:correct\s+option|correct\s+choice)\s*(?:is|:|：)\s*[\(\[]?([A-Ja-j])\b",
    re.I,
)
CORRECT_LINE = re.compile(
    r"(?m)^\s*[\(\[]?([A-Ja-j])[\)\].:：、]\s*"
    r"(?:This option is correct|This option correctly|Correct\b|正确)",
    re.I,
)
FALLBACK = re.compile(r"\b([A-J])\b")


def extract_choice(text, valid=LETTERS):
    raw = (text or "").strip()
    allowed = set(valid)
    if not raw:
        return ""
    match = SINGLE.match(raw)
    if match and match.group(1).upper() in allowed:
        return match.group(1).upper()
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if lines:
        for line in (lines[0], lines[-1]):
            match = SINGLE.match(line)
            if match and match.group(1).upper() in allowed:
                return match.group(1).upper()
    hits = [item.group(1).upper() for item in MARKER.finditer(raw)]
    hits.extend(item.group(1).upper() for item in OPTION_MARK.finditer(raw))
    hits = [item for item in hits if item in allowed]
    if hits:
        return hits[-1]
    marked = []
    for item in CORRECT_LINE.finditer(raw):
        letter = item.group(1).upper()
        if letter in allowed and letter not in marked:
            marked.append(letter)
    if marked:
        return marked[-1]
    found = [item for item in FALLBACK.findall(raw.upper()) if item in allowed]
    return found[-1] if found else ""
