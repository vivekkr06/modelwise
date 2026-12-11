"""Deterministic graders. Judge-graded tasks are handled in run_baselines via prompts.judge_messages.

Every grader returns (passed: bool, score: float in [0, 1], detail: str).
"""
from __future__ import annotations

import re
import string
from collections import Counter

JUDGE_TASKS = {"summarisation", "open_qa"}


def _num(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


def grade_math(answer: str, reference: str) -> tuple[bool, float, str]:
    marked = re.findall(r"####\s*([^\n]+)", answer)
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", answer)  # models trained on competition maths often answer in \boxed{}
    if marked:
        pred = _num(marked[-1])
    elif boxed:
        pred = _num(boxed[-1])
    else:
        pred = _num(answer.strip().splitlines()[-1] if answer.strip() else "")
    ref = _num(reference)
    if pred is None or ref is None:
        return False, 0.0, f"no number found (pred={pred})"
    ok = abs(pred - ref) < 1e-6
    return ok, float(ok), f"pred={pred:g} ref={ref:g}"


def _norm(s: str) -> list[str]:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def token_f1(pred: str, ref: str) -> float:
    p, r = _norm(pred), _norm(ref)
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)


def grade_extraction(answer: str, references: list[str], pass_f1: float = 0.5) -> tuple[bool, float, str]:
    """SQuAD-style: best token F1 over reference spans; pass at F1 >= 0.5."""
    best = max(token_f1(answer, r) for r in references)
    return best >= pass_f1, best, f"f1={best:.2f}"


def grade_deterministic(item: dict, answer: str) -> tuple[bool, float, str]:
    if item["task"] == "math":
        return grade_math(answer, item["reference"])
    if item["task"] == "extraction":
        return grade_extraction(answer, item["references"])
    raise ValueError(f"{item['task']} is judge-graded")
