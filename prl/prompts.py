"""Task prompts and the judge prompt. Kept short and identical across models."""
from __future__ import annotations

import json
import re

SYSTEM = "You are a careful, concise assistant."

TASK_TEMPLATES = {
    "math": (
        "Solve this problem. Show brief working, then put the final answer alone on the last line "
        "as '#### <number>'.\n\n{question}"
    ),
    "extraction": (
        "Answer the question with a short phrase copied from the passage. "
        "Reply with the answer only.\n\nPassage:\n{context}\n\nQuestion: {question}"
    ),
    "summarisation": (
        "Summarise the article in at most 3 sentences and 60 words. Keep the key facts and numbers.\n\n{article}"
    ),
    "open_qa": "Answer the question accurately in at most 120 words.\n\n{question}",
}


def task_messages(item: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": TASK_TEMPLATES[item["task"]].format(**item["input"])},
    ]


JUDGE_TEMPLATE = """You are grading an AI answer against a reference.

Task type: {task}
Task given to the AI:
<task>
{task_text}
</task>

Reference answer (written by a person; treat it as correct):
<reference>
{reference}
</reference>

AI answer to grade:
<answer>
{answer}
</answer>

Score the AI answer from 1 to 5:
5 = fully correct and complete; as useful as the reference
4 = correct, with minor omissions or wording issues
3 = partly correct; misses something important
2 = mostly wrong or misleading
1 = wrong, empty, or off-task

For summaries, judge factual accuracy and coverage of the reference's key points; ignore style.
For questions, judge whether the answer is factually consistent with the reference.

Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}"""


JUDGE_TEMPLATE_V2 = """You are checking whether an AI answer is acceptable to a careful user.

Task type: {task}
Task given to the AI (for summaries this includes the full article):
<task>
{task_text}
</task>

One good answer, written by a person:
<reference>
{reference}
</reference>

AI answer to check:
<answer>
{answer}
</answer>

The reference is ONE acceptable answer, not the only one. Do not mark the AI answer down for different
wording, a different level of detail, or correct information the reference leaves out.

The answer is NOT acceptable if any of these hold:
(a) it states something false, or (for summaries) something the article does not support;
    check summaries against the article itself, not only the reference;
(b) it misses the main point the question asks about, or the article's central fact;
(c) it is empty, cut off mid-sentence, or answers a different question.

Score 1 to 5:
5 = acceptable, no problems
4 = acceptable, minor gaps a user would not mind
3 = borderline: one of (a)-(c) partly applies
2 = not acceptable: one of (a)-(c) clearly applies
1 = wrong, empty or off-task

First name any problem you find in one sentence, then score.
Reply with JSON only: {{"reason": "<one sentence>", "score": <1-5>}}"""

# v3: a checklist with the same rules as LABELLING.md, so the judge and the human apply one rubric.
JUDGE_TEMPLATE_V3 = """You are checking an AI answer against a fixed rubric.

Task type: {task}
Task given to the AI (for summaries this includes the full article):
<task>
{task_text}
</task>

Reference answer written by a person. Use it to see what the central point is, not as a checklist:
<reference>
{reference}
</reference>

AI answer to check:
<answer>
{answer}
</answer>

Step 1. Errors. List every claim in the answer that is false, contradicts the source, or (for summaries)
is not stated in the article. Check numbers, names, scores, dates and who-did-what carefully.
The source is the article for summaries, and well-established facts for questions.
Do NOT list omissions here.

Step 2. Central point. In a few words, state the one thing a reader must get: the article's main news,
or the direct answer to the question. Say whether the AI answer conveys it.

Ignore: length, style, wording, missing secondary details, and extra details that are correct.

Verdict: "fail" if Step 1 found any error OR the central point is not conveyed. Otherwise "pass".

Reply with JSON only:
{{"errors": ["<error>", ...], "central_point": "<few words>", "central_point_covered": true, "verdict": "pass"}}"""

JUDGE_TEMPLATES = {"v1": JUDGE_TEMPLATE, "v2": JUDGE_TEMPLATE_V2, "v3": JUDGE_TEMPLATE_V3}


def judge_messages(item: dict, answer: str, version: str = "v1") -> list[dict]:
    task_text = task_messages(item)[1]["content"]
    return [
        {"role": "user", "content": JUDGE_TEMPLATES[version].format(
            task=item["task"], task_text=task_text, reference=item["reference"], answer=answer)},
    ]


def parse_judge(text: str) -> tuple[int | None, str]:
    """Return (score, reason). Tolerates code fences and stray text around the JSON."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            verdict = str(obj.get("verdict", "")).strip().lower()
            if verdict in ("pass", "fail"):  # v3 checklist: map to 5 / 1 so any threshold 2-5 works
                errs = [e for e in obj.get("errors", []) if str(e).strip()]
                why = "; ".join(map(str, errs)) or ("central point missed" if verdict == "fail" else "ok")
                return (5 if verdict == "pass" else 1), why
            s = int(obj.get("score"))
            if 1 <= s <= 5:
                return s, str(obj.get("reason", ""))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    m = re.search(r"score\D{0,5}([1-5])", text, re.I)
    return (int(m.group(1)), "parsed loosely") if m else (None, "unparseable judge output")


# ---------- cascade verifier ----------

VERIFY_TEMPLATE = """You are reviewing a proposed answer before it is sent to a user.

Task:
<task>
{task_text}
</task>

Proposed answer:
<answer>
{answer}
</answer>

Check the answer carefully against the task. For maths, re-check the key steps and the final number.
For questions about a passage or an article, check the answer against that text.
How likely is it that a careful expert would accept this answer as correct and complete?

Reply with JSON only: {{"confidence": <0-100>}}"""

VERIFY_MARKER = "You are reviewing a proposed answer"


def verify_messages(item: dict, answer: str) -> list[dict]:
    return [{"role": "user", "content": VERIFY_TEMPLATE.format(
        task_text=task_messages(item)[1]["content"], answer=answer)}]


def parse_confidence(text: str) -> float | None:
    """0-1, or None if unreadable."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            v = float(json.loads(m.group(0)).get("confidence"))
            if 0 <= v <= 100:
                return v / 100
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    m = re.search(r"confidence\D{0,5}(\d{1,3})", text, re.I)
    return min(float(m.group(1)), 100) / 100 if m else None
