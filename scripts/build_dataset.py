"""Build the ~300-prompt eval set and its 70/30 train/test split.

Sources (public, Hugging Face):
  math           HuggingFaceH4/MATH-500 (levels 4-5, whole-number answers)  graded by exact numeric match
  extraction     hotpotqa/hotpot_qa (distractor, hard, multi-hop)          graded by token F1 vs reference
  summarisation  abisee/cnn_dailymail (3.0.0, test)        graded by the judge vs reference highlights
  open_qa        databricks/databricks-dolly-15k (open_qa) graded by the judge vs reference answer

Usage:
  python scripts/build_dataset.py              # real data (needs internet + `pip install datasets`)
  python scripts/build_dataset.py --synthetic  # tiny fake set for offline testing with --mock

Output: data/eval_set.jsonl, one item per line:
  {id, task, input:{...}, reference, references:[...], split: "train"|"test", source}
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prl.config import load_config


def take(rows, n, rng, keep):
    rows = [r for r in rows if keep(r)]
    rng.shuffle(rows)
    if len(rows) < n:
        print(f"  warning: only {len(rows)} usable rows, wanted {n}")
    return rows[:n]


def load_real(counts: dict, rng: random.Random) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("pip install datasets  (needed for the real build)")

    items: list[dict] = []

    print("math: HuggingFaceH4/MATH-500 (levels 4-5, whole-number answers)")
    ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    keep = lambda r: int(r["level"]) >= 4 and re.fullmatch(r"-?\d+", r["answer"].strip().replace(",", "")) is not None
    for i, r in enumerate(take(ds, counts["math"], rng, keep)):
        ref = r["answer"].strip().replace(",", "")
        items.append({"id": f"math-{i:03d}", "task": "math", "input": {"question": r["problem"]},
                      "reference": ref, "references": [ref], "source": "HuggingFaceH4/MATH-500",
                      "meta": {"level": int(r["level"]), "subject": r["subject"]}})

    print("extraction: hotpotqa/hotpot_qa (distractor, hard, multi-hop)")
    ds = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"))

    def keep_hotpot(r):  # hard multi-hop questions with a short span answer (no yes/no)
        a = r["answer"].strip()
        return r["level"] == "hard" and a.lower() not in {"yes", "no"} and len(a.split()) <= 6

    for i, r in enumerate(take(ds, counts["extraction"], rng, keep_hotpot)):
        paras = [f"{t}: {''.join(sents).strip()}" for t, sents in zip(r["context"]["title"], r["context"]["sentences"])]
        items.append({"id": f"extr-{i:03d}", "task": "extraction",
                      "input": {"context": "\n\n".join(paras), "question": r["question"]},
                      "reference": r["answer"], "references": [r["answer"]], "source": "hotpotqa/hotpot_qa",
                      "meta": {"type": r["type"]}})

    print("summarisation: abisee/cnn_dailymail")
    ds = list(load_dataset("abisee/cnn_dailymail", "3.0.0", split="test[:3000]"))
    for i, r in enumerate(take(ds, counts["summarisation"], rng, lambda r: 1200 <= len(r["article"]) <= 3500)):
        items.append({"id": f"summ-{i:03d}", "task": "summarisation", "input": {"article": r["article"]},
                      "reference": r["highlights"], "references": [r["highlights"]],
                      "source": "abisee/cnn_dailymail"})

    print("open_qa: databricks/databricks-dolly-15k")
    ds = list(load_dataset("databricks/databricks-dolly-15k", split="train"))
    keep = lambda r: r["category"] == "open_qa" and 150 <= len(r["response"]) <= 900 and len(r["instruction"]) < 300
    for i, r in enumerate(take(ds, counts["open_qa"], rng, keep)):
        items.append({"id": f"oqa-{i:03d}", "task": "open_qa", "input": {"question": r["instruction"]},
                      "reference": r["response"], "references": [r["response"]],
                      "source": "databricks/databricks-dolly-15k"})
    return items


def load_synthetic(counts: dict, rng: random.Random) -> list[dict]:
    """Fake items with the real schema. Only for testing the pipeline offline."""
    items = []
    for i in range(counts["math"]):
        a, b = rng.randint(2, 90), rng.randint(2, 90)
        items.append({"id": f"math-{i:03d}", "task": "math",
                      "input": {"question": f"A shop sells {a} apples in the morning and {b} in the afternoon. How many in total?"},
                      "reference": str(a + b), "references": [str(a + b)], "source": "synthetic"})
    for i in range(counts["extraction"]):
        city = rng.choice(["Rotterdam", "Utrecht", "Leiden", "Delft", "Haarlem"])
        items.append({"id": f"extr-{i:03d}", "task": "extraction",
                      "input": {"context": f"The meeting was moved to {city} after the venue flooded.",
                                "question": "Where was the meeting moved to?"},
                      "reference": city, "references": [city], "source": "synthetic"})
    for i in range(counts["summarisation"]):
        items.append({"id": f"summ-{i:03d}", "task": "summarisation",
                      "input": {"article": f"Synthetic article {i}. " * 40},
                      "reference": f"Synthetic summary {i}.", "references": [f"Synthetic summary {i}."],
                      "source": "synthetic"})
    for i in range(counts["open_qa"]):
        items.append({"id": f"oqa-{i:03d}", "task": "open_qa",
                      "input": {"question": f"Synthetic open question {i}?"},
                      "reference": f"Synthetic reference answer {i}.", "references": [f"Synthetic reference answer {i}."],
                      "source": "synthetic"})
    return items


def assign_splits(items: list[dict], test_fraction: float, rng: random.Random) -> None:
    """Stratified by task, so train and test have the same task mix."""
    by_task: dict[str, list[dict]] = {}
    for it in items:
        by_task.setdefault(it["task"], []).append(it)
    for group in by_task.values():
        rng.shuffle(group)
        n_test = round(len(group) * test_fraction)
        for j, it in enumerate(group):
            it["split"] = "test" if j < n_test else "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="fake data for offline testing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing eval set")
    args = ap.parse_args()

    cfg = load_config()
    if Path(cfg["paths"]["eval_set"]).exists() and not args.force:
        raise SystemExit(
            "data/eval_set.jsonl already exists. Rebuilding can change items and makes every model call "
            "run (and cost) again. Pass --force if you really want a new set."
        )
    dcfg = cfg["dataset"]
    rng = random.Random(dcfg["seed"])
    items = load_synthetic(dcfg["counts"], rng) if args.synthetic else load_real(dcfg["counts"], rng)
    assign_splits(items, dcfg["test_fraction"], rng)

    out = Path(cfg["paths"]["eval_set"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for it in sorted(items, key=lambda x: x["id"]):
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    mix = Counter((it["task"], it["split"]) for it in items)
    print(f"\nWrote {len(items)} items to {out}")
    for task in dcfg["counts"]:
        print(f"  {task:14} train {mix[(task, 'train')]:3}  test {mix[(task, 'test')]:3}")


if __name__ == "__main__":
    main()
