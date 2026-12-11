"""Check the LLM judge against your own labels before trusting any judged number.

Step 1  python scripts/judge_calibration.py sample      -> results/judge_labels.csv
Step 2  open the CSV, fill `human_pass` with 1 (acceptable answer) or 0 (not), save
Step 3  python scripts/judge_calibration.py score       -> results/judge_agreement.md

If agreement is low:
  python scripts/judge_calibration.py review              # every disagreement: judge score, reason, your note
  python scripts/judge_calibration.py rejudge --version v2   # re-grade YOUR 50 labelled rows with another
                                                             # judge prompt; agreement at thresholds 3/4/5
No re-labelling needed: your labels stay, only the judge changes.

The labelling sheet hides the judge's verdict so it can't anchor you. Target: >= 85% agreement.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from prl.config import load_config
from prl.grading import JUDGE_TASKS
from prl.prompts import JUDGE_TEMPLATES, judge_messages, parse_judge, task_messages


def read_sheet(path: Path) -> pd.DataFrame:
    """Excel and Numbers often save CSV as Windows/Mac encoding, not UTF-8 (e.g. a £ sign breaks UTF-8)."""
    for enc in ("utf-8-sig", "cp1252", "mac_roman"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Could not read {path}: save it as 'CSV UTF-8' and try again.")


def sample(cfg: dict, n: int, seed: int) -> None:
    resp = pd.read_json(cfg["paths"]["responses"], lines=True)
    resp = resp[resp["task"].isin(JUDGE_TASKS) & resp["judge_score"].notna()]
    res_dir = Path(cfg["paths"]["responses"]).parent
    if (res_dir / "judge_labels.csv").exists():
        raise SystemExit("results/judge_labels.csv exists. Rename it (and judge_labels_key.csv) to keep those labels, "
                         "e.g. judge_labels_r1.csv / judge_labels_key_r1.csv, then sample again.")
    done = set()  # never re-sample an answer labelled in an earlier round
    for f in res_dir.glob("judge_labels_key*.csv"):
        k = pd.read_csv(f)
        done |= set(zip(k["item_id"], k["tier"]))
    resp = resp[[(i, t) not in done for i, t in zip(resp["item_id"], resp["tier"])]]
    if resp.empty:
        raise SystemExit("No judged responses yet. Run scripts/run_baselines.py first.")
    items = {}
    with open(cfg["paths"]["eval_set"], encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items[it["id"]] = it

    # Half judged-pass, half judged-fail where possible, spread across tasks and tiers.
    rng = random.Random(seed)
    picked = []
    for passed in (True, False):
        pool = resp[resp["passed"] == passed]
        groups = [g.sample(frac=1, random_state=seed) for _, g in pool.groupby(["task", "tier"])]
        want = n // 2 if passed else n - len(picked)
        i = 0
        while len([p for p in picked if p["passed"] == passed]) < want and any(len(g) > i for g in groups):
            for g in groups:
                if len(g) > i and len([p for p in picked if p["passed"] == passed]) < want:
                    picked.append(g.iloc[i].to_dict())
            i += 1
    rng.shuffle(picked)

    sheet, key = [], []
    for k, r in enumerate(picked):
        it = items[r["item_id"]]
        sheet.append({
            "row": k + 1, "task": r["task"],
            "task_text": task_messages(it)[1]["content"],
            "reference": it["reference"], "answer": r["answer"],
            "human_pass": "", "notes": "",
        })
        key.append({"row": k + 1, "item_id": r["item_id"], "tier": r["tier"],
                    "judge_score": r["judge_score"], "judge_pass": int(bool(r["passed"]))})

    res = Path(cfg["paths"]["responses"]).parent
    pd.DataFrame(sheet).to_csv(res / "judge_labels.csv", index=False)
    pd.DataFrame(key).to_csv(res / "judge_labels_key.csv", index=False)
    print(f"Wrote {len(sheet)} rows to {res / 'judge_labels.csv'}. Fill human_pass with 1 or 0.")
    print("Label with the rubric in LABELLING.md (same rules the v3 judge uses).")


def score(cfg: dict) -> None:
    res = Path(cfg["paths"]["responses"]).parent
    sheet = read_sheet(res / "judge_labels.csv")
    key = pd.read_csv(res / "judge_labels_key.csv")
    df = sheet.merge(key, on="row")
    df = df[df["human_pass"].astype(str).str.strip().isin(["0", "1", "0.0", "1.0"])].copy()
    if df.empty:
        raise SystemExit("No labels yet: fill human_pass with 1 or 0 in judge_labels.csv.")
    df["human_pass"] = df["human_pass"].astype(float).astype(int)

    n = len(df)
    agree = (df["human_pass"] == df["judge_pass"]).mean()
    # Cohen's kappa: agreement corrected for chance.
    ph, pj = df["human_pass"].mean(), df["judge_pass"].mean()
    pe = ph * pj + (1 - ph) * (1 - pj)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    tp = int(((df.human_pass == 1) & (df.judge_pass == 1)).sum())
    fp = int(((df.human_pass == 0) & (df.judge_pass == 1)).sum())
    fn = int(((df.human_pass == 1) & (df.judge_pass == 0)).sum())
    tn = int(((df.human_pass == 0) & (df.judge_pass == 0)).sum())
    by_task = df.groupby("task").apply(lambda g: (g.human_pass == g.judge_pass).mean(), include_groups=False)

    verdict = "PASS" if agree >= 0.85 else "BELOW TARGET: run `review`, then `rejudge` (no re-labelling needed)"
    md = [
        "# Judge calibration", "",
        f"Labelled rows: {n}. Agreement: **{agree:.0%}** (target 85%): {verdict}. Cohen's kappa: {kappa:.2f}.", "",
        "| | Judge pass | Judge fail |", "| --- | --- | --- |",
        f"| **You: pass** | {tp} | {fn} |", f"| **You: fail** | {fp} | {tn} |", "",
        "Judge too lenient (passes you'd fail): " + str(fp) + ". Too strict (fails you'd pass): " + str(fn) + ".", "",
        "Agreement by task: " + ", ".join(f"{t} {v:.0%}" for t, v in by_task.items()) + ".",
    ]
    (res / "judge_agreement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def _labelled(cfg: dict) -> pd.DataFrame:
    res = Path(cfg["paths"]["responses"]).parent
    df = read_sheet(res / "judge_labels.csv").merge(pd.read_csv(res / "judge_labels_key.csv"), on="row")
    df = df[df["human_pass"].astype(str).str.strip().isin(["0", "1", "0.0", "1.0"])].copy()
    df["human_pass"] = df["human_pass"].astype(float).astype(int)
    return df


def _agreement(h: pd.Series, j: pd.Series) -> tuple[float, float, int, int]:
    agree = float((h == j).mean())
    ph, pj = h.mean(), j.mean()
    pe = ph * pj + (1 - ph) * (1 - pj)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    lenient = int(((h == 0) & (j == 1)).sum())
    strict = int(((h == 1) & (j == 0)).sum())
    return agree, kappa, lenient, strict


def review(cfg: dict) -> None:
    df = _labelled(cfg)
    resp = pd.read_json(cfg["paths"]["responses"], lines=True)[["item_id", "tier", "judge_reason"]]
    df = df.merge(resp, on=["item_id", "tier"], how="left")
    bad = df[df["human_pass"] != df["judge_pass"]]
    print(f"{len(bad)} disagreements of {len(df)}\n")
    for _, r in bad.iterrows():
        kind = "judge too lenient" if r["judge_pass"] else "judge too strict"
        note = r["notes"] if isinstance(r["notes"], str) and r["notes"].strip() else "-"
        print(f"row {r['row']:>2}  {r['task']:13}  judge score {r['judge_score']}  ({kind})")
        print(f"   judge: {r['judge_reason']}")
        print(f"   you:   {note}\n")
    print("Judge score of each disagreement:", bad.groupby("judge_pass")["judge_score"].apply(list).to_dict())


def rejudge(cfg: dict, version: str) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from prl.client import CachedClient

    df = _labelled(cfg)
    items = {}
    with open(cfg["paths"]["eval_set"], encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items[it["id"]] = it
    j = cfg["judge"]
    client = CachedClient(cfg)

    def one(r):
        out = client.chat(j["id"], judge_messages(items[r["item_id"]], r["answer"], version), 0.0,
                          j.get("max_tokens", 2000))
        return parse_judge(out["text"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one, [r for _, r in df.iterrows()]))
    df["new_score"] = [s for s, _ in results]
    df["new_reason"] = [why for _, why in results]

    print(f"Judge prompt {version} on your {len(df)} labelled rows (old prompt: "
          f"{_agreement(df.human_pass, df.judge_pass)[0]:.0%} agreement)\n")
    print("threshold  agreement  kappa  too lenient  too strict")
    for t in (3, 4, 5):
        jp = (df["new_score"].fillna(0) >= t).astype(int)
        a, k, le, st = _agreement(df.human_pass, jp)
        print(f"    >= {t}      {a:6.0%}   {k:5.2f}  {le:11}  {st:10}")
    unread = int(df["new_score"].isna().sum())
    if unread:
        print(f"\n{unread} replies had no readable score.")
    out = Path(cfg["paths"]["responses"]).parent / f"judge_rejudge_{version}.csv"
    df[["row", "task", "item_id", "tier", "human_pass", "judge_score", "new_score", "new_reason", "notes"]].to_csv(out, index=False)
    print(f"\nPer-row detail: {out}")
    print("Note: tuning on these 50 rows flatters the result. Confirm the winner on ~20 fresh labels before trusting it.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "score", "review", "rejudge"])
    ap.add_argument("--version", default="v2", choices=sorted(JUDGE_TEMPLATES))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    cfg = load_config()
    if args.step == "sample":
        sample(cfg, args.n, args.seed)
    elif args.step == "score":
        score(cfg)
    elif args.step == "review":
        review(cfg)
    else:
        rejudge(cfg, args.version)


if __name__ == "__main__":
    main()
