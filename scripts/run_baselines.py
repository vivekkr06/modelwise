"""Week 1 baselines: run every routed model on every prompt, grade, and summarise.

Usage:
  python scripts/run_baselines.py                      # all models, all items
  python scripts/run_baselines.py --limit 5            # 5 items per task: cheap smoke test
  python scripts/run_baselines.py --tiers small,large  # subset of models
  python scripts/run_baselines.py --mock               # offline, no credits

Outputs (results/):
  responses.jsonl          one row per (item, model): answer, grade, tokens, cost, latency
  baseline_summary.csv     pass rate, cost and latency per model and split
  baseline_by_task.csv     pass rate per model x task (test split)
  baseline_summary.md      the same tables, ready for the README
  pareto_single_models.png cost vs quality on the test split, with the routing "oracle"

Responses for both splits are kept: the router trains on `train`, every reported number uses `test`.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from tqdm import tqdm

from prl.config import check_models_filled, cost_usd, load_config, routed_models
from prl.grading import JUDGE_TASKS, grade_deterministic
from prl.prompts import judge_messages, parse_judge, task_messages

# Illustrative prices used only with --mock, so the mock chart has a cost axis.
MOCK_PRICES = {"small": (0.05, 0.10), "medium": (0.20, 0.60), "large": (1.00, 3.00), "judge": (0.50, 1.50)}


def load_items(path: str, limit: int | None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if limit:
        per_task: dict[str, int] = {}
        kept = []
        for it in items:
            if per_task.get(it["task"], 0) < limit:
                kept.append(it)
                per_task[it["task"]] = per_task.get(it["task"], 0) + 1
        items = kept
    return items


def run_one(client, cfg: dict, tier: str, entry: dict, item: dict) -> dict:
    gen = cfg["generation"]
    max_tokens = gen.get("max_tokens_by_task", {}).get(item["task"], gen["max_tokens"])
    out = client.chat(entry["id"], task_messages(item), gen["temperature"], max_tokens, item=item)
    answer = out["text"]
    row = {
        "item_id": item["id"], "task": item["task"], "split": item["split"],
        "tier": tier, "model": entry["id"], "answer": answer,
        "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
        "cost_usd": cost_usd(entry, out["prompt_tokens"], out["completion_tokens"]),
        "latency_ms": out["latency_ms"], "cached": out["cached"],
        "judge_score": None, "judge_reason": None, "judge_cost_usd": 0.0,
    }
    if item["task"] in JUDGE_TASKS:
        j = cfg["judge"]
        jout = client.chat(j["id"], judge_messages(item, answer, j.get("prompt_version", "v1")), 0.0, j.get("max_tokens", 2000), item=item)
        score, reason = parse_judge(jout["text"])
        row.update(
            judge_score=score, judge_reason=reason,
            judge_cost_usd=cost_usd(j, jout["prompt_tokens"], jout["completion_tokens"]),
            passed=bool(score is not None and score >= j["pass_threshold"]),
            score=(score - 1) / 4 if score else 0.0,
            detail=f"judge={score}",
        )
    else:
        passed, score, detail = grade_deterministic(item, answer)
        row.update(passed=passed, score=score, detail=detail)
    return row


def summarise(df: pd.DataFrame, tiers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (tier, split), g in df.groupby(["tier", "split"]):
        rows.append({
            "tier": tier, "split": split, "n": len(g),
            "pass_rate": g["passed"].mean(),
            "cost_per_1k_requests_usd": g["cost_usd"].mean() * 1000,
            "total_cost_usd": g["cost_usd"].sum(),
            "latency_p50_ms": g["latency_ms"].median(),
            "latency_p95_ms": g["latency_ms"].quantile(0.95),
        })
    summary = pd.DataFrame(rows)
    summary["tier"] = pd.Categorical(summary["tier"], tiers, ordered=True)
    summary = summary.sort_values(["split", "tier"]).reset_index(drop=True)
    test = df[df["split"] == "test"]
    by_task = test.pivot_table(index="tier", columns="task", values="passed", aggfunc="mean", observed=False)
    by_task = by_task.reindex([t for t in tiers if t in by_task.index])
    return summary, by_task


def oracle(df: pd.DataFrame, tiers: list[str]) -> dict:
    """Best possible router: per item, the cheapest tier that passes (else the largest)."""
    test = df[df["split"] == "test"]
    costs, passes = [], []
    for _, g in test.groupby("item_id"):
        g = g.set_index("tier")
        pick = next((t for t in tiers if t in g.index and g.loc[t, "passed"]), tiers[-1])
        costs.append(g.loc[pick, "cost_usd"])
        passes.append(bool(g.loc[pick, "passed"]))
    return {"pass_rate": sum(passes) / len(passes), "cost_per_1k": 1000 * sum(costs) / len(costs)}


def plot(summary: pd.DataFrame, orc: dict, out: Path, mock: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange = "#257de0", "#f47230"
    ink, quiet, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    t = summary[summary["split"] == "test"].sort_values("cost_per_1k_requests_usd")

    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=200)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.grid(color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=quiet, labelsize=9)

    x, y = t["cost_per_1k_requests_usd"], t["pass_rate"] * 100
    # Random mixes are linear in cost, so sample each segment in linear space (it curves on a log axis).
    xl, yl = list(x), list(y)
    mx, my = [], []
    for i in range(len(xl) - 1):
        for k in range(51):
            f = k / 50
            mx.append(xl[i] + f * (xl[i + 1] - xl[i]))
            my.append(yl[i] + f * (yl[i + 1] - yl[i]))
    ax.plot(mx, my, color=blue, linewidth=2, linestyle=(0, (4, 3)), zorder=2)
    ax.scatter(x, y, s=70, color=blue, edgecolor="white", linewidth=2, zorder=3, label="Single model")
    for xi, yi, name in zip(x, y, t["tier"].astype(str)):
        ax.annotate(f"{name}\n{yi:.0f}%", (xi, yi), textcoords="offset points", xytext=(8, -16),
                    fontsize=9, color=ink)
    ax.scatter([orc["cost_per_1k"]], [orc["pass_rate"] * 100], s=80, marker="D", color=orange,
               edgecolor="white", linewidth=2, zorder=4, label="Perfect router (upper bound)")
    ax.annotate(f"perfect router\n{orc['pass_rate'] * 100:.0f}%", (orc["cost_per_1k"], orc["pass_rate"] * 100),
                textcoords="offset points", xytext=(10, -16), fontsize=9, color=ink)

    ax.set_xlabel("Cost per 1,000 requests (USD, log scale)", color=quiet, fontsize=9)
    ax.set_ylabel("Pass rate, test split (%)", color=quiet, fontsize=9)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    xs = list(x) + [orc["cost_per_1k"]]
    ax.set_xlim(min(xs) / 1.6, max(xs) * 2.2)
    ax.set_ylim(max(0, y.min() - 15), 102)
    title = "Cost vs quality per model, test split"
    ax.set_title(title + (" (MOCK DATA)" if mock else ""), loc="left", fontsize=11, color=ink, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=quiet)
    note = "Dashed line: random mixes of two models. Perfect router picks the cheapest model that passes each item."
    fig.text(0.01, 0.01, note, fontsize=7.5, color=quiet)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="max items per task")
    ap.add_argument("--tiers", default=None, help="comma-separated, e.g. small,large")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config()
    check_models_filled(cfg, args.mock)
    models = routed_models(cfg)
    if args.mock:
        for tier, e in list(models.items()) + [("judge", cfg["judge"])]:
            if str(e["id"]).startswith("TODO"):
                e["id"] = f"mock-{tier}"
            e["price_in"], e["price_out"] = MOCK_PRICES[tier]
        from prl.mock import MockClient

        client = MockClient(cfg)
    else:
        from prl.client import CachedClient

        client = CachedClient(cfg)

    tiers = [t for t in models if not args.tiers or t in args.tiers.split(",")]
    items = load_items(cfg["paths"]["eval_set"], args.limit)
    jobs = [(t, models[t], it) for t in tiers for it in items]
    print(f"{len(items)} items x {len(tiers)} models = {len(jobs)} calls (+ judge calls for judged tasks)")

    rows, errors = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, client, cfg, t, e, it): (t, it["id"]) for t, e, it in jobs}
        for f in tqdm(as_completed(futs), total=len(futs)):
            try:
                rows.append(f.result())
            except Exception as exc:  # keep going; failed calls are retried on the next run
                errors += 1
                tier, iid = futs[f]
                tqdm.write(f"  error {tier}/{iid}: {exc}")

    df = pd.DataFrame(rows).sort_values(["item_id", "tier"])
    res = Path(cfg["paths"]["responses"]).parent
    res.mkdir(parents=True, exist_ok=True)
    df.to_json(cfg["paths"]["responses"], orient="records", lines=True, force_ascii=False)

    summary, by_task = summarise(df, tiers)
    summary.to_csv(res / "baseline_summary.csv", index=False)
    by_task.to_csv(res / "baseline_by_task.csv")

    judged = df[df["task"].isin(JUDGE_TASKS)]
    unparsed = int(judged["judge_score"].isna().sum()) if len(judged) else 0
    if unparsed:
        print(f"\nWARNING: {unparsed} of {len(judged)} judge replies had no readable score, so they count as fails.")
        print("Check them:  python scripts/inspect_judge.py")

    has_test = (df["split"] == "test").any()
    orc = oracle(df, tiers) if has_test else None
    spend = df["cost_usd"].sum() + df["judge_cost_usd"].sum()
    fresh = (~df["cached"]).sum()

    md = ["# Week 1 baselines" + (" (MOCK DATA)" if args.mock else ""), ""]
    md += ["## Per model", "", summary.to_markdown(index=False, floatfmt=".3f"), ""]
    if has_test:
        md += ["## Pass rate by task (test split)", "", by_task.to_markdown(floatfmt=".2f"), ""]
        md += [f"Perfect-router upper bound (test): pass rate {orc['pass_rate']:.1%}, "
               f"cost ${orc['cost_per_1k']:.3f} per 1,000 requests.", ""]
    md += [f"Cost of all calls in this table (models + judge, cached or not): ${spend:.4f}. "
           f"Model calls not served from cache this run: {fresh}. Errors: {errors}."]
    (res / "baseline_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    if has_test and len(tiers) > 1:
        plot(summary, orc, res / "pareto_single_models.png", args.mock)

    print("\n" + "\n".join(md))
    if errors:
        print(f"\n{errors} calls failed. Re-run the same command: cached calls are free, only failures retry.")


if __name__ == "__main__":
    main()
