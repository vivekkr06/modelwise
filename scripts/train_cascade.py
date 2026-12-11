"""Week 2, v2 cascade: answer with the small model first, escalate to medium only when in doubt.

Unlike v1 (which guesses from the prompt), the cascade looks at the small model's actual answer.

  v2a  free signals only: truncated?, final answer present?, answer length vs task  (no extra calls)
  v2b  free signals + a verifier's confidence      (run scripts/run_verifier.py first)

Prerequisites: run_baselines.py (cached answers) and, for v2b, run_verifier.py. No new model calls here.

  python scripts/train_cascade.py
  python scripts/train_cascade.py --verifier medium     # if you ran run_verifier.py --verifier medium

Cost of a cascade request = small answer + verifier (v2b) + medium answer if escalated.
Threshold chosen like v1: cross-validated on TRAIN, cheapest one within --tolerance of always-medium.

Outputs (results/): cascade_summary.md, cascade_frontier.png, cascade_decisions.csv
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from prl.config import load_config, routed_models
from prl.router import TASKS, LearnedRouter
from train_router import GRID, load

BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6b6b6b"


def signals(cfg: dict, resp: pd.DataFrame, items: dict, cheap: str) -> pd.DataFrame:
    """Free signals from the cheap model's own answer."""
    gen = cfg["generation"]
    r = resp[resp["tier"] == cheap].set_index("item_id")
    rows = []
    for iid, row in r.iterrows():
        task = items[iid]["task"]
        limit = gen.get("max_tokens_by_task", {}).get(task, gen["max_tokens"])
        ans = str(row["answer"] or "")
        words = len(ans.split())
        rows.append({
            "item_id": iid,
            "truncated": float(row["completion_tokens"] >= limit - 2),
            "log_words": math.log1p(words) / 5,
            "no_final": float(task == "math" and not re.search(r"####|\\boxed\{", ans)),
            "verbose_extraction": float(task == "extraction" and words > 8),
            "long_summary": float(task == "summarisation" and words > 75),
            "empty": float(words == 0),
        })
    return pd.DataFrame(rows).set_index("item_id")


def feature_matrix(df: pd.DataFrame, use_verifier: bool) -> np.ndarray:
    cols = ["truncated", "log_words", "no_final", "verbose_extraction", "long_summary", "empty"]
    X = [df[f"task_{t}"].to_numpy() for t in TASKS] + [df[c].to_numpy() for c in cols]
    if use_verifier:
        conf = df["confidence"].fillna(0.5).to_numpy()
        X += [conf, df["confidence"].isna().astype(float).to_numpy()]
        X += [conf * df[f"task_{t}"].to_numpy() for t in TASKS]  # each task gets its own trust in the verifier
    return np.column_stack(X)


def outcome(df: pd.DataFrame, accept: np.ndarray, cheap: str, fb: str, use_verifier: bool) -> dict:
    passed = np.where(accept, df[f"passed_{cheap}"], df[f"passed_{fb}"]).astype(float)
    cost = df[f"cost_{cheap}"].to_numpy() + np.where(accept, 0, df[f"cost_{fb}"].to_numpy())
    lat = df[f"latency_{cheap}"].to_numpy() + np.where(accept, 0, df[f"latency_{fb}"].to_numpy())
    if use_verifier:
        cost = cost + df["verifier_cost"].to_numpy()
        lat = lat + df["verifier_latency"].to_numpy()
    return {"passed": passed, "cost": cost, "latency": lat,
            "quality": passed.mean(), "cost_per_1k": cost.mean() * 1000, "escalated": 1 - accept.mean(),
            "latency_p50": float(np.median(lat)), "latency_p95": float(np.percentile(lat, 95))}


def cv_probs(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        p[b] = LogisticRegression(max_iter=5000).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    return p


def pick_threshold(df, probs, cheap, fb, use_verifier, target) -> float:
    for t in GRID:  # ascending: first hit = most traffic kept on cheap = cheapest
        if outcome(df, probs >= t, cheap, fb, use_verifier)["quality"] >= target:
            return float(t)
    return 1.01


def bootstrap(a: dict, base_passed: np.ndarray, base_cost: np.ndarray, n=2000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    dq, sv = [], []
    for _ in range(n):
        i = rng.integers(0, len(base_cost), len(base_cost))
        dq.append(a["passed"][i].mean() - base_passed[i].mean())
        sv.append(1 - a["cost"][i].sum() / base_cost[i].sum())
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return {"dq": a["passed"].mean() - base_passed.mean(), "dq_ci": ci(dq),
            "saving": 1 - a["cost"].sum() / base_cost.sum(), "saving_ci": ci(sv)}


def plot(points, curves, chosen, mix, out, mock):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    ink, quiet, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(7.4, 5), dpi=200)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.grid(color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=quiet, labelsize=9)

    (c0, q0), (c1, q1) = mix
    f = np.linspace(0, 1, 60)
    ax.plot(c0 + f * (c1 - c0), (q0 + f * (q1 - q0)) * 100, color=GRAY, lw=1.5, ls=(0, (4, 3)),
            label="Random mix, small/medium")
    for name, (curve, color) in curves.items():
        ax.plot(curve["cost_per_1k"], curve["quality"] * 100, color=color, lw=2, label=name)
    for name, (c, q, color) in chosen.items():
        ax.scatter([c], [q * 100], s=85, color=color, edgecolor="white", linewidth=2, zorder=5)
        off = {"v1": (10, -16), "v2a": (10, 10), "v2b": (10, -16)}.get(name, (10, -16))
        ax.annotate(f"{name} {q:.0%}", (c, q * 100), textcoords="offset points", xytext=off, fontsize=8.5,
                    color=ink, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
    for name, (c, q) in points.items():
        mk = "D" if name.startswith("perfect") else "o"
        ax.scatter([c], [q * 100], s=65, marker=mk, color=GRAY if mk == "D" else BLUE, edgecolor="white", linewidth=2, zorder=4)
        off = {"small": (8, -24), "medium": (-58, 4)}.get(name, (8, 6))
        ax.annotate(f"{name}\n{q:.0%}", (c, q * 100), textcoords="offset points", xytext=off, fontsize=8.5,
                    color=ink, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)

    xs = [c for c, _ in points.values()] + [v for cu, _ in curves.values() for v in cu["cost_per_1k"]]
    ys = [q * 100 for _, q in points.values()] + [v * 100 for cu, _ in curves.values() for v in cu["quality"]]
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_xlim(min(xs) / 1.6, max(xs) * 2.4)
    ax.set_ylim(max(0, min(ys) - 6), 102)
    ax.set_xlabel("Cost per 1,000 requests (USD, log scale)", color=quiet, fontsize=9)
    ax.set_ylabel("Pass rate, test split (%)", color=quiet, fontsize=9)
    ax.set_title("Cascade vs learned router, test split" + (" (MOCK DATA)" if mock else ""),
                 loc="left", fontsize=11, color=ink, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=quiet)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cheap", default="small")
    ap.add_argument("--fallback", default="medium")
    ap.add_argument("--verifier", default="small", help="which run_verifier.py output to use")
    ap.add_argument("--tolerance", type=float, default=0.01)
    args = ap.parse_args()
    cheap, fb = args.cheap, args.fallback

    cfg = load_config()
    tiers = list(routed_models(cfg))
    wide, items = load(cfg, tiers)
    mock = any(items[i].get("source") == "synthetic" for i in wide["item_id"])
    res = Path(cfg["paths"]["responses"]).parent
    resp = pd.read_json(cfg["paths"]["responses"], lines=True)
    lat = resp.pivot_table(index="item_id", columns="tier", values="latency_ms", aggfunc="first")
    for t in tiers:
        wide[f"latency_{t}"] = wide["item_id"].map(lat[t])
    for t in TASKS:
        wide[f"task_{t}"] = (wide["task"] == t).astype(float)
    wide = wide.join(signals(cfg, resp, items, cheap), on="item_id")

    vpath = res / f"verifier_{args.verifier}.jsonl"
    has_verifier = vpath.exists()
    if has_verifier:
        v = pd.read_json(vpath, lines=True).set_index("item_id")
        wide["confidence"] = wide["item_id"].map(v["confidence"])
        wide["verifier_cost"] = wide["item_id"].map(v["cost_usd"]).fillna(0)
        wide["verifier_latency"] = wide["item_id"].map(v["latency_ms"]).fillna(0)
    else:
        print(f"No {vpath.name}: running v2a only. Run scripts/run_verifier.py for v2b.")

    train = wide[wide["split"] == "train"].reset_index(drop=True)
    test = wide[wide["split"] == "test"].reset_index(drop=True)
    y = train[f"passed_{cheap}"].to_numpy().astype(int)
    target = train[f"passed_{fb}"].mean() - args.tolerance
    base = outcome(test, np.zeros(len(test), bool), cheap, fb, False)  # accept nothing, no verifier = always fb
    base["cost"] = test[f"cost_{fb}"].to_numpy()
    base["latency"] = test[f"latency_{fb}"].to_numpy()

    variants = {"v2a signals": False} | ({"v2b + verifier": True} if has_verifier else {})
    colors = {"v2a signals": YELLOW, "v2b + verifier": AQUA}
    results, curves, chosen_pts, decisions = {}, {}, {}, pd.DataFrame({"item_id": test["item_id"], "task": test["task"]})
    for name, use_v in variants.items():
        Xtr, Xte = feature_matrix(train, use_v), feature_matrix(test, use_v)
        t = pick_threshold(train, cv_probs(Xtr, y), cheap, fb, use_v, target)
        p_te = LogisticRegression(max_iter=5000).fit(Xtr, y).predict_proba(Xte)[:, 1]
        o = outcome(test, p_te >= t, cheap, fb, use_v)
        o["threshold"] = t
        o["bs"] = bootstrap(o, base["passed"], base["cost"])
        results[name] = o
        curves[name] = (pd.DataFrame([{"cost_per_1k": (oo := outcome(test, p_te >= g, cheap, fb, use_v))["cost_per_1k"],
                                       "quality": oo["quality"]} for g in GRID]), colors[name])
        chosen_pts[name.split()[0]] = (o["cost_per_1k"], o["quality"], colors[name])
        decisions[f"{name.split()[0]}_p_accept"] = p_te.round(3)
        decisions[f"{name.split()[0]}_escalated"] = p_te < t

    # v1 for comparison (prompt-only), same threshold procedure as train_router.py
    tr_items, te_items = [items[i] for i in train["item_id"]], [items[i] for i in test["item_id"]]
    p_cv = np.zeros(len(train))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
        p_cv[b] = LearnedRouter(cheap, fb).fit([tr_items[i] for i in a], y[a]).p_cheap_passes([tr_items[i] for i in b])

    def v1_out(df, probs, thr):  # v1 calls only one model: no "small first" cost
        pick_cheap = probs >= thr
        passed = np.where(pick_cheap, df[f"passed_{cheap}"], df[f"passed_{fb}"]).astype(float)
        cost = np.where(pick_cheap, df[f"cost_{cheap}"], df[f"cost_{fb}"])
        lt = np.where(pick_cheap, df[f"latency_{cheap}"], df[f"latency_{fb}"])
        return {"passed": passed, "cost": cost, "quality": passed.mean(), "cost_per_1k": cost.mean() * 1000,
                "escalated": float("nan"), "latency_p50": float(np.median(lt)), "latency_p95": float(np.percentile(lt, 95))}

    t1 = next((float(g) for g in GRID if v1_out(train, p_cv, g)["quality"] >= target), 1.01)
    p1 = LearnedRouter(cheap, fb).fit(tr_items, y).p_cheap_passes(te_items)
    o1 = v1_out(test, p1, t1)
    o1["threshold"] = t1
    o1["bs"] = bootstrap(o1, base["passed"], base["cost"])
    results = {"v1 prompt-only": o1} | results
    curves = {"v1 prompt-only": (pd.DataFrame([v1_out(test, p1, g) for g in GRID])[["cost_per_1k", "quality"]], ORANGE)} | curves
    chosen_pts = {"v1": (o1["cost_per_1k"], o1["quality"], ORANGE)} | chosen_pts

    points = {}
    for t in tiers:
        points[t] = (test[f"cost_{t}"].mean() * 1000, test[f"passed_{t}"].mean())
    orc = [cheap if r[f"passed_{cheap}"] else fb for _, r in test.iterrows()]
    points["perfect router"] = (np.mean([test.iloc[i][f"cost_{c}"] for i, c in enumerate(orc)]) * 1000,
                                np.mean([test.iloc[i][f"passed_{c}"] for i, c in enumerate(orc)]))

    rows = [{"policy": f"always {t}", "pass_rate": points[t][1], "cost_per_1k_usd": points[t][0],
             "cost_vs_" + fb: points[t][0] / points[fb][0], "escalated": None,
             "latency_p50_ms": test[f"latency_{t}"].median(), "latency_p95_ms": test[f"latency_{t}"].quantile(0.95)}
            for t in tiers]
    for name, o in results.items():
        rows.append({"policy": name, "pass_rate": o["quality"], "cost_per_1k_usd": o["cost_per_1k"],
                     "cost_vs_" + fb: o["cost_per_1k"] / points[fb][0], "escalated": o["escalated"],
                     "latency_p50_ms": o["latency_p50"], "latency_p95_ms": o["latency_p95"]})
    rows.append({"policy": "perfect router", "pass_rate": points["perfect router"][1],
                 "cost_per_1k_usd": points["perfect router"][0],
                 "cost_vs_" + fb: points["perfect router"][0] / points[fb][0]})
    table = pd.DataFrame(rows)

    md = ["# Week 2 cascade" + (" (MOCK DATA)" if mock else ""), "",
          f"Cheap model **{cheap}**, fallback **{fb}**" + (f", verifier **{args.verifier}**" if has_verifier else "")
          + f". Test split: {len(test)} items. Thresholds picked on cross-validated train predictions "
            f"(target: train quality >= always-{fb} minus {args.tolerance:.0%}).", "",
          table.to_markdown(index=False, floatfmt=".3f"), "",
          f"## Against always-{fb} (paired bootstrap, 95% interval)", ""]
    for name, o in results.items():
        b = o["bs"]
        md.append(f"- **{name}** (threshold {o['threshold']:.2f}): quality {b['dq']:+.1%} "
                  f"({b['dq_ci'][0]:+.1%} to {b['dq_ci'][1]:+.1%}), cost saving {b['saving']:.0%} "
                  f"({b['saving_ci'][0]:.0%} to {b['saving_ci'][1]:.0%})")
    md += ["", "## Escalation rate by task (test)", ""]
    esc = {n.split()[0]: decisions[f"{n.split()[0]}_escalated"].groupby(decisions["task"]).mean() for n in variants}
    md.append(pd.DataFrame(esc).to_markdown(floatfmt=".2f"))
    if has_verifier:
        tv = train.dropna(subset=["confidence"])
        md += ["", "## Is the verifier informative? (train)", "",
               f"Mean confidence when {cheap} passed: {tv[tv[f'passed_{cheap}']]['confidence'].mean():.2f}; "
               f"when it failed: {tv[~tv[f'passed_{cheap}']]['confidence'].mean():.2f}. "
               f"Unreadable verdicts: {int(wide['confidence'].isna().sum())}."]

    (res / "cascade_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    decisions.to_csv(res / "cascade_decisions.csv", index=False)
    plot(points, curves, chosen_pts, (points[cheap], points[fb]), res / "cascade_frontier.png", mock)
    print("\n".join(md))


if __name__ == "__main__":
    main()
