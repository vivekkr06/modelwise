"""Week 2: train the routers on cached answers and compare them on the test split.

Usage:
  python scripts/train_router.py                        # small vs medium (default)
  python scripts/train_router.py --cheap small --fallback large
  python scripts/train_router.py --tolerance 0.02       # allow 2 pts below fallback quality on train
  python scripts/train_router.py --embed                # also test v1 + prompt embeddings (Qwen3-Embedding-8B)

No API calls (except --embed, which embeds the 300 prompts once, for well under a cent; cached).

How the v1 threshold is chosen, without peeking at test:
  5-fold cross-validated predictions on TRAIN -> the cheapest threshold whose train quality is within
  --tolerance of "always fallback" on train. That one threshold is then applied to TEST once.

Outputs (results/):
  router_summary.md       every policy on the test split, with a bootstrap check vs always-fallback
  router_frontier.png     cost vs quality: single models, random mix, v0, v1 curve + chosen point, oracle
  router_decisions.csv    per test item: v1 probability, route, and whether it passed
  router_v1.joblib        the trained v1 router (used by the demo in week 3)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from prl.config import load_config, routed_models
from prl.router import LearnedRouter, RuleRouter

GRID = np.round(np.linspace(0, 1, 101), 2)


def load(cfg: dict, tiers: list[str]) -> tuple[pd.DataFrame, dict]:
    items = {}
    with open(cfg["paths"]["eval_set"], encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items[it["id"]] = it
    resp = pd.read_json(cfg["paths"]["responses"], lines=True)
    resp = resp[resp["tier"].isin(tiers)]
    wide = resp.pivot_table(index="item_id", columns="tier", values=["passed", "cost_usd"], aggfunc="first")
    wide.columns = [f"{a.replace('_usd', '')}_{b}" for a, b in wide.columns]
    wide = wide.dropna().reset_index()
    for t in tiers:
        wide[f"passed_{t}"] = wide[f"passed_{t}"].astype(bool)
    wide["task"] = wide["item_id"].map(lambda i: items[i]["task"])
    wide["split"] = wide["item_id"].map(lambda i: items[i]["split"])
    return wide, items


def evaluate(df: pd.DataFrame, choice: list[str]) -> tuple[float, float]:
    passed = [df.iloc[i][f"passed_{c}"] for i, c in enumerate(choice)]
    cost = [df.iloc[i][f"cost_{c}"] for i, c in enumerate(choice)]
    return float(np.mean(passed)), float(np.mean(cost) * 1000)


def sweep(df: pd.DataFrame, probs: np.ndarray, cheap: str, fallback: str) -> pd.DataFrame:
    rows = []
    for t in GRID:
        choice = [cheap if p >= t else fallback for p in probs]
        q, c = evaluate(df, choice)
        rows.append({"threshold": t, "quality": q, "cost_per_1k": c, "share_cheap": choice.count(cheap) / len(choice)})
    return pd.DataFrame(rows)


def bootstrap(df: pd.DataFrame, choice: list[str], fallback: str, n: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over test items: router minus always-fallback."""
    rng = np.random.default_rng(seed)
    rp = np.array([df.iloc[i][f"passed_{c}"] for i, c in enumerate(choice)], dtype=float)
    rc = np.array([df.iloc[i][f"cost_{c}"] for i, c in enumerate(choice)])
    fp = df[f"passed_{fallback}"].to_numpy(dtype=float)
    fc = df[f"cost_{fallback}"].to_numpy()
    dq, saving = [], []
    for _ in range(n):
        idx = rng.integers(0, len(df), len(df))
        dq.append(rp[idx].mean() - fp[idx].mean())
        saving.append(1 - rc[idx].sum() / fc[idx].sum())
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {"dq": float(rp.mean() - fp.mean()), "dq_ci": q(dq),
            "saving": float(1 - rc.sum() / fc.sum()), "saving_ci": q(saving)}


def plot(points: dict, curve: pd.DataFrame, chosen: tuple, mix: tuple, out: Path, mock: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    blue, orange, gray = "#257de0", "#f47230", "#6b6b6b"
    ink, quiet, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.grid(color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=quiet, labelsize=9)

    # random mix between cheap and fallback: linear in cost, sampled so it curves correctly on a log axis
    (c0, q0), (c1, q1) = mix
    f = np.linspace(0, 1, 60)
    ax.plot(c0 + f * (c1 - c0), (q0 + f * (q1 - q0)) * 100, color=gray, linewidth=1.5, linestyle=(0, (4, 3)),
            label="Random mix of the two")

    ax.plot(curve["cost_per_1k"], curve["quality"] * 100, color=orange, linewidth=2, label="Learned router (v1), all thresholds")
    ax.scatter([chosen[0]], [chosen[1] * 100], s=90, color=orange, edgecolor="white", linewidth=2, zorder=5)
    ax.annotate(f"v1 chosen\n{chosen[1]:.0%}", (chosen[0], chosen[1] * 100), textcoords="offset points",
                xytext=(10, -22), fontsize=9, color=ink)

    for name, (c, q) in points.items():
        style = dict(s=70, edgecolor="white", linewidth=2, zorder=4)
        if name.startswith("perfect router"):
            ax.scatter([c], [q * 100], marker="D", color=gray, **style)
        elif name.startswith("v0 rules"):
            ax.scatter([c], [q * 100], marker="s", color=ink, **style)
        else:
            ax.scatter([c], [q * 100], color=blue, **style)
        off = (8, -22) if name.startswith("small") else (8, 6)
        ax.annotate(f"{name}\n{q:.0%}", (c, q * 100), textcoords="offset points", xytext=off, fontsize=8.5, color=ink)

    xs = [c for c, _ in points.values()] + list(curve["cost_per_1k"])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_xlim(min(xs) / 1.6, max(xs) * 2.4)
    ys = [q * 100 for _, q in points.values()] + list(curve["quality"] * 100)
    ax.set_ylim(max(0, min(ys) - 8), 102)
    ax.set_xlabel("Cost per 1,000 requests (USD, log scale)", color=quiet, fontsize=9)
    ax.set_ylabel("Pass rate, test split (%)", color=quiet, fontsize=9)
    ax.set_title("Routers vs single models, test split" + (" (MOCK DATA)" if mock else ""),
                 loc="left", fontsize=11, color=ink, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=quiet)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cheap", default="small")
    ap.add_argument("--fallback", default="medium")
    ap.add_argument("--tolerance", type=float, default=0.01, help="max train-quality drop vs always-fallback")
    ap.add_argument("--rule-tolerance", type=float, default=0.03)
    ap.add_argument("--embed", action="store_true", help="also train v1 with prompt embeddings")
    ap.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--mock", action="store_true", help="fake embeddings (with --embed)")
    args = ap.parse_args()

    cfg = load_config()
    tiers = list(routed_models(cfg))
    wide, items = load(cfg, tiers)
    mock = any(items[i].get("source") == "synthetic" for i in wide["item_id"])
    train = wide[wide["split"] == "train"].reset_index(drop=True)
    test = wide[wide["split"] == "test"].reset_index(drop=True)
    tr_items = [items[i] for i in train["item_id"]]
    te_items = [items[i] for i in test["item_id"]]
    cheap, fb = args.cheap, args.fallback
    print(f"train {len(train)} items, test {len(test)} items; routing {cheap} vs {fb}")

    # v0 rules
    # same candidates as v1 (cheap .. fallback), so the two routers are compared like for like
    v0_tiers = tiers[tiers.index(cheap): tiers.index(fb) + 1]
    v0 = RuleRouter(v0_tiers, tolerance=args.rule_tolerance).fit(train)

    target = train[f"passed_{fb}"].mean() - args.tolerance
    y = train[f"passed_{cheap}"].to_numpy()

    def fit_v1(emb):
        """Threshold from 5-fold cross-validated TRAIN predictions, then one fit on all of train."""
        cv_probs = np.zeros(len(train))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for a, b in skf.split(np.zeros(len(y)), y):
            r = LearnedRouter(cheap, fb, embeddings=emb).fit([tr_items[i] for i in a], y[a])
            cv_probs[b] = r.p_cheap_passes([tr_items[i] for i in b])
        ok = sweep(train, cv_probs, cheap, fb)
        ok = ok[ok["quality"] >= target]
        thr = float(ok["threshold"].min()) if len(ok) else 1.01
        model = LearnedRouter(cheap, fb, embeddings=emb).fit(tr_items, y)
        model.threshold = thr
        p = model.p_cheap_passes(te_items)
        return model, thr, p, [cheap if q >= thr else fb for q in p]

    v1, threshold, probs, v1_choice = fit_v1(None)
    test_curve = sweep(test, probs, cheap, fb)

    emb_result = None
    if args.embed:
        if args.mock:
            from prl.mock import MockClient

            client = MockClient(cfg)
        else:
            from prl.client import CachedClient

            client = CachedClient(cfg)
        all_items = tr_items + te_items
        from prl.router import prompt_text

        vecs, tokens = client.embed(args.embed_model, [prompt_text(it) for it in all_items])
        M = np.array(vecs, dtype=float)
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        emb = {it["id"]: M[i] for i, it in enumerate(all_items)}
        print(f"Embedded {len(all_items)} prompts ({tokens} new tokens billed).")
        v1e, thr_e, probs_e, v1e_choice = fit_v1(emb)
        emb_result = (thr_e, probs_e, v1e_choice)

    # policies on test
    pol = {}
    for t in tiers:
        pol[f"always {t}"] = evaluate(test, [t] * len(test))
    pol["v0 rules"] = evaluate(test, [v0.route(it) for it in te_items])
    pol["v1 learned"] = evaluate(test, v1_choice)
    if emb_result:
        pol["v1 + embeddings"] = evaluate(test, emb_result[2])
    # upper bound over the same candidates: the cheapest of cheap..fallback that passes, else fallback
    oracle = [next((t for t in v0_tiers if row[f"passed_{t}"]), fb) for _, row in test.iterrows()]
    pol["perfect router"] = evaluate(test, oracle)

    qc, cc = pol[f"always {cheap}"]
    qf, cf = pol[f"always {fb}"]
    q1, c1 = pol["v1 learned"]
    share = (c1 - cc) / (cf - cc) if cf != cc else 0
    mix_q = qc + share * (qf - qc)
    bs = bootstrap(test, v1_choice, fb)

    res = Path(cfg["paths"]["responses"]).parent
    joblib.dump(v1, res / "router_v1.joblib")
    pd.DataFrame({"item_id": test["item_id"], "task": test["task"], "p_cheap_passes": probs.round(3),
                  "route": v1_choice, "passed": [test.iloc[i][f"passed_{c}"] for i, c in enumerate(v1_choice)]}
                 ).to_csv(res / "router_decisions.csv", index=False)

    table = pd.DataFrame([{"policy": k, "pass_rate": q, "cost_per_1k_usd": c,
                           "cost_vs_" + fb: c / cf} for k, (q, c) in pol.items()])
    per_task = pd.DataFrame({"v1 share to " + cheap: pd.Series(v1_choice).eq(cheap).groupby(test["task"]).mean()})
    md = [
        "# Week 2 routers" + (" (MOCK DATA)" if mock else ""), "",
        f"Routing between **{cheap}** and **{fb}**. Test split: {len(test)} items. "
        f"v1 threshold {threshold:.2f}, picked on cross-validated train predictions "
        f"(target: train quality >= always-{fb} minus {args.tolerance:.0%}).", "",
        table.to_markdown(index=False, floatfmt=".3f"), "",
        "## v1 vs always-" + fb + " (paired bootstrap, 95% interval)", "",
        f"- Quality change: {bs['dq']:+.1%} (from {bs['dq_ci'][0]:+.1%} to {bs['dq_ci'][1]:+.1%})",
        f"- Cost saving: {bs['saving']:.0%} (from {bs['saving_ci'][0]:.0%} to {bs['saving_ci'][1]:.0%})",
        f"- A random mix at the same cost would score {mix_q:.1%}; v1 scores {q1:.1%}.", "",
    ]
    if emb_result:
        be = bootstrap(test, emb_result[2], fb)
        md += [f"**v1 + embeddings** (threshold {emb_result[0]:.2f}): quality {be['dq']:+.1%} "
               f"({be['dq_ci'][0]:+.1%} to {be['dq_ci'][1]:+.1%}), cost saving {be['saving']:.0%} "
               f"({be['saving_ci'][0]:.0%} to {be['saving_ci'][1]:.0%}).", ""]
    md += [
        "## v0 rule table (from train)", "",
        pd.DataFrame(v0.train_rates).T.assign(route=pd.Series(v0.table)).to_markdown(floatfmt=".2f"), "",
        "## Where v1 sends traffic (test)", "",
        per_task.to_markdown(floatfmt=".2f"),
    ]
    (res / "router_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    points = {}  # name -> (cost, quality); points that coincide share one label
    for k, (q, c) in pol.items():
        if k.startswith("v1"):
            continue
        name = k.replace("always ", "")
        same = next((n for n, (c2, q2) in points.items() if abs(c2 - c) <= 0.01 * c2 and abs(q2 - q) < 0.005), None)
        if same:
            points[f"{same} = {name}"] = points.pop(same)
        else:
            points[name] = (c, q)
    plot(points, test_curve, (c1, q1), ((cc, qc), (cf, qf)), res / "router_frontier.png", mock)
    print("\n".join(md))


if __name__ == "__main__":
    main()
