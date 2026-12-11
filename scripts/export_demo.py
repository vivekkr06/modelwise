"""Export what the hosted demo needs into demo_data/ (small enough to commit to GitHub).

  python scripts/export_demo.py

Run after train_router.py. Writes:
  demo_data/test_items.jsonl   test items: prompt, answers + pass/fail/cost/latency per model, v1 probability
  demo_data/meta.json          model IDs and prices, v1 threshold, task token limits
  demo_data/router_v1.joblib   the trained v1 router (live mode routes new prompts with it)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from prl.config import ROOT, load_config, routed_models
from prl.router import prompt_text

MAX_CHARS = 6000  # keep the repo small; long articles are cut for display only


def main() -> None:
    cfg = load_config()
    res = Path(cfg["paths"]["responses"]).parent
    model_path = res / "router_v1.joblib"
    if not model_path.exists():
        raise SystemExit("Run scripts/train_router.py first (it saves results/router_v1.joblib).")
    v1 = joblib.load(model_path)

    items = [json.loads(l) for l in open(cfg["paths"]["eval_set"], encoding="utf-8") if l.strip()]
    test = [it for it in items if it["split"] == "test"]
    resp = pd.read_json(cfg["paths"]["responses"], lines=True)
    probs = v1.p_cheap_passes(test)
    tiers = list(routed_models(cfg))

    out_dir = ROOT / "demo_data"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "test_items.jsonl", "w", encoding="utf-8") as f:
        for it, p in zip(test, probs):
            rows = resp[resp["item_id"] == it["id"]].set_index("tier")
            rec = {"id": it["id"], "task": it["task"], "source": it.get("source", ""),
                   "prompt": prompt_text(it)[:MAX_CHARS], "reference": str(it["reference"])[:MAX_CHARS],
                   "p_small_passes": round(float(p), 4), "models": {}}
            for t in tiers:
                if t in rows.index:
                    r = rows.loc[t]
                    rec["models"][t] = {"answer": str(r["answer"])[:MAX_CHARS], "passed": bool(r["passed"]),
                                        "cost_usd": float(r["cost_usd"]), "latency_ms": float(r["latency_ms"]),
                                        "detail": str(r.get("detail", ""))}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    gen = cfg["generation"]
    meta = {
        "models": {t: {k: e[k] for k in ("id", "price_in", "price_out")} for t, e in cfg["models"].items()},
        "judge": cfg["judge"]["id"],
        "cheap": v1.cheap, "fallback": v1.fallback, "threshold": v1.threshold,
        "max_tokens": gen["max_tokens"], "max_tokens_by_task": gen.get("max_tokens_by_task", {}),
        "n_test": len(test),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copy(model_path, out_dir / "router_v1.joblib")
    size = sum(p.stat().st_size for p in out_dir.iterdir()) / 1e6
    print(f"Exported {len(test)} test items to {out_dir} ({size:.1f} MB). Commit this folder.")


if __name__ == "__main__":
    main()
