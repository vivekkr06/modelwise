"""Cascade step 1: ask a cheap verifier how confident it is in each small-model answer.

  python scripts/run_verifier.py                  # verifier = the small model (default, cheapest)
  python scripts/run_verifier.py --verifier medium
  python scripts/run_verifier.py --mock

Reads the cached small answers from results/responses.jsonl, so only verifier calls are new.
Output: results/verifier_<tier>.jsonl  {item_id, confidence 0-1 or null, cost_usd, latency_ms}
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

from prl.config import check_models_filled, cost_usd, load_config
from prl.prompts import parse_confidence, verify_messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="small", help="tier whose answers are checked")
    ap.add_argument("--verifier", default="small", help="tier that does the checking")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    check_models_filled(cfg, args.mock)
    entry = dict(cfg["models"][args.verifier])
    if args.mock:
        from prl.mock import MockClient

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from run_baselines import MOCK_PRICES

        if str(entry["id"]).startswith("TODO"):
            entry["id"] = f"mock-{args.verifier}"
        entry["price_in"], entry["price_out"] = MOCK_PRICES[args.verifier]
        for tier, e in cfg["models"].items():
            if str(e["id"]).startswith("TODO"):
                e["id"] = f"mock-{tier}"
        client = MockClient(cfg)
    else:
        from prl.client import CachedClient

        client = CachedClient(cfg)

    items = {}
    with open(cfg["paths"]["eval_set"], encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items[it["id"]] = it
    resp = pd.read_json(cfg["paths"]["responses"], lines=True)
    resp = resp[resp["tier"] == args.answers]

    def one(row):
        it = items[row["item_id"]]
        out = client.chat(entry["id"], verify_messages(it, row["answer"]), 0.0, args.max_tokens, item=it)
        return {"item_id": row["item_id"], "confidence": parse_confidence(out["text"]),
                "cost_usd": cost_usd(entry, out["prompt_tokens"], out["completion_tokens"]),
                "latency_ms": out["latency_ms"], "cached": out.get("cached", False)}

    rows, errors = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(one, r) for _, r in resp.iterrows()]
        for f in tqdm(as_completed(futs), total=len(futs)):
            try:
                rows.append(f.result())
            except Exception as exc:
                errors += 1
                tqdm.write(f"  error: {exc}")

    df = pd.DataFrame(rows).sort_values("item_id")
    out = Path(cfg["paths"]["responses"]).parent / f"verifier_{args.verifier}.jsonl"
    df.to_json(out, orient="records", lines=True)
    unread = int(df["confidence"].isna().sum())
    print(f"\nWrote {len(df)} verdicts to {out}. Cost ${df['cost_usd'].sum():.4f}. "
          f"Unreadable: {unread}. Errors: {errors}.")
    print("Mean confidence by task:")
    df["task"] = df["item_id"].map(lambda i: items[i]["task"])
    print(df.groupby("task")["confidence"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
