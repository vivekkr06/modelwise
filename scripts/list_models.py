"""List Token Factory text models with live prices, cheapest output first.

Usage:  python scripts/list_models.py [--filter qwen]

Copy the IDs and prices you pick into config.yaml (models.small/medium/large, judge).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
from dotenv import load_dotenv

from prl.config import load_config

# Announced by Nebius (Dec 2026) for removal ~20 Dec 2026. Don't build on these:
# results must still reproduce in week 3.
DEPRECATED = {
    "google/gemma-3-27b-it",
    "MiniMaxAI/MiniMax-M3",
    "NousResearch/Hermes-4-405B",
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/Nemotron-3-Ultra-550b-a55b",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B",
    "zai-org/GLM-5.2",
}


def _price(model: dict, *names: str) -> float | None:
    """Prices live in different fields depending on API version; look in the usual places."""
    pools = [model, model.get("pricing") or {}, model.get("price") or {}]
    for pool in pools:
        for n in names:
            v = pool.get(n)
            if v not in (None, ""):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="", help="substring to match in model id")
    ap.add_argument("--show-deprecated", action="store_true", help="include models being retired")
    ap.add_argument("--raw", action="store_true", help="print one raw model record to see its fields")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config()
    key = os.environ.get(cfg["api"]["api_key_env"])
    if not key:
        raise SystemExit(f"Set {cfg['api']['api_key_env']} first.")

    url = cfg["api"]["base_url"].rstrip("/") + "/models"
    r = httpx.get(url, params={"verbose": "true"}, headers={"Authorization": f"Bearer {key}"}, timeout=60)
    r.raise_for_status()
    models = r.json().get("data", [])
    if args.raw and models:
        import json

        print(json.dumps(models[0], indent=2))
        return

    rows = []
    for m in models:
        mid = m.get("id", "")
        if args.filter.lower() not in mid.lower():
            continue
        p_in = _price(m, "input", "prompt", "price_in", "input_price")
        p_out = _price(m, "output", "completion", "price_out", "output_price")
        if mid in DEPRECATED and not args.show_deprecated:
            continue
        rows.append((mid, p_in, p_out))

    # The API may quote $ per token. config.yaml wants $ per 1M tokens, so convert when every price is tiny.
    known = [v for _, a, b in rows for v in (a, b) if v]
    if known and max(known) < 0.01:
        rows = [(m, a * 1e6 if a is not None else None, b * 1e6 if b is not None else None) for m, a, b in rows]
        print("(API prices are per token; shown here converted to $ per 1M tokens)\n")
    rows.sort(key=lambda x: (x[2] is None, x[2] or 0))
    print(f"{'model id':70} {'in $/1M':>9} {'out $/1M':>9}")
    for mid, p_in, p_out in rows:
        f = lambda v: f"{v:9.4f}" if v is not None else "        ?"
        print(f"{mid:70} {f(p_in)} {f(p_out)}")
    print(f"\n{len(rows)} models. If prices show '?', run with --raw to see where the API puts them,")
    print("or read them from the Token Factory pricing page.")
    if rows and all(not p for _, _, p in rows):
        print("All prices are 0 or missing: run with --raw and paste one record, or read prices from the pricing page.")


if __name__ == "__main__":
    main()
