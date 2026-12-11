"""Show what the judge actually replied, to debug judged tasks scoring 0%.

  python scripts/inspect_judge.py          # 5 judged rows with the judge's raw reply
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from prl.client import CachedClient
from prl.config import load_config
from prl.prompts import judge_messages
import json

cfg = load_config()
df = pd.read_json(cfg["paths"]["responses"], lines=True)
items = {json.loads(l)["id"]: json.loads(l) for l in open(cfg["paths"]["eval_set"], encoding="utf-8")}
judged = df[df["task"].isin(["summarisation", "open_qa"])].head(5)
client = CachedClient(cfg)
j = cfg["judge"]
for _, r in judged.iterrows():
    out = client.chat(j["id"], judge_messages(items[r["item_id"]], r["answer"]), 0.0, j.get("max_tokens", 2000))
    print(f"--- {r['item_id']} / {r['tier']}  score={r['judge_score']}  reason={r['judge_reason']}")
    print(f"model answer: {str(r['answer'])[:200]!r}")
    print(f"judge reply ({out['completion_tokens']} tokens): {out['text'][:600]!r}\n")
