"""Offline mock client so the whole pipeline can be tested without credits.

Answers are deterministic per (model, prompt). Bigger tiers are right more often,
and harder tasks fail more often, so the mock produces a believable cost/quality
trade-off. Mock numbers are for testing the plumbing only, never for the README.
"""
from __future__ import annotations

import hashlib
import json
import re

# Probability a tier answers correctly, per task type.
SKILL = {
    "small": {"math": 0.45, "extraction": 0.80, "summarisation": 0.70, "open_qa": 0.65},
    "medium": {"math": 0.75, "extraction": 0.88, "summarisation": 0.85, "open_qa": 0.80},
    "large": {"math": 0.92, "extraction": 0.92, "summarisation": 0.90, "open_qa": 0.90},
}
TOKENS_PER_SECOND = {"small": 180, "medium": 90, "large": 40}
GOOD = "[mock-good]"


def _u(*parts: str) -> float:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


class MockClient:
    """Same interface as CachedClient.chat, plus the item context the mock needs."""

    def __init__(self, cfg: dict):
        self.tier_of = {e["id"]: tier for tier, e in cfg["models"].items()}
        self.judge_id = cfg["judge"]["id"]

    def chat(self, model, messages, temperature=0.0, max_tokens=512, item=None):
        prompt = json.dumps(messages)
        p_tokens = max(20, len(prompt) // 4)
        if messages and messages[0]["content"].startswith("You are reviewing a proposed answer"):
            # Mock verifier: noisy but informative, like a real self-check.
            content = messages[0]["content"]
            looks_right = GOOD in content or (item is not None and f"<answer>\n{item['reference']}" in content) \
                or (item is not None and f"#### {item['reference']}" in content)
            conf = (80 if looks_right else 45) + int(_u("v", prompt) * 30) - 15
            return {"text": json.dumps({"confidence": conf}), "prompt_tokens": p_tokens, "completion_tokens": 12,
                    "latency_ms": 400.0, "cached": False}
        if model == self.judge_id:
            score = 5 if GOOD in prompt else (2 if _u(model, prompt) < 0.85 else 4)
            text = json.dumps({"score": score, "reason": "mock judge"})
            return {"text": text, "prompt_tokens": p_tokens, "completion_tokens": 20, "latency_ms": 300.0, "cached": False}

        tier = self.tier_of.get(model, "medium")
        task = item["task"]
        correct = _u(model, item["id"]) < SKILL[tier][task]
        if task == "math":
            ans = item["reference"] if correct else str(int(float(re.sub(r"[^0-9.\-]", "", item["reference"]) or 0)) + 1)
            text = f"Working it out step by step.\n#### {ans}"
        elif task == "extraction":
            text = item["reference"] if correct else "not stated in the passage"
        else:
            text = (f"{GOOD} " if correct else "") + f"Mock {tier} answer for {item['id']}."
        c_tokens = {"small": 120, "medium": 160, "large": 220}[tier] if task != "extraction" else 12
        latency = 250 + c_tokens / TOKENS_PER_SECOND[tier] * 1000
        return {"text": text, "prompt_tokens": p_tokens, "completion_tokens": c_tokens,
                "latency_ms": round(latency, 1), "cached": False}

    def embed(self, model, texts, batch=32):
        import random

        vecs = []
        for t in texts:
            r = random.Random(hashlib.sha256(t.encode()).hexdigest())
            vecs.append([r.gauss(0, 1) for _ in range(64)])
        return vecs, sum(len(t) // 4 for t in texts)
