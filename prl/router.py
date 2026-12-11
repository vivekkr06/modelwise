"""Routers: v0 rules by task type, v1 learned "will the small model pass?" classifier.

Both pick a tier ("small", "medium", ...) for an item before any model is called.
v1 sees only what a real router would see at request time: the prompt text and the task type.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from prl.prompts import task_messages

TASKS = ["math", "extraction", "summarisation", "open_qa"]


def prompt_text(item: dict) -> str:
    return task_messages(item)[1]["content"]


# ---------- v0: rules by task type ----------

@dataclass
class RuleRouter:
    """Per task, the cheapest tier whose train pass rate is within `tolerance` of the best tier's."""

    tiers: list[str]
    tolerance: float = 0.03
    table: dict[str, str] = field(default_factory=dict)
    train_rates: dict[str, dict[str, float]] = field(default_factory=dict)

    def fit(self, wide) -> "RuleRouter":
        for task, g in wide.groupby("task"):
            rates = {t: float(g[f"passed_{t}"].mean()) for t in self.tiers}
            best = max(rates.values())
            self.table[task] = next(t for t in self.tiers if rates[t] >= best - self.tolerance)
            self.train_rates[task] = rates
        return self

    def route(self, item: dict) -> str:
        return self.table.get(item["task"], self.tiers[-1])


# ---------- v1: learned classifier ----------

class LearnedRouter:
    """Predicts P(cheap tier passes) from prompt text + task type.

    Routes to `cheap` when that probability >= threshold, else to `fallback`.
    Raising the threshold sends more traffic to the fallback: higher quality, higher cost.
    """

    def __init__(self, cheap: str = "small", fallback: str = "medium", C: float = 1.0,
                 embeddings: dict[str, np.ndarray] | None = None):
        """`embeddings`: optional item_id -> prompt embedding, added as extra features."""
        self.cheap, self.fallback, self.C = cheap, fallback, C
        self.embeddings = embeddings
        self.threshold = 0.5
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
        self.clf = LogisticRegression(C=C, max_iter=5000)

    @staticmethod
    def _dense(items: list[dict]) -> np.ndarray:
        rows = []
        for it in items:
            text = prompt_text(it)
            onehot = [1.0 if it["task"] == t else 0.0 for t in TASKS]
            rows.append(onehot + [math.log1p(len(text.split())) / 10, text.count("$") / 10])
        return np.array(rows)

    def _features(self, items: list[dict], fit: bool = False):
        texts = [prompt_text(it) for it in items]
        sparse = self.vec.fit_transform(texts) if fit else self.vec.transform(texts)
        parts = [sparse, csr_matrix(self._dense(items))]
        if self.embeddings is not None:
            parts.append(csr_matrix(np.vstack([self.embeddings[it["id"]] for it in items])))
        return hstack(parts).tocsr()

    def fit(self, items: list[dict], cheap_passed: list[bool]) -> "LearnedRouter":
        X = self._features(items, fit=True)
        self.clf.fit(X, np.array(cheap_passed, dtype=int))
        return self

    def p_cheap_passes(self, items: list[dict]) -> np.ndarray:
        return self.clf.predict_proba(self._features(items))[:, 1]

    def route_many(self, items: list[dict], threshold: float | None = None) -> list[str]:
        t = self.threshold if threshold is None else threshold
        return [self.cheap if p >= t else self.fallback for p in self.p_cheap_passes(items)]

    def route(self, item: dict) -> str:
        return self.route_many([item])[0]
