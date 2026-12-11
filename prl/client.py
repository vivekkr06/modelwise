"""Nebius Token Factory client (OpenAI-compatible) with a disk cache.

Every response is cached in SQLite, keyed on (model, messages, params). Re-running
an experiment costs nothing; only new (model, prompt) pairs hit the API. This is
what keeps the whole project inside the $30 credit.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


class CachedClient:
    def __init__(self, cfg: dict):
        load_dotenv()
        api = cfg["api"]
        key = os.environ.get(api["api_key_env"])
        if not key:
            raise SystemExit(f"Set {api['api_key_env']} in your environment or .env file.")
        self.client = OpenAI(
            base_url=api["base_url"],
            api_key=key,
            timeout=api.get("timeout_s", 120),
            max_retries=api.get("max_retries", 4),
        )
        db_path = Path(cfg["paths"]["cache_db"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, created REAL NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, value TEXT NOT NULL, created REAL NOT NULL)"
        )
        self.db.commit()
        self.lock = threading.Lock()

    @staticmethod
    def _key(model: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
        blob = json.dumps(
            {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def chat(self, model: str, messages: list[dict], temperature: float = 0.0, max_tokens: int = 512,
             item: dict | None = None) -> dict:
        """`item` is ignored here; it exists so MockClient shares this signature."""
        key = self._key(model, messages, temperature, max_tokens)
        with self.lock:
            row = self.db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        if row:
            out = json.loads(row[0])
            out["cached"] = True
            return out

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, max_tokens=max_tokens
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        usage = resp.usage
        out = {
            "text": resp.choices[0].message.content or "",
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "latency_ms": round(latency_ms, 1),
        }
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO cache (key, value, created) VALUES (?, ?, ?)",
                (key, json.dumps(out, ensure_ascii=False), time.time()),
            )
            self.db.commit()
        out["cached"] = False
        return out

    def embed(self, model: str, texts: list[str], batch: int = 32) -> tuple[list[list[float]], int]:
        """Embeddings with the same disk cache. Returns (vectors, new tokens billed)."""
        keys = [hashlib.sha256(f"{model}|{t}".encode("utf-8")).hexdigest() for t in texts]
        out: dict[str, list[float]] = {}
        with self.lock:
            for k in keys:
                row = self.db.execute("SELECT value FROM emb WHERE key = ?", (k,)).fetchone()
                if row:
                    out[k] = json.loads(row[0])
        todo = [(k, t) for k, t in zip(keys, texts) if k not in out]
        tokens = 0
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            resp = self.client.embeddings.create(model=model, input=[t for _, t in chunk])
            tokens += getattr(resp.usage, "prompt_tokens", 0) or 0
            with self.lock:
                for (k, _), d in zip(chunk, resp.data):
                    out[k] = d.embedding
                    self.db.execute("INSERT OR REPLACE INTO emb (key, value, created) VALUES (?, ?, ?)",
                                    (k, json.dumps(d.embedding), time.time()))
                self.db.commit()
        return [out[k] for k in keys], tokens
