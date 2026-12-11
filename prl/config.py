"""Load config.yaml and resolve paths relative to the repo root."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, rel in cfg.get("paths", {}).items():
        cfg["paths"][key] = str(ROOT / rel)
    return cfg


def routed_models(cfg: dict) -> dict[str, dict]:
    """Tier name -> model entry, in config order (cheapest first)."""
    return dict(cfg["models"])


# Models Nebius announced for removal (Dec 2026). Keep in sync with scripts/list_models.py.
DEPRECATED = {
    "google/gemma-3-27b-it", "MiniMaxAI/MiniMax-M3", "NousResearch/Hermes-4-405B",
    "nvidia/nemotron-3-super-120b-a12b", "nvidia/Nemotron-3-Ultra-550b-a55b",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B", "zai-org/GLM-5.2",
}


def check_models_filled(cfg: dict, mock: bool) -> None:
    if mock:
        return
    used = [e["id"] for e in list(cfg["models"].values()) + [cfg["judge"]]]
    retiring = [m for m in used if m in DEPRECATED]
    if retiring:
        raise SystemExit(f"These models are being retired by Nebius; pick others in config.yaml: {retiring}")
    entries = list(cfg["models"].values()) + [cfg["judge"]]
    missing = [e["id"] for e in entries if str(e["id"]).startswith("TODO")]
    if missing:
        raise SystemExit(
            "config.yaml still has placeholder model IDs. "
            "Run `python scripts/list_models.py` and fill them in, or pass --mock."
        )


def cost_usd(entry: dict, prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * entry["price_in"] + completion_tokens * entry["price_out"]) / 1_000_000
