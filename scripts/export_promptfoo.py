"""Export a small test-split slice as a promptfoo config (models x prompts matrix).

  python scripts/export_promptfoo.py --per-task 5
  npx promptfoo@latest eval -c promptfooconfig.yaml
  npx promptfoo@latest view            # side-by-side results in the browser

Deterministic tasks use JavaScript assertions; judged tasks use promptfoo's
llm-rubric with your judge model. In week 3 the same file becomes the CI gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from prl.config import ROOT, load_config
from prl.prompts import SYSTEM, TASK_TEMPLATES

MATH_JS = """const m = output.match(/####\\s*([-\\d.,]+)/);
if (!m) return false;
return Math.abs(parseFloat(m[1].replace(/,/g, '')) - {ref}) < 1e-6;"""

EXTRACT_JS = """const norm = s => s.toLowerCase().replace(/[^a-z0-9 ]/g, ' ').replace(/\\b(a|an|the)\\b/g, ' ').trim().split(/\\s+/);
const refs = {refs};
const out = norm(output);
return refs.some(r => {{ const rt = norm(r); const hit = rt.filter(t => out.includes(t)).length; return hit / rt.length >= 0.5; }});"""

RUBRIC = """Compare the output with this reference answer, which is correct:
<reference>{ref}</reference>
Pass if the output is factually consistent with the reference and covers its key points
(for summaries: accurate and covers the main facts; style does not matter). Fail otherwise."""


def provider(entry: dict, label: str, base_url: str, key_env: str, gen: dict) -> dict:
    return {
        "id": f"openai:chat:{entry['id']}",
        "label": label,
        "config": {"apiBaseUrl": base_url.rstrip("/"), "apiKeyEnvar": key_env,
                   "temperature": gen["temperature"], "max_tokens": gen["max_tokens"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "promptfooconfig.yaml"))
    args = ap.parse_args()

    cfg = load_config()
    api, gen = cfg["api"], cfg["generation"]
    items = [json.loads(l) for l in open(cfg["paths"]["eval_set"], encoding="utf-8") if l.strip()]

    counts: dict[str, int] = {}
    tests = []
    for it in items:
        if it["split"] != "test" or counts.get(it["task"], 0) >= args.per_task:
            continue
        counts[it["task"]] = counts.get(it["task"], 0) + 1
        prompt = SYSTEM + "\n\n" + TASK_TEMPLATES[it["task"]].format(**it["input"])
        if it["task"] == "math":
            assertion = {"type": "javascript", "value": MATH_JS.replace("{ref}", str(float(it["reference"])))}
        elif it["task"] == "extraction":
            assertion = {"type": "javascript", "value": EXTRACT_JS.format(refs=json.dumps(it["references"]))}
        else:
            assertion = {"type": "llm-rubric", "value": RUBRIC.format(ref=it["reference"])}
        tests.append({"description": f"{it['id']} ({it['task']})", "vars": {"prompt": prompt}, "assert": [assertion]})

    doc = {
        "description": "Pareto router: single-model baseline slice",
        "prompts": ["{{prompt}}"],
        "providers": [provider(e, tier, api["base_url"], api["api_key_env"], gen) for tier, e in cfg["models"].items()],
        "defaultTest": {"options": {"provider": provider(cfg["judge"], "judge", api["base_url"], api["api_key_env"],
                                                         {"temperature": 0, "max_tokens": 300})}},
        "tests": tests,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True, width=1000)
    print(f"Wrote {len(tests)} tests x {len(doc['providers'])} models to {args.out}")


if __name__ == "__main__":
    main()
