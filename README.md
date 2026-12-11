# Pareto Router

Route each LLM request to the **cheapest model that still clears the quality bar**, and prove it with evals.

Most requests don't need the biggest model, but teams send them there anyway because nobody measures which ones do.
This project measures it: every routing decision is graded, traced and plotted as a cost–quality frontier.

> Status: **Week 1 — data and baselines.** Router (week 2) and hosted demo (week 3) to follow.

![Cost vs quality per model](results/pareto_single_models.png)

## How it works

| Step | What happens |
| --- | --- |
| Eval set | ~300 public prompts across four task types, split 70/30 train/test |
| Models | 3 open-weight models of different size on Nebius Token Factory (small, medium, large) |
| Grading | Exact match for maths, token F1 for extraction, an LLM judge for summaries and open Q&A |
| Judge check | The judge is compared with 50 hand labels before any judged number is trusted (target ≥ 85%) |
| Frontier | Cost per 1,000 requests vs pass rate, plus the "perfect router" upper bound |

| Task | Source | Count | Graded by |
| --- | --- | --- | --- |
| Maths | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), levels 4–5, whole-number answers | 80 | final number, exact match |
| Extraction | [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) distractor, hard, multi-hop | 80 | token F1 ≥ 0.5 |

The first baseline used GSM8K and SQuAD. Every model scored 96–100% on both, so they
couldn't separate the models and were swapped for harder sets.
| Summarisation | [CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail) | 80 | LLM judge ≥ 4/5 |
| Open Q&A | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (open_qa) | 60 | LLM judge ≥ 4/5 |

## Week 1 runbook

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add your NEBIUS_API_KEY

# 0. Try the whole pipeline offline first (no credits, fake data)
python scripts/build_dataset.py --synthetic
python scripts/run_baselines.py --mock

# 1. Pick models: prints Token Factory models with live prices
python scripts/list_models.py
#    -> fill models.small / medium / large and judge in config.yaml (IDs + $/1M prices)

# 2. Build the real eval set
python scripts/build_dataset.py

# 3. Smoke test: 5 items per task, all models (cents)
python scripts/run_baselines.py --limit 5

# 4. Full baselines (cached: re-runs are free)
python scripts/run_baselines.py

# 5. Calibrate the judge
python scripts/judge_calibration.py sample   # fill human_pass (1/0) in results/judge_labels.csv
python scripts/judge_calibration.py score

# 6. Same slice in promptfoo, for the side-by-side viewer (and the CI gate later)
python scripts/export_promptfoo.py --per-task 5
npx promptfoo@latest eval -c promptfooconfig.yaml && npx promptfoo@latest view
```

Week 1 is done when `results/baseline_summary.md`, `results/pareto_single_models.png` and
`results/judge_agreement.md` exist from real runs and judge agreement is at least 85%.

## Week 2 — routers

```bash
pip install -r requirements.txt          # adds scikit-learn
python scripts/train_router.py           # small vs medium; no API calls, uses cached answers
```

| Router | How it decides |
| --- | --- |
| v0 rules | Per task type, the cheapest model whose train pass rate is within 3 pts of the best |
| v1 learned | Logistic regression on the prompt (TF-IDF words + task type + length) predicts "will the small model pass?"; small if yes, medium if not |

The v1 threshold is chosen on cross-validated **train** predictions (cheapest threshold that keeps train
quality within 1 pt of always-medium), then applied to test once. The summary reports a paired bootstrap
against always-medium and the score a random mix would get at the same cost: a router that can't beat
the random mix isn't adding anything.

### v2 cascade

```bash
python scripts/run_verifier.py           # small model rates its own answers 0-100 (cached; a few cents)
python scripts/train_cascade.py          # v2a free signals vs v2b signals + verifier, against v1
python scripts/train_router.py --embed   # optional: v1 with prompt embeddings (Qwen3-Embedding-8B)
```

The cascade answers with the small model first, then decides from the **answer** whether to escalate:

| Variant | Signals | Extra cost |
| --- | --- | --- |
| v2a | Answer cut off? Final answer missing? Answer too long for the task? | None |
| v2b | v2a + the verifier's confidence | One small-model call per request |

A cascade request costs small + verifier + (medium if escalated), and escalations add latency, so the
summary reports escalation rate and p50/p95 latency next to cost and quality.

## Week 3 — demo

```bash
python scripts/export_demo.py     # writes demo_data/ (test items, answers, router); commit it
streamlit run app.py              # http://localhost:8501
```

| Tab | What it shows | Needs |
| --- | --- | --- |
| Trade-off | Slide the router threshold; cost, quality and traffic share update on the 90 test prompts | demo_data/ only |
| Decisions | Each test prompt, where the router sent it, and every model's answer with pass/fail | demo_data/ only |
| Try it | Route your own prompt and get a live answer, with cost and latency | NEBIUS_API_KEY; passcode when hosted |
| How it works | Method, findings, limits | demo_data/ only |

Live requests are traced to Langfuse when `LANGFUSE_*` keys are set: one trace per request, with the routing
decision as a span and the model call as a generation (model, tokens, cost, latency).

### Hosting on Streamlit Community Cloud (free)

1. Push the repo to GitHub, including `demo_data/` (not `.env`, not `results/cache.sqlite`).
2. In `requirements.txt`, pin scikit-learn to the version you trained with (`pip show scikit-learn`), e.g.
   `scikit-learn==1.7.2`, so the saved router loads on the server.
3. On share.streamlit.io: New app -> pick the repo -> main file `app.py` -> Advanced: Python 3.12.
4. Settings -> Secrets: paste the keys from `.streamlit/secrets.toml.example`. Set a `DEMO_PASSCODE`, so
   visitors can use the replay tabs freely but only people you give the code to can spend credit.

## Choosing models

- **Small, medium, large** should differ clearly in price (aim for roughly 10× between small and large),
  otherwise there is nothing to route.
- **Judge**: a strong model from a different family than `large`, so it doesn't favour its own answers.
- Keep `temperature: 0` so runs are repeatable.

## Cost control

Every API response is cached in `results/cache.sqlite`, keyed on model + prompt + settings.
Re-running a script only pays for calls it hasn't made before, and failed calls retry on the next run.
One full run is about 300 prompts × 3 models plus judge calls; check the cost line in
`results/baseline_summary.md` after the `--limit 5` smoke test before running everything.

## Repo layout

```
config.yaml                  models, prices, dataset sizes
prl/                         client (cached), mock client, prompts, graders
scripts/list_models.py       live model + price list
scripts/build_dataset.py     ~300-prompt eval set, stratified 70/30 split
scripts/run_baselines.py     every model on every prompt -> summary, by-task table, Pareto chart
scripts/judge_calibration.py hand-label sheet and judge agreement
scripts/export_promptfoo.py  promptfoo config for a test slice
```

## Roadmap

1. **Week 1 — data and baselines** (this)
2. **Week 2 — router and traces:** v0 rules by task type, v1 learned "will the small model pass?" classifier, Langfuse tracing
3. **Week 3 — demo and CI:** hosted Streamlit app with a threshold slider, promptfoo eval gate in GitHub Actions
