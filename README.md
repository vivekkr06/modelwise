# Modelwise

**Send each LLM request to the cheapest model that still gets it right, and prove it with evals.**

Modelwise reads each prompt, predicts whether a small, cheap model will answer it correctly, and sends it there
if so. Everything else goes to a mid-size model. Every claim is measured on prompts the router never saw.

On 90 held-out test prompts:

- **Same quality as always using the mid-size model** (93.3%), at **12% lower cost** (95% interval 6–19%).
- **The largest model wasn't worth it:** the mid-size model matched it at a quarter of the price.
- **Against always using the largest model,** the router is about 78% cheaper and 2 points more accurate.

![Cost vs quality: the router against single models on the test split](results/router_frontier.png)

## What's in it

| Part | What it does |
| --- | --- |
| **Evaluation harness** | 300 public prompts across four tasks; every model answers every prompt; answers graded automatically or by a calibrated LLM judge |
| **Router** | Logistic regression on the prompt's words, task type and length; one threshold trades cost against quality |
| **Demo app** | Try a prompt live, tune the threshold, inspect every routing decision |
| **Tracing** | Each live request traced with model, tokens, cost and latency |

## How it works

```mermaid
flowchart LR
    P[Prompt] --> R{Router:<br/>will small get it right?}
    R -- likely --> S[Small model<br/>Qwen3-30B-A3B]
    R -- unsure --> M[Medium model<br/>DeepSeek V4.1 Flash]
    S --> A[Answer]
    M --> A
    A -. trace .-> L[Langfuse]
```

1. **Measure.** Small, medium and large models answer all 300 prompts. Maths and extraction are graded by exact
   answer; summaries and open questions by an LLM judge that agrees with blind human labels 84% of the time.
2. **Train.** A classifier learns, from 210 training prompts, which ones the small model gets right.
3. **Route.** For a new prompt, if the predicted chance is above the threshold, the small model answers;
   otherwise the medium one does.

Details: [architecture](docs/architecture.md) · [product doc](docs/product.md) · [build log](docs/build-log.md)

## Integrations

| Service | Used for | Required? |
| --- | --- | --- |
| [Nebius Token Factory](https://nebius.com) | All model calls (chat and embeddings) through one OpenAI-compatible API | Yes, for evaluation and live mode |
| [Hugging Face Datasets](https://huggingface.co/datasets) | MATH-500, HotpotQA, CNN/DailyMail, Dolly prompts | Yes, to build the eval set |
| [Langfuse](https://langfuse.com) | Tracing live requests: route, model, tokens, cost, latency, sessions | Optional |
| [Streamlit Community Cloud](https://streamlit.io/cloud) | Hosting the demo, storing its secrets | Optional |
| [promptfoo](https://www.promptfoo.dev) | Side-by-side model comparison on a test slice | Optional |

## Quickstart

Run the demo on the recorded results (no API key needed for the replay tabs):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

For live answers and tracing, copy `.env.example` to `.env` and add `NEBIUS_API_KEY` (and optionally the
`LANGFUSE_*` keys).

Reproduce the evaluation from scratch (about $3 for a full run; responses are cached, so re-runs are free):

```bash
python scripts/list_models.py          # live models and prices; fill in config.yaml
python scripts/build_dataset.py        # 300 prompts, 70/30 split
python scripts/run_baselines.py        # every model answers every prompt, graded
python scripts/train_router.py         # train and evaluate the router
python scripts/export_demo.py          # refresh the data the app uses
```

No credits? `python scripts/build_dataset.py --synthetic --force && python scripts/run_baselines.py --mock`
runs the whole pipeline offline on fake data. Every step is described in [architecture.md](docs/architecture.md#offline-evaluation-pipeline).

## Repo layout

```
app.py              Streamlit demo
config.yaml         models, prices, dataset sizes, token limits
LABELLING.md        rubric shared by human labels and the LLM judge
prl/                cached API client, prompts, graders, routers, tracing
scripts/            pipeline: dataset, baselines, judge calibration, routers, demo export
results/            summaries and charts from the runs
demo_data/          what the hosted demo needs
docs/               architecture, product doc, build log
```

## Limits

- **Small test set.** 90 prompts: per-task numbers move 4–5 points per prompt. Trust the overall numbers more.
- **Summaries are the least certain.** The judge agrees with human labels 67% of the time on summaries.
- **The router only sees the prompt.** It finds easy maths reliably; for summaries and open questions nothing in
  the prompt predicts which ones the small model gets right. Details in the [build log](docs/build-log.md).

Built with about $10 of API credit.

## What's next

- **Scale the evaluation without new API spend.** Run the same router method on pre-scored routing
  benchmarks (LLMRouterBench, SPROUT), where every model's answer is already graded and a direct comparison with published routers.
- **Learn from real traffic.** Grade live requests already traced in Langfuse with the judge, and
  retrain the router on real use instead of benchmarks.
- **Eval gate in CI.** Run a promptfoo slice on every push and fail the build if quality drops.
