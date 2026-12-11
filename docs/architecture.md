# Architecture

Modelwise has two halves. The **offline evaluation pipeline** answers every prompt with every model, grades the
answers, and trains the router. The **online demo** uses that trained router to route live requests and traces
each one. They share one Python package (`prl/`), so the demo routes, prices and prompts exactly the way the
evaluation measured.

## System overview

```mermaid
flowchart LR
    subgraph Offline["Offline evaluation (scripts/)"]
        HF[(Hugging Face<br/>public datasets)] --> DS[build_dataset]
        DS --> ES[(eval_set.jsonl<br/>300 prompts, 70/30 split)]
        ES --> RB[run_baselines]
        RB <--> NB1[[Nebius Token Factory<br/>small / medium / large + judge]]
        RB --> RS[(responses.jsonl<br/>+ cache.sqlite)]
        RS --> JC[judge_calibration<br/>vs human labels]
        RS --> TR[train_router]
        TR --> RJ[(router_v1.joblib)]
        RS --> EX[export_demo]
        RJ --> EX
        EX --> DD[(demo_data/)]
    end

    subgraph Online["Online demo (app.py on Streamlit)"]
        U((User)) --> APP[Streamlit app]
        DD --> APP
        APP --> R{v1 router:<br/>P small passes ≥ threshold?}
        R -- yes --> S[[small model]]
        R -- no --> M[[medium model]]
        S --> APP
        M --> APP
        APP -. trace .-> LF[[Langfuse<br/>EU cloud]]
    end
```

## Online request flow

What happens when someone uses **Try it**:

```mermaid
sequenceDiagram
    actor User
    participant App as Streamlit app
    participant Router as v1 router (in-process)
    participant Nebius as Nebius Token Factory
    participant LF as Langfuse

    User->>App: prompt + task type (+ passcode when hosted)
    App->>App: check passcode and daily cap
    App->>Router: prompt text, task type
    Router-->>App: P(small passes) = 0.83
    App->>App: 0.83 ≥ threshold → small
    App->>LF: open trace "route-and-answer" (session id, tags)
    App->>Nebius: chat completion on the chosen model
    Nebius-->>App: answer, token counts
    App->>LF: generation: model, tokens, cost, latency
    App-->>User: answer, chosen model, cost, latency, session tally
```

The router is a scikit-learn model loaded in-process, so routing adds milliseconds, not a network call.
Tracing never blocks the answer: if Langfuse is unreachable or unconfigured, the app answers anyway.

## Offline evaluation pipeline

| Step | Script | Reads | Writes | API cost |
| --- | --- | --- | --- | --- |
| Pick models | `list_models.py` | Nebius models API | (you fill `config.yaml`) | Free |
| Build eval set | `build_dataset.py` | Hugging Face datasets | `data/eval_set.jsonl` | Free |
| Answer and grade | `run_baselines.py` | eval set | `results/responses.jsonl`, summary, chart | ~$3 per full run, then cached |
| Check the judge | `judge_calibration.py` | responses + your labels | `results/judge_agreement.md` | Free (`rejudge` ~$0.25) |
| Train routers | `train_router.py` | responses | `results/router_v1.joblib`, summary, chart | Free (`--embed` < $0.01) |
| Cascade experiment | `run_verifier.py`, `train_cascade.py` | responses | `results/cascade_summary.md` | A few cents |
| Side-by-side view | `export_promptfoo.py` | eval set | `promptfooconfig.yaml` | Per promptfoo run |
| Ship to the demo | `export_demo.py` | responses + router | `demo_data/` | Free |

### Grading

| Task | Source | Grader | Pass when |
| --- | --- | --- | --- |
| Maths | MATH-500, levels 4–5, whole-number answers | Exact match on the final number (`####` or `\boxed{}`) | Number is equal |
| Extraction | HotpotQA distractor, hard multi-hop | Token F1 against the reference span | F1 ≥ 0.5 |
| Summarisation | CNN/DailyMail | LLM judge (GLM-5.4) against reference and article | Score ≥ 4 of 5 |
| Open Q&A | Dolly 15k, open_qa | LLM judge against the reference | Score ≥ 4 of 5 |

The judge is checked against blind human labels using the rubric in [LABELLING.md](../LABELLING.md):
84% agreement overall, 67% on summaries.

### Routers

```mermaid
flowchart TD
    P[Prompt + task type] --> F[Features:<br/>TF-IDF words, task one-hot, length]
    F --> LR[Logistic regression<br/>trained on train split]
    LR --> Q{P small passes ≥ t?}
    Q -- yes --> SM[small]
    Q -- no --> MD[medium]
    T[Threshold t<br/>chosen by 5-fold CV on train:<br/>cheapest within 1 pt of always-medium] --> Q
```

| Router | Decides from | Status |
| --- | --- | --- |
| v0 rules | Task type only | Baseline; routes everything to medium |
| **v1 learned** | **Prompt words, task type, length** | **Shipped** |
| v1 + embeddings | v1 + Qwen3-Embedding-8B vectors | Tried; no gain |
| v2a cascade | Small's answer: cut off? final answer missing? too long? | Tried; rejected |
| v2b cascade | v2a + small's self-rated confidence | Tried; rejected (self-check uninformative) |

## Cost control

- **Response cache.** Every model and embedding call is cached in SQLite, keyed on model, prompt and settings.
  Re-running any step only pays for calls it hasn't made.
- **Frozen eval set.** `build_dataset.py` refuses to overwrite the eval set without `--force`, since a new set
  invalidates the cache.
- **Retired-model guard.** Models Nebius announced for removal are hidden from `list_models.py` and rejected by
  `run_baselines.py`, so results stay reproducible.
- **Demo limits.** Live mode needs a passcode when hosted and stops at a daily request cap.

## Code layout

| Path | Responsibility |
| --- | --- |
| `prl/config.py` | Load `config.yaml`, prices, retired-model guard |
| `prl/client.py` | Cached Nebius client (chat + embeddings) |
| `prl/mock.py` | Offline mock client, for testing without credits |
| `prl/prompts.py` | Task prompts, judge prompts (v1–v3), verifier prompt |
| `prl/grading.py` | Exact-match and token-F1 graders |
| `prl/router.py` | v0 rule router and v1 learned router |
| `prl/tracing.py` | Optional Langfuse tracing (sessions, tags, cost) |
| `scripts/` | The pipeline steps in the table above |
| `app.py` | Streamlit demo |
| `config.yaml` | Models, prices, dataset sizes, token limits |
