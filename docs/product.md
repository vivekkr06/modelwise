# Product doc: Modelwise

## Problem

Teams send every LLM request to one model, usually a large one, because it's the safe choice. Model prices
differ by more than 10× within a single provider, and many requests don't need the expensive model. Nobody
knows which ones, because the answer depends on quality, and quality is rarely measured per request.

## Who it's for

| User | Need | What Modelwise gives them |
| --- | --- | --- |
| AI platform / cost & ops team | Cut inference spend without a quality incident | A router with a measured cost–quality trade-off and a single threshold to tune |
| Product engineer shipping an LLM feature | Know which model is good enough for their task | Per-task pass rates for each model on realistic prompts |
| Engineering lead approving a model change | Evidence, not anecdotes | Held-out results with confidence intervals, and traces of live traffic |

## Goals and non-goals

**Goals**

- Route each request to the cheapest model that still clears the quality bar.
- Make every claim measurable: one eval set, one grading method, numbers on prompts the router never saw.
- Make the trade-off visible and tunable: one threshold, with its cost and quality impact shown before it's changed.
- Make live routing observable: which model each request went to, what it cost, how long it took.

**Non-goals**

- Training or fine-tuning models.
- A production gateway (auth, billing, multi-tenancy, failover).
- Beating published research routers; the aim is a clear, measured product decision.

## Success metrics

| Metric | Target | Result |
| --- | --- | --- |
| Quality vs always-medium | Within 1 pt | +0.0 pts (93.3% vs 93.3%) |
| Cost vs always-medium | ≥ 30% saving | **12% saving** (95% interval 6–19%): target missed |
| Routing overhead | < 150 ms | In-process model: milliseconds |
| Judge agreement with human labels | ≥ 85% | 84% overall (kappa 0.64); 67% on summaries |
| Reproducibility | Same results on re-run | Cached responses; frozen eval set; pinned model IDs |

The cost target was set before the baselines showed that medium, not large, was the model to beat. Against
"always large" the router costs about 78% less at higher quality, but that comparison flatters it, so the
medium baseline is the honest one.

## Key product decisions

| Decision | Why | Trade-off accepted |
| --- | --- | --- |
| Baseline is always-medium, not always-large | Medium matched large (93% vs 91%) at a quarter of the price | Smaller headline saving |
| Route between two models, not three | Large never earned its price on this task mix | Can't use large for the rare prompt that needs it |
| Learned router on the prompt, not a cascade | The small model's self-check was 97% confident when right and 96% when wrong | Leaves most of the perfect router's 65% headroom unclaimed |
| 300 prompts, not 3,000 | ~$3 and 20 minutes per full run; left budget for three dataset iterations and human checks | Wider confidence intervals |
| Hard public benchmarks (MATH-500, HotpotQA) over easy ones | GSM8K and SQuAD scored 96–100% for every model, hiding the trade-off | Less familiar names in the README |
| One written labelling rubric for humans and judge | First calibration showed inconsistent human labels, not just a weak judge | Extra labelling round |
| Streamlit for the demo | All-Python, reuses the evaluation code, free hosting with secrets | Not a production frontend |
| Langfuse for tracing | Open source, OpenTelemetry-based, EU-hosted, explicit cost tracking | One more account and set of keys |
| Passcode and daily cap on live mode | A public demo shouldn't spend the API credit | Visitors without the code only see recorded results |

## Risks and how they're handled

| Risk | Handling |
| --- | --- |
| The judge mis-grades and the router learns noise | Calibrated against blind human labels; summary results flagged as least certain |
| Truncated outputs fake a quality result | Per-task token limits; truncation detected and reported |
| Models retired mid-project | Retired models hidden and rejected in code; model IDs pinned in config |
| Credit overspend | Response cache, frozen eval set, smoke tests before full runs, demo passcode and cap |
| Small test set overstates certainty | Paired bootstrap intervals reported alongside every headline number |

## What's next

1. **Eval gate in CI:** run a promptfoo slice on every push and fail the build if quality drops.
2. **More data where it matters:** 1,000+ prompts would narrow the intervals about twofold, if the budget allows.
3. **A better signal for summaries and Q&A:** a verifier that's cheap and actually informative; the small model
   checking itself isn't.
4. **Live feedback loop:** use traced production requests, graded by the judge, to retrain the router on real
   traffic instead of benchmarks.
