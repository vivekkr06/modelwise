# Build log: how Modelwise was built

The reasoning behind the project, in the order it happened: what the first runs got wrong, what each
finding changed, and why the stack looks the way it does. For what the product is, see [product.md](product.md);
for how the parts connect, see [architecture.md](architecture.md).

On 90 held-out test prompts, Modelwise matches the quality of always using a mid-size model (93.3%) at
**12% lower cost** (95% interval 6–19%). Along the way it showed that the largest model wasn't worth its price,
that easy benchmarks hide the whole trade-off, and that a small model can't grade its own answers.

![Routers vs single models on the test split](../results/router_frontier.png)

---

## The problem

Most teams send every LLM request to one model, usually a big one, because it's the safe choice.
That means paying top-model prices for requests a model a tenth the price would answer just as well.
Nobody knows which requests those are, because nobody measures it.

The question behind this project: **for each request, what is the cheapest model that still clears the quality
bar, and can a router find it before the answer exists?**

"Cheaper" is easy to measure. "Still clears the bar" is the hard part, so most of this project is an evaluation
harness; the router is the smaller piece.

## How I approached it

### 1. Build the measuring stick first

Before routing anything, every model answered every prompt and every answer was graded. That turns the routing
question into arithmetic: for any routing rule, cost and pass rate can be computed exactly on prompts the
router never saw.

- **Models:** three open-weight models of very different price on Nebius Token Factory, one OpenAI-compatible API:
  Qwen3-30B-A3B (small), DeepSeek V4.1 Flash (medium), DeepSeek V4 Pro (large). The large model's output costs
  about 13× the small one's.
- **Tasks:** four kinds of request a real product sends: competition maths, multi-hop questions over long
  passages, news summaries, and open questions.
- **Grading:** automatic wherever an exact answer exists (final number for maths, token overlap for extraction);
  an LLM judge for summaries and open questions.
- **Split:** 70% of prompts to train the router, 30% held out. Every number in this README is on the held-out 30%.

### 2. Why 300 prompts and not 3,000

300 was a deliberate budget-versus-certainty trade-off, not a shortcut.

- **Cost.** Each judged answer costs about half a cent, because the judge reasons before scoring. A full run at
  300 prompts (900 answers, 420 judge calls) costs about $3. At 3,000 it would be about $30: the entire
  credit for one run, with nothing left for the three dataset iterations this project actually needed.
- **Speed.** A full run takes about 20 minutes. At 3,000 it would take over three hours, and the most useful
  findings below came from iterating quickly on what the first runs got wrong.
- **Human checking.** The judge had to be checked against human labels. That's feasible for 90 answers; it
  doesn't scale with the dataset.

The price is wider error bars: the saving is 12% with a 95% interval of 6–19%, and a single prompt moves a
per-task number by 4–5 points. The results report those intervals rather than hiding them. Ten times the data
would narrow them roughly threefold; that's the obvious next step if the budget allows.

### 3. What the first runs got wrong, and what changed

The harness was wrong three times before it was right. Each failure changed the design:

| What happened | Why | What changed |
| --- | --- | --- |
| Every judged answer scored 0%, even the large model's | The judge reasons before answering and ran out of its 200-token limit before writing a score | Judge limit raised to 2,000 tokens; the runner now warns when scores can't be read |
| On GSM8K maths and SQuAD extraction, every model scored 96–100% | The benchmarks are too easy for current models, so they can't separate them | Swapped to MATH-500 levels 4–5 and HotpotQA "hard" multi-hop questions |
| On the harder maths, small and large both scored 83% | 27 answers were cut off at 2,000 tokens before the final line | Maths limit raised to 6,000 tokens; the grader also accepts `\boxed{}` answers |

The lesson: an eval can produce a confident, wrong answer. Token limits in particular can fake a quality result.

### 4. Checking the judge

An LLM judge is only useful if it agrees with a careful human. The first check came out at 68% agreement.
Reviewing the disagreements showed the judge was often right: it caught five real factual errors (a wrong
match score, an invented detail) that my labels had missed, and my labels treated missing details
inconsistently. I wrote a one-page rubric ([LABELLING.md](../LABELLING.md)), and on a fresh, blind round of
labels the original judge reached **84% agreement** (Cohen's kappa 0.64). A checklist-style judge I built as
an alternative scored worse (77%), so the original stayed.

Agreement is lowest on summaries (67%), so summary results are the least certain part of this project.

### 5. The baseline that mattered

| Always use… | Pass rate (test) | Cost per 1,000 requests |
| --- | --- | --- |
| Small | 85.6% | $0.15 |
| Medium | 93.3% | $0.62 |
| Large | 91.1% | $2.44 |

The large model wasn't worth it: medium matched it at a quarter of the price. That changed the goal. The
baseline to beat was no longer "always use the biggest model" but "always use medium", and the router's job
became choosing between small and medium.

### 6. The router

A logistic-regression classifier reads each prompt (its words, task type and length) and predicts whether
the small model will get it right. Above a threshold the request stays on small; below it goes to medium.
The threshold was picked on cross-validated training predictions only, then applied to the test set once.

| Approach | Pass rate | Cost vs always-medium | Kept |
| --- | --- | --- | --- |
| Rules by task type | 93.3% | 100% | No: every task's best choice was medium |
| **Learned router (prompt only)** | **93.3%** | **88%** | **Yes** |
| + prompt embeddings (Qwen3-Embedding-8B) | 93.3% | 88% | No: no gain over plain words |
| Cascade: small answers, small checks itself, escalate on doubt | 92.2% | 109% | No: the self-check was 97% confident when right and 96% when wrong |
| Perfect router (hindsight) | 95.6% | 35% | Upper bound only |

The router's saving comes almost entirely from maths: it learned which competition problems the small model
reliably solves. On summaries and open questions, nothing in the prompt predicts which ones small will get
right, and the small model can't tell either. Part of the perfect router's gap is probably judge noise: it
gets credit whenever the judge happened to fail small and pass medium.

## From results to a demo

The evaluation answers "does it work?". The demo answers "what does it feel like?", for people who won't read
a results table.

### Why Streamlit

- **The whole project is Python.** The trained router is a scikit-learn object; the app loads it directly and
  reuses the same prompt and pricing code as the evaluation, so the demo can't drift from what was measured.
- **Interactive with very little code.** The threshold slider recomputes cost and quality across all 90 test
  prompts on every move; that's a few lines in Streamlit.
- **Free hosting from GitHub, with secrets management.** API keys live in Streamlit's secrets store, never in
  the repo.

Trade-offs accepted: it isn't a production frontend, and the daily request cap lives in memory, so it resets
when the app restarts. For a demo that's fine. I'd have considered Gradio equally; a React app would have cost
days and added nothing to the evaluation story.

**The app has four tabs.** *Try it* routes your own prompt and answers live, keeping a running tally of what
your session cost against always using medium. *Tune it* lets you move the router threshold and see cost and
quality change on the test set. *Decisions* shows each test prompt, where it went, and every model's answer.
*How it works* summarises method and limits. Live requests need a passcode on the hosted version, so visitors
can't spend the API credit.

### Why Langfuse

The routing decision only matters if you can see it in production: which model each request went to, what it
cost, how long it took, and whether quality held up. Langfuse records each live request as one trace with the
routing decision as a span and the model call as a generation (tokens, cost, latency), grouped by session and
tagged by task and route.

- **Open source and built on OpenTelemetry,** so the instrumentation isn't locked to one vendor.
- **EU-hosted cloud,** which matters for anything handling European users' data.
- **First-class cost and token tracking,** including for models it doesn't know: the app passes each call's cost
  explicitly, using the same prices as the evaluation.

Alternatives considered: LangSmith (strongest inside the LangChain ecosystem, which this project doesn't use)
and proxy-based tools like Helicone (they need all traffic routed through their proxy).

## Limits

- 90 test prompts: per-task numbers move 4–5 points per prompt; trust the overall numbers more.
- Judge agreement on summaries is 67%; summary results are the least certain.
- The router decides from the prompt alone. A better signal probably needs a stronger, still-cheap verifier,
  which didn't exist among these models at a price that made sense.
- Prices and model availability change; Nebius retired seven models during this project, so results are tied
  to the model IDs in `config.yaml`.

Total API spend for everything above: about $10.

## Running it

Commands for every step are in the [README](../README.md#quickstart) and [architecture.md](architecture.md#offline-evaluation-pipeline).
