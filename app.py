"""Modelwise: a measured LLM router demo.

  streamlit run app.py

Tabs:
  Try it        route your own prompt and get a live answer (needs NEBIUS_API_KEY; passcode-gated when hosted)
  Tune it       move the router threshold; see cost and quality on the 90 held-out test prompts
  Decisions     each test prompt, where the router sent it, and both models' answers
  How it works  method, findings, limits

Tune it, Decisions and How it works need only demo_data/ (no API key, no cost).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
import uuid
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_NAME = "Modelwise"  # change the product name here
TAGLINE = "Send each prompt to the cheapest model that still gets it right, and prove it with evals."
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "demo_data"
REPO_URL = "https://github.com/vivekkr06/modelwise"

st.set_page_config(page_title=APP_NAME, layout="wide")
st.markdown(
    "<style>.block-container{max-width:100% !important;padding:1.5rem 2.5rem 2rem 2.5rem;}</style>",
    unsafe_allow_html=True,
)

# Streamlit Cloud secrets -> environment, so prl/ code reads them the same way as locally.
try:
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:
    pass
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:
    pass

from prl import tracing  # noqa: E402
from prl.prompts import task_messages  # noqa: E402


@st.cache_data
def load_data():
    items = [json.loads(l) for l in open(DATA / "test_items.jsonl", encoding="utf-8") if l.strip()]
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    return items, meta


@st.cache_resource
def load_router():
    return joblib.load(DATA / "router_v1.joblib")


@st.cache_resource
def usage_counter():
    return {"day": dt.date.today().isoformat(), "count": 0}


def policy(items, cheap, fb, threshold):
    """Route each test item by v1 probability; return quality, cost per 1k, share kept on cheap."""
    passed, cost = [], []
    n_cheap = 0
    for it in items:
        tier = cheap if it["p_small_passes"] >= threshold else fb
        n_cheap += tier == cheap
        passed.append(it["models"][tier]["passed"])
        cost.append(it["models"][tier]["cost_usd"])
    return float(np.mean(passed)), float(np.mean(cost) * 1000), n_cheap / len(items)


items, meta = load_data()
cheap, fb = meta["cheap"], meta["fallback"]
tiers = list(meta["models"])
single = {t: (np.mean([it["models"][t]["cost_usd"] for it in items]) * 1000,
              np.mean([it["models"][t]["passed"] for it in items])) for t in tiers if all(t in it["models"] for it in items)}
default_thr = float(min(meta["threshold"], 1.0))
if "thr" not in st.session_state:
    st.session_state["thr"] = default_thr
if "history" not in st.session_state:
    st.session_state["history"] = []

st.title(APP_NAME)
st.caption(f"{TAGLINE} A router picks between a small model ({cheap}) and a mid-size one ({fb}); "
           f"every claim is backed by {meta['n_test']} held-out test prompts.")

tab_live, tab_tune, tab_items, tab_about = st.tabs(["Try it", "Tune it", "Decisions", "How it works"])

# ---------------- Try it ----------------
with tab_live:
    key = os.environ.get("NEBIUS_API_KEY")
    passcode = os.environ.get("DEMO_PASSCODE")
    limit = int(os.environ.get("DEMO_DAILY_LIMIT", "50"))
    thr = st.session_state["thr"]
    if not key:
        st.info("Live mode needs NEBIUS_API_KEY (in .env locally or Streamlit secrets when hosted). "
                "The other tabs work without it.")
    else:
        left, right = st.columns([1, 1.25], gap="large")
        with left:
            st.subheader("Ask something")
            task_live = st.selectbox("Task type", ["open_qa", "summarisation", "extraction", "math"],
                                     format_func={"open_qa": "Question", "summarisation": "Summarise an article",
                                                  "extraction": "Find the answer in a passage",
                                                  "math": "Maths problem"}.get)
            fields = {}
            if task_live == "summarisation":
                fields["article"] = st.text_area("Article", height=260)
            elif task_live == "extraction":
                fields["context"] = st.text_area("Passage", height=220)
                fields["question"] = st.text_input("Question")
            else:
                fields["question"] = st.text_area("Question" if task_live == "open_qa" else "Problem", height=160)
            code = st.text_input("Demo passcode", type="password") if passcode else None
            go = st.button("Route and answer", type="primary")
            st.caption(f"Router threshold {thr:.2f} (change it in **Tune it**). "
                       f"Live requests today: {usage_counter()['count']} of {limit}.")

        with right:
            st.subheader("Answer")
            if go:
                counter = usage_counter()
                today = dt.date.today().isoformat()
                if counter["day"] != today:
                    counter.update(day=today, count=0)
                if passcode and code != passcode:
                    st.error("Wrong passcode. The other tabs are open to everyone.")
                elif counter["count"] >= limit:
                    st.error("Today's live-request limit is used up. The other tabs still work.")
                elif not all(v.strip() for v in fields.values()):
                    st.warning("Fill in every field.")
                else:
                    counter["count"] += 1
                    item = {"id": "live", "task": task_live, "input": fields}
                    p = float(load_router().p_cheap_passes([item])[0])
                    tier = cheap if p >= thr else fb
                    m = meta["models"][tier]
                    limit_tokens = meta["max_tokens_by_task"].get(task_live, meta["max_tokens"])
                    messages = task_messages(item)
                    from openai import OpenAI

                    api = OpenAI(base_url="https://api.tokenfactory.nebius.com/v1/", api_key=key, timeout=180)
                    if "session_id" not in st.session_state:  # one id per browser session
                        st.session_state["session_id"] = f"demo-{uuid.uuid4().hex[:12]}"
                    with tracing.trace_request(
                            "route-and-answer", input=fields,
                            metadata={"task": task_live, "p_small_passes": p, "routed_to": tier, "threshold": thr},
                            session_id=st.session_state["session_id"],
                            tags=[f"task:{task_live}", f"routed:{tier}",
                                  "hosted" if os.environ.get("DEMO_PASSCODE") else "local"]) as span:
                        with tracing.generation("answer", m["id"], messages,
                                                {"temperature": 0, "max_tokens": limit_tokens}) as gen:
                            t0 = time.perf_counter()
                            with st.spinner(f"Routed to {tier}; waiting for the answer…"):
                                r = api.chat.completions.create(model=m["id"], messages=messages, temperature=0,
                                                                max_tokens=limit_tokens)
                            ms = (time.perf_counter() - t0) * 1000
                            pt, ct = r.usage.prompt_tokens or 0, r.usage.completion_tokens or 0
                            cost = (pt * m["price_in"] + ct * m["price_out"]) / 1e6
                            text = r.choices[0].message.content or ""
                            gen.update(output=text, usage_details={"input": pt, "output": ct},
                                       cost_details={"total": cost})
                        span.update(output={"model": tier, "cost_usd": cost, "latency_ms": round(ms)})
                        url = tracing.trace_url(span)

                    fbm = meta["models"][fb]
                    cost_if_fb = (pt * fbm["price_in"] + ct * fbm["price_out"]) / 1e6  # same tokens, fallback prices
                    st.session_state["history"].insert(0, {
                        "task": task_live, "routed to": tier, "chance small passes": f"{p:.0%}",
                        "cost (USD)": cost, f"if always {fb} (USD)": cost_if_fb, "seconds": round(ms / 1000, 1)})
                    a, b, c = st.columns(3)
                    a.metric("Routed to", tier, f"{p:.0%} predicted chance {cheap} passes", delta_color="off")
                    b.metric("Cost of this answer", f"${cost:.6f}",
                             f"{1 - cost / cost_if_fb:.0%} below {fb}" if tier == cheap and cost_if_fb else f"same as {fb}",
                             delta_color="normal" if tier == cheap else "off")
                    c.metric("Latency", f"{ms / 1000:.1f} s")
                    st.markdown(text)
                    if url:
                        st.caption(f"[Open the trace in Langfuse]({url})")
            elif not st.session_state["history"]:
                st.caption("Your answer, the model the router chose, and what it cost will show here.")

            hist = st.session_state["history"]
            if hist:
                st.divider()
                df = pd.DataFrame(hist)
                spent, base = df["cost (USD)"].sum(), df[f"if always {fb} (USD)"].sum()
                st.markdown(f"**Your session:** {len(df)} requests, {int((df['routed to'] == cheap).sum())} kept on "
                            f"{cheap}. Spent ${spent:.6f} vs ${base:.6f} if every request went to {fb}"
                            + (f" ({1 - spent / base:.0%} saved)." if base else "."))
                st.dataframe(df, hide_index=True, width="stretch",
                             column_config={"cost (USD)": st.column_config.NumberColumn(format="$%.6f"),
                                            f"if always {fb} (USD)": st.column_config.NumberColumn(format="$%.6f")})
                st.caption(f"The {fb} figure assumes the same token counts at {fb}'s prices; a real {fb} answer "
                           "could be longer or shorter.")

# ---------------- Tune it ----------------
with tab_tune:
    st.markdown(
        f"**What this shows.** The router gives every prompt a score: its predicted chance that {cheap} answers it "
        f"correctly. The **threshold** decides how sure it must be before keeping a prompt on {cheap}; "
        f"everything else goes to {fb}. A low threshold saves money but lets more wrong answers through; a high one is "
        f"safer and dearer.\n\n"
        f"The chart is measured on the {meta['n_test']} held-out test prompts, where every model's answer was graded, "
        f"so each setting's cost and pass rate are known. It doesn't change with your live requests; "
        f"the slider moves the big orange dot along the line, and **Try it** routes with the same threshold.")
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        st.slider("Router threshold", 0.0, 1.0, step=0.01, key="thr",
                  help=f"Keep a prompt on {cheap} when its predicted chance of passing is at least this.")
        thr = st.session_state["thr"]
        q, c, share = policy(items, cheap, fb, thr)
        qf, cf = single[fb][1], single[fb][0]
        st.metric("Pass rate", f"{q:.1%}", f"{(q - qf) * 100:+.1f} pts vs always {fb}")
        st.metric("Cost per 1,000 requests", f"${c:.3f}",
                  f"{(1 - c / cf):.0%} cheaper than always {fb}" if c <= cf else f"{(c / cf - 1):.0%} dearer than always {fb}",
                  delta_color="normal" if c <= cf else "inverse")
        st.metric(f"Prompts kept on {cheap}", f"{share:.0%}")
        st.button("Reset to the trained setting", on_click=lambda: st.session_state.update(thr=default_thr))
        st.caption(f"Trained setting {default_thr:.2f}: chosen on the training split only, as the cheapest "
                   f"threshold within 1 pt of always-{fb} quality.")

    with right:
        grid = np.round(np.linspace(0, 1, 101), 2)
        curve = pd.DataFrame([dict(zip(["quality", "cost", "share"], policy(items, cheap, fb, g)), threshold=g) for g in grid])
        curve["quality"] *= 100
        pts = pd.DataFrame([{"name": f"always {t}", "cost": v[0], "quality": v[1] * 100} for t, v in single.items()])
        oracle_cost = np.mean([it["models"][cheap]["cost_usd"] if it["models"][cheap]["passed"]
                               else it["models"][fb]["cost_usd"] for it in items]) * 1000
        oracle_q = np.mean([it["models"][cheap]["passed"] or it["models"][fb]["passed"] for it in items]) * 100
        pts = pd.concat([pts, pd.DataFrame([{"name": "perfect router (hindsight)", "cost": oracle_cost, "quality": oracle_q}])])
        now = pd.DataFrame([{"name": "router now", "cost": c, "quality": q * 100}])

        x = alt.X("cost:Q", scale=alt.Scale(type="log"), title="Cost per 1,000 requests (USD, log scale) — cheaper to the left",
          axis=alt.Axis(format="$.2"))
        y = alt.Y("quality:Q", scale=alt.Scale(zero=False), title="Pass rate on test prompts (%) — better higher up")
        line = alt.Chart(curve).mark_line(color="#f47230", strokeWidth=2).encode(
            x=x, y=y, tooltip=[alt.Tooltip("threshold:Q"), alt.Tooltip("quality:Q", format=".1f"),
                               alt.Tooltip("cost:Q", format="$.3f")])
        dots = alt.Chart(pts).mark_point(filled=True, size=90, color="#257de0").encode(
            x=x, y=y, shape=alt.condition(alt.datum.name == "perfect router (hindsight)", alt.value("diamond"), alt.value("circle")),
            tooltip=["name", alt.Tooltip("quality:Q", format=".1f"), alt.Tooltip("cost:Q", format="$.3f")])
        labels = alt.Chart(pts).mark_text(align="left", dx=8, dy=-8, fontSize=12).encode(x=x, y=y, text="name")
        cur = alt.Chart(now).mark_point(filled=True, size=240, color="#f47230", stroke="white", strokeWidth=2).encode(
            x=x, y=y, tooltip=["name"])
        cur_label = alt.Chart(now).mark_text(align="left", dx=12, dy=14, fontSize=12, fontWeight="bold").encode(
            x=x, y=y, text="name")
        st.altair_chart((line + dots + labels + cur + cur_label).properties(height=460), width="stretch")
        st.caption("Orange line: every possible threshold. Top-left is best (cheap and accurate). "
                   "The perfect router knows in hindsight which prompts the small model gets right: an upper bound, "
                   "not something a real router can reach.")

# ---------------- Decisions ----------------
with tab_items:
    thr = st.session_state["thr"]
    c1, c2 = st.columns([1, 3.2], gap="large")
    with c1:
        task = st.selectbox("Task", ["all"] + sorted({it["task"] for it in items}))
        pool = [it for it in items if task == "all" or it["task"] == task]
        pick = st.selectbox("Prompt", [it["id"] for it in pool])
        it = next(i for i in pool if i["id"] == pick)
        route = cheap if it["p_small_passes"] >= thr else fb
        st.metric(f"Predicted chance {cheap} passes", f"{it['p_small_passes']:.0%}")
        st.write(f"At threshold {thr:.2f} the router sends this to **{route}**.")
        st.caption(f"Source: {it['source']}")
    with c2:
        with st.expander("Prompt", expanded=False):
            st.text(it["prompt"])
        cols = st.columns(len(it["models"]))
        for col, (t, m) in zip(cols, it["models"].items()):
            with col:
                mark = "✅ pass" if m["passed"] else "❌ fail"
                chosen = " · routed here" if t == route else ""
                st.markdown(f"**{t}** {mark}{chosen}")
                st.caption(f"${m['cost_usd'] * 1000:.3f} per 1k · {m['latency_ms'] / 1000:.1f} s · {m['detail']}")
                st.text_area(f"{t} answer", m["answer"], height=280, label_visibility="collapsed", key=f"ans-{pick}-{t}")
        with st.expander("Reference answer"):
            st.text(it["reference"])

# ---------------- How it works ----------------
with tab_about:
    q_def, c_def, _ = policy(items, cheap, fb, default_thr)
    saving = 1 - c_def / single[fb][0]
    q_gap = (q_def - single[fb][1]) * 100
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(f"""
### How a request flows
1. A prompt arrives with its task type.
2. The router scores it: the predicted chance that **{cheap}** answers correctly, from the prompt's words, task type and length.
3. Score at or above the threshold → **{cheap}** answers. Below → **{fb}** answers.
4. In live mode the decision and the model call are traced in Langfuse (model, tokens, cost, latency).

### How it was tested
300 public prompts (MATH-500 levels 4–5, HotpotQA hard, CNN/DailyMail, Dolly open Q&A), split 70/30. Every model
answered every prompt. Maths and extraction are graded automatically; summaries and open Q&A by an LLM judge that
agrees with blind human labels 84% of the time. All numbers here are on the 30% test split, which the router never
saw while training.
""")
    with b:
        st.markdown(f"""
### What it found
- The largest model wasn't worth it: **{fb}** matched it at about a quarter of the price.
- At its trained setting the router is **{q_gap:+.1f} pts** vs always-{fb} on quality and **{saving:.0%} cheaper**,
  mostly by sending easier maths to {cheap}.
- A cascade that asked {cheap} to check its own answers failed: it was 97% confident when right and 96% when wrong.
- Easy benchmarks (GSM8K, SQuAD) hid the trade-off entirely; every model scored 96–100%.

### Limits
90 test prompts, so per-task numbers move several points per prompt. The judge is least reliable on summaries
(67% agreement), so summary results are the least certain.

Code, data and the full decision log: [{REPO_URL.replace('https://', '')}]({REPO_URL})
""")
