"""Pareto Router demo.

  streamlit run app.py

Tabs:
  Trade-off   move the router threshold and watch cost and quality change on the 90 held-out test prompts
  Decisions   see each test prompt, where the router sent it, and both models' answers
  Try it      route your own prompt and get a live answer (needs NEBIUS_API_KEY; passcode-gated when hosted)
  How it works  method, findings, limits

Replay tabs need only demo_data/ (no API key, no cost).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "demo_data"
REPO_URL = "https://github.com/vivekkr06/pareto-router"

st.set_page_config(page_title="Pareto Router", layout="wide")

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

st.title("Pareto Router")
st.caption("Send each LLM request to the cheapest model that still clears the quality bar, and measure it. "
           f"{meta['n_test']} held-out test prompts across maths, multi-hop extraction, summaries and open Q&A.")

tab_frontier, tab_items, tab_live, tab_about = st.tabs(["Trade-off", "Decisions", "Try it", "How it works"])

# ---------------- Trade-off ----------------
with tab_frontier:
    left, right = st.columns([1, 2.2])
    with left:
        thr = st.slider("Router threshold", 0.0, 1.0, float(min(meta["threshold"], 1.0)), 0.01,
                        help=f"Keep a request on {cheap} when the router's predicted chance that {cheap} passes "
                             f"is at least this. Higher = more traffic to {fb}: safer, dearer.")
        q, c, share = policy(items, cheap, fb, thr)
        qf, cf = single[fb][1], single[fb][0]
        st.metric("Pass rate", f"{q:.1%}", f"{(q - qf) * 100:+.1f} pts vs always {fb}")
        st.metric("Cost per 1,000 requests", f"${c:.3f}", f"{(1 - c / cf):.0%} cheaper than always {fb}"
                  if c <= cf else f"{(c / cf - 1):.0%} dearer than always {fb}", delta_color="normal" if c <= cf else "inverse")
        st.metric(f"Requests kept on {cheap}", f"{share:.0%}")
        st.caption(f"Default {meta['threshold']:.2f} was chosen on the training split only, "
                   f"as the cheapest setting within 1 pt of always-{fb} quality.")

    with right:
        grid = np.round(np.linspace(0, 1, 101), 2)
        curve = pd.DataFrame([dict(zip(["quality", "cost", "share"], policy(items, cheap, fb, g)), threshold=g) for g in grid])
        curve["quality"] *= 100
        pts = pd.DataFrame([{"name": t, "cost": v[0], "quality": v[1] * 100} for t, v in single.items()])
        oracle_cost = np.mean([it["models"][cheap]["cost_usd"] if it["models"][cheap]["passed"] else it["models"][fb]["cost_usd"] for it in items]) * 1000
        oracle_q = np.mean([it["models"][cheap]["passed"] or it["models"][fb]["passed"] for it in items]) * 100
        pts = pd.concat([pts, pd.DataFrame([{"name": "perfect router", "cost": oracle_cost, "quality": oracle_q}])])
        now = pd.DataFrame([{"name": "router", "cost": c, "quality": q * 100}])

        x = alt.X("cost:Q", scale=alt.Scale(type="log"), title="Cost per 1,000 requests (USD, log scale)")
        y = alt.Y("quality:Q", scale=alt.Scale(zero=False), title="Pass rate on test (%)")
        line = alt.Chart(curve).mark_line(color="#f47230", strokeWidth=2).encode(
            x=x, y=y, tooltip=[alt.Tooltip("threshold:Q"), alt.Tooltip("quality:Q", format=".1f"), alt.Tooltip("cost:Q", format="$.3f")])
        dots = alt.Chart(pts).mark_point(filled=True, size=90, color="#257de0").encode(
            x=x, y=y, shape=alt.condition(alt.datum.name == "perfect router", alt.value("diamond"), alt.value("circle")),
            tooltip=["name", alt.Tooltip("quality:Q", format=".1f"), alt.Tooltip("cost:Q", format="$.3f")])
        labels = alt.Chart(pts).mark_text(align="left", dx=8, dy=-8, fontSize=12).encode(x=x, y=y, text="name")
        cur = alt.Chart(now).mark_point(filled=True, size=220, color="#f47230", stroke="white", strokeWidth=2).encode(x=x, y=y)
        st.altair_chart((line + dots + labels + cur).properties(height=420), width="stretch")
        st.caption("Orange line: every threshold of the learned router. Big orange dot: the current setting. "
                   "Perfect router: the cheapest model that passes each prompt, known only in hindsight.")

# ---------------- Decisions ----------------
with tab_items:
    c1, c2 = st.columns([1, 3])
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
                st.text_area(f"{t} answer", m["answer"], height=260, label_visibility="collapsed", key=f"ans-{pick}-{t}")
        with st.expander("Reference answer"):
            st.text(it["reference"])

# ---------------- Try it ----------------
with tab_live:
    key = os.environ.get("NEBIUS_API_KEY")
    passcode = os.environ.get("DEMO_PASSCODE")
    limit = int(os.environ.get("DEMO_DAILY_LIMIT", "50"))
    if not key:
        st.info("Live mode needs NEBIUS_API_KEY (in .env locally or Streamlit secrets when hosted). "
                "The other tabs work without it.")
    else:
        st.write(f"The router picks **{cheap}** or **{fb}** for your prompt, then that model answers.")
        task_live = st.selectbox("Task type", ["open_qa", "summarisation", "extraction", "math"],
                                 format_func={"open_qa": "Question", "summarisation": "Summarise an article",
                                              "extraction": "Find the answer in a passage", "math": "Maths problem"}.get)
        fields = {}
        if task_live == "summarisation":
            fields["article"] = st.text_area("Article", height=200)
        elif task_live == "extraction":
            fields["context"] = st.text_area("Passage", height=200)
            fields["question"] = st.text_input("Question")
        else:
            fields["question"] = st.text_area("Question" if task_live == "open_qa" else "Problem", height=120)
        code = st.text_input("Demo passcode", type="password") if passcode else None
        go = st.button("Route and answer", type="primary")

        if go:
            counter = usage_counter()
            today = dt.date.today().isoformat()
            if counter["day"] != today:
                counter.update(day=today, count=0)
            if passcode and code != passcode:
                st.error("Wrong passcode. The replay tabs are open to everyone.")
            elif counter["count"] >= limit:
                st.error("Today's live-request limit is used up. Try the replay tabs.")
            elif not all(v.strip() for v in fields.values()):
                st.warning("Fill in every field.")
            else:
                counter["count"] += 1
                item = {"id": "live", "task": task_live, "input": fields}
                router = load_router()
                p = float(router.p_cheap_passes([item])[0])
                tier = cheap if p >= meta["threshold"] else fb
                m = meta["models"][tier]
                limit_tokens = meta["max_tokens_by_task"].get(task_live, meta["max_tokens"])
                messages = task_messages(item)
                from openai import OpenAI

                api = OpenAI(base_url="https://api.tokenfactory.nebius.com/v1/", api_key=key, timeout=120)
                with tracing.trace_request("route-and-answer", input=fields,
                                           metadata={"task": task_live, "p_small_passes": p, "routed_to": tier,
                                                     "threshold": meta["threshold"]}) as span:
                    with tracing.generation("answer", m["id"], messages, {"temperature": 0, "max_tokens": limit_tokens}) as gen:
                        t0 = time.perf_counter()
                        with st.spinner(f"Routed to {tier}; waiting for the answer…"):
                            r = api.chat.completions.create(model=m["id"], messages=messages, temperature=0,
                                                            max_tokens=limit_tokens)
                        ms = (time.perf_counter() - t0) * 1000
                        pt, ct = r.usage.prompt_tokens or 0, r.usage.completion_tokens or 0
                        cost = (pt * m["price_in"] + ct * m["price_out"]) / 1e6
                        text = r.choices[0].message.content or ""
                        gen.update(output=text, usage_details={"input": pt, "output": ct}, cost_details={"total": cost})
                    span.update(output={"model": tier, "cost_usd": cost, "latency_ms": round(ms)})
                    url = tracing.trace_url(span)

                other = meta["models"][fb if tier == cheap else cheap]
                alt_cost = (pt * other["price_in"] + ct * other["price_out"]) / 1e6
                a, b, cc = st.columns(3)
                a.metric("Routed to", tier, f"predicted {p:.0%} chance {cheap} passes", delta_color="off")
                b.metric("Cost of this answer", f"${cost:.6f}",
                         f"{fb} would cost ~${alt_cost:.6f}" if tier == cheap else f"{cheap} would cost ~${alt_cost:.6f}",
                         delta_color="off")
                cc.metric("Latency", f"{ms / 1000:.1f} s")
                st.markdown(text)
                if url:
                    st.caption(f"[Open the trace in Langfuse]({url})")
                st.caption(f"Live requests today: {counter['count']} of {limit}.")

# ---------------- How it works ----------------
with tab_about:
    q_def, c_def, _ = policy(items, cheap, fb, meta["threshold"])
    saving = 1 - c_def / single[fb][0]
    q_gap = (q_def - single[fb][1]) * 100
    st.markdown(f"""
**What it does.** A small classifier reads each prompt and predicts whether the cheap model ({cheap}) will get it
right. If it's confident enough, the request stays on {cheap}; otherwise it goes to {fb}.

**How it was tested.** 300 public prompts (MATH-500 levels 4–5, HotpotQA hard, CNN/DailyMail, Dolly open Q&A),
split 70/30. Every model answered every prompt. Maths and extraction are graded automatically; summaries and open
Q&A by an LLM judge that agrees with blind human labels 84% of the time. All reported numbers are on the 30% test
split; the router never saw it while training.

**What it found.**
- The largest model wasn't worth it: {fb} matched it at about a quarter of the price.
- At its default setting the router is {q_gap:+.1f} pts vs always-{fb} on quality and {saving:.0%} cheaper, mostly by sending easier maths to {cheap}.
- A cascade that asks {cheap} to check its own answers failed: it was 97% confident when right and 96% when wrong.
- Easy benchmarks (GSM8K, SQuAD) hid the trade-off entirely; every model scored 96–100%.

**Limits.** 90 test prompts, so per-task numbers move several points per prompt. The judge is least reliable on
summaries (67% agreement), so summary results are the least certain.

Code, data and the full decision log: [{REPO_URL.replace('https://', '')}]({REPO_URL})
""")
