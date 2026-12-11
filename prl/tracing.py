"""Optional Langfuse tracing. Everything works without it; with keys set, each live request becomes one
trace: a "route" span (the v1 decision) and an "answer" generation (model, tokens, cost, latency).

Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL (EU: https://cloud.langfuse.com)
in .env locally, or in Streamlit secrets when hosted.
"""
from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext


def enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


_client = None


def client():
    global _client
    if _client is None and enabled():
        try:
            from langfuse import Langfuse

            _client = Langfuse(base_url=os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
                               or "https://cloud.langfuse.com")
        except Exception as exc:  # tracing must never break the app
            print(f"Langfuse disabled: {exc}")
    return _client


class _Noop:
    trace_id = None

    def update(self, **_):
        return self


@contextmanager
def trace_request(name: str, input: dict, metadata: dict, session_id: str | None = None,
                  tags: list[str] | None = None):
    """Yields the root span (or a no-op). Use span.update(output=..., metadata=...) inside.

    session_id groups all requests from one visitor's browser session in Langfuse's Sessions view.
    """
    lf = client()
    if not lf:
        yield _Noop()
        return
    try:
        cm = lf.start_as_current_observation(name=name, as_type="span", input=input, metadata=metadata)
    except Exception as exc:
        print(f"Langfuse span failed: {exc}")
        yield _Noop()
        return
    with cm as span:
        try:
            from langfuse import propagate_attributes

            attrs = propagate_attributes(session_id=session_id, tags=tags, trace_name=name)
        except Exception as exc:  # older SDKs: trace still recorded, just without session/tags
            print(f"Langfuse session/tags not set: {exc}")
            attrs = nullcontext()
        with attrs:
            yield span
    try:
        lf.flush()
    except Exception:
        pass


def generation(name: str, model: str, input, model_parameters: dict | None = None):
    lf = client()
    if not lf:
        return nullcontext(_Noop())
    try:
        return lf.start_as_current_observation(name=name, as_type="generation", model=model, input=input,
                                               model_parameters=model_parameters or {})
    except Exception as exc:
        print(f"Langfuse generation failed: {exc}")
        return nullcontext(_Noop())


def trace_url(span) -> str | None:
    lf = client()
    tid = getattr(span, "trace_id", None)
    if not (lf and tid):
        return None
    try:
        return lf.get_trace_url(trace_id=tid)
    except Exception:
        return None
