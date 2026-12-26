"""Read-only, local query monitoring. No model or provider calls."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

try:
    if "PUBLIC_DEMO_MODE" in st.secrets and not os.getenv("PUBLIC_DEMO_MODE"):
        os.environ["PUBLIC_DEMO_MODE"] = str(st.secrets["PUBLIC_DEMO_MODE"])
except Exception:
    pass

from core.config import get_settings
from core.query_log import DEFAULT_PATH
from ui_theme import (
    NODE_BAR_COLOR,
    apply_theme,
    card,
    fit,
    mode_scale,
    page_icon,
    render_footer,
    render_header,
    render_nav,
    style_chart,
    token_scale,
)

REFERENCE_MODEL = "gemini-2.5-flash"
REFERENCE_URL = "https://developers.googleblog.com/en/gemini-2-5-thinking-model-updates/"


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return value
    return None


def flag(value):
    return value if isinstance(value, bool) else None


def read_records(path):
    records, skipped = [], 0
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Not a JSON object")
            except ValueError:
                skipped += 1
                continue
            records.append(record)
    return records, skipped


def normalise(records):
    rows = []
    for i, r in enumerate(records, 1):
        g = r.get("guardrails")
        g = g if isinstance(g, dict) else {}
        nodes = r.get("latency_by_node_ms")
        nodes = nodes if isinstance(nodes, dict) else {}
        model = r.get("llm_model")
        model = model.removeprefix("models/") if isinstance(model, str) else None
        mode = r.get("mode")
        mode = mode if mode in ("standard", "agentic") else "unknown"
        score = g.get("support_score")
        score_known = isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score)
        rows.append({
            "query": i,
            "mode": mode,
            "model": model,
            "blocked": flag(r.get("blocked")),
            "abstained": flag(r.get("abstained")),
            "latency_ms": number(r.get("latency_ms")),
            "llm_calls": number(r.get("llm_calls")),
            "llm_attempts": number(r.get("llm_attempts")),
            "input_tokens": number(r.get("input_tokens")),
            "output_tokens": number(r.get("output_tokens")),
            "complete": flag(r.get("token_usage_complete")),
            "low_support": flag(g.get("low_support")) if score_known else None,
            "nodes": {k: number(v) for k, v in nodes.items() if number(v) is not None},
        })
    return pd.DataFrame(rows)


def estimate_cost(df, input_rate, output_rate):
    """Reference-rate estimate on complete observations of the exact model."""
    eligible = (
        df["complete"].eq(True)
        & df["model"].eq(REFERENCE_MODEL)
        & df["input_tokens"].notna()
        & df["output_tokens"].notna()
    )
    costs = (df["input_tokens"] * input_rate + df["output_tokens"] * output_rate) / 1_000_000
    return costs.where(eligible)


def count_rate(series):
    known = series.dropna()
    if len(known) == 0:
        return "N/A (n=0)"
    yes = int(known.eq(True).sum())
    return f"{yes}/{len(known)} ({yes / len(known):.1%})"


def summarize(df):
    normal = df[df["blocked"].eq(False)]
    latency = normal["latency_ms"].dropna() / 1000
    observed = df[df["input_tokens"].notna() & df["output_tokens"].notna()]
    complete = observed["complete"].eq(True).sum()
    costs = df["cost"].dropna()
    return {
        "Requests": len(df),
        "Blocked": count_rate(df["blocked"]),
        "Latency n": len(latency),
        "Median latency (s)": round(latency.median(), 2) if len(latency) else None,
        "P95 latency (s)": round(latency.quantile(.95), 2) if len(latency) else None,
        "Input tokens": int(observed["input_tokens"].sum()) if len(observed) else None,
        "Output tokens": int(observed["output_tokens"].sum()) if len(observed) else None,
        "Token records": len(observed),
        "Complete token records": int(complete),
        "Reference cost (USD)": float(costs.sum()) if len(costs) else None,
        "Cost records": len(costs),
        "Abstained (agentic)": count_rate(normal.loc[normal["mode"].eq("agentic"), "abstained"]),
        "Low support": count_rate(normal["low_support"]),
    }


@st.cache_data
def _load_normalised_log(path_str: str, mtime_ns: int, size: int) -> tuple[pd.DataFrame, int]:
    """Read and normalise JSONL query records, cached by file mtime and size."""
    records, skipped = read_records(path_str)
    if not records:
        return pd.DataFrame(), skipped
    return normalise(records), skipped


def render_dashboard(public_demo_mode: bool = False):
    if public_demo_mode:
        records = st.session_state.get("session_query_records", [])
        if not records:
            st.info(
                "No queries recorded in this session yet. Ask a question on the Chat page to view live session metrics."
            )
            return
        df = normalise(records)
    else:
        try:
            log_path = Path(DEFAULT_PATH)
            stat = log_path.stat()
            df, skipped = _load_normalised_log(str(log_path), stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            st.info("No query log yet. Enable QUERY_LOG_ENABLED and run a sample query in the main app.")
            return
        except (OSError, UnicodeError):
            st.warning("Could not read the local query log.")
            return
        if skipped:
            st.warning(f"Skipped {skipped} malformed JSONL records.")
        if df.empty:
            st.info("No valid query records yet.")
            return

    select_col, _ = st.columns([1, 3])
    with select_col:
        mode = st.selectbox("Pipeline", ["All", *sorted(df["mode"].unique())])
    df = df[df["mode"].eq(mode)].copy() if mode != "All" else df.copy()

    with st.expander("Reference cost assumptions"):
        st.markdown(
            "Historical Gemini 2.5 Flash text paid-tier rates "
            f"([Google's 2025 announcement]({REFERENCE_URL})). "
            "Current rates for this exact model could not be verified. "
            "Adjust these assumptions if you have confirmed rates."
        )
        c1, c2, c3 = st.columns(3)
        input_rate = c1.number_input("USD per million input tokens", min_value=0.0, value=0.30, step=0.05)
        output_rate = c2.number_input("USD per million output tokens", min_value=0.0, value=2.50, step=0.05)
        inr_rate = c3.number_input("Illustrative INR per USD", min_value=0.0, value=90.0, step=1.0)
        st.caption(
            f"Not an invoice: both USD and INR amounts are estimates using an illustrative, adjustable "
            f"₹{inr_rate:.2f}/USD reference rate (not a verified live exchange rate). Excludes unreported "
            "usage, hidden retries and any separate reasoning, cache or other charges not reflected in "
            "the recorded token counts. Actual free-tier charges may be zero."
        )
    df["cost"] = estimate_cost(df, input_rate, output_rate)
    s = summarize(df)

    st.subheader("Usage and cost")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Logged requests", s["Requests"])
    c2.metric("Input tokens", f'{s["Input tokens"]:,}' if s["Input tokens"] is not None else "N/A")
    c3.metric("Output tokens", f'{s["Output tokens"]:,}' if s["Output tokens"] is not None else "N/A")
    cost = s["Reference cost (USD)"]
    c4.metric(
        "Estimated API Cost",
        f"${cost:.6f}" if cost is not None else "N/A",
        delta=f"≈ ₹{cost * inr_rate:,.2f} INR" if cost is not None else None,
        delta_color="off",
    )
    st.caption(f'Token records: {s["Token records"]}/{len(df)}; complete: '
               f'{s["Complete token records"]}/{len(df)}; cost-eligible: {s["Cost records"]}/{len(df)}. '
               f"Token totals include observed partial counts; legacy missing counts are not zero. "
               f"INR equivalent uses an illustrative ₹{inr_rate:.2f}/USD rate (estimate only, not actual billing).")

    st.subheader("Performance and safety")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Median latency", f'{s["Median latency (s)"]:.2f} s' if s["Latency n"] else "N/A")
    c2.metric("Blocked", s["Blocked"])
    c3.metric("Agentic abstentions", s["Abstained (agentic)"])
    c4.metric("Low support", s["Low support"])
    st.caption(f'Latency excludes blocked and unknown-status requests (n={s["Latency n"]}). '
               "Rates use known flags only; low support is an embedding heuristic, not a hallucination rate.")

    with card():
        st.subheader("Pipeline comparison")
        comparison = pd.DataFrame([{"Pipeline": name, **summarize(group)}
                                   for name, group in df.groupby("mode")])
        st.dataframe(comparison, hide_index=True, **fit(st.dataframe))

    c1, c2 = st.columns(2)
    normal = df[df["blocked"].eq(False) & df["latency_ms"].notna()].copy()
    with c1:
        with card():
            st.subheader("Latency by request")
            if not normal.empty:
                normal["Seconds"] = normal["latency_ms"] / 1000
                chart = style_chart(
                    alt.Chart(
                        normal[["query", "mode", "Seconds"]]
                    ).mark_circle(size=75, opacity=0.88).encode(
                        x=alt.X("query:Q", title="Log sequence"),
                        y=alt.Y("Seconds:Q", title="Latency (s)",
                                scale=alt.Scale(zero=True)),
                        color=alt.Color("mode:N", title="Pipeline", scale=mode_scale()),
                        tooltip=[alt.Tooltip("query:Q", title="Log #"),
                                 alt.Tooltip("mode:N", title="Pipeline"),
                                 alt.Tooltip("Seconds:Q", title="Latency (s)", format=".2f")],
                    ).properties(height=300)
                )
                st.altair_chart(chart, **fit(st.altair_chart))
                st.caption("Log order, excluding blocked requests; not a controlled latency benchmark.")
            else:
                st.info("No eligible latency records.")
    with c2:
        with card():
            st.subheader("Observed tokens by pipeline")
            known = df.dropna(subset=["input_tokens", "output_tokens"])
            if not known.empty:
                totals = known.groupby("mode")[["input_tokens", "output_tokens"]].sum()
                token_long = totals.rename(columns={
                    "input_tokens": "Input",
                    "output_tokens": "Output"
                }).reset_index().melt(
                    id_vars="mode",
                    var_name="Token type",
                    value_name="Tokens"
                )
                chart = style_chart(
                    alt.Chart(token_long).mark_bar(cornerRadiusEnd=4).encode(
                        x=alt.X("Tokens:Q", stack="zero",
                                scale=alt.Scale(zero=True)),
                        y=alt.Y("mode:N", title="Pipeline"),
                        color=alt.Color("Token type:N", scale=token_scale()),
                        tooltip=[alt.Tooltip("mode:N", title="Pipeline"),
                                 alt.Tooltip("Token type:N", title="Token type"),
                                 alt.Tooltip("Tokens:Q", title="Tokens", format=",")],
                    ).properties(height=300)
                )
                st.altair_chart(chart, **fit(st.altair_chart))
                st.caption(f"Observed sums, not normalized per request (n={len(known)}).")
            else:
                st.info("No observed token counts.")

    node_rows = [{"Node": k, "Seconds": v / 1000}
                 for nodes in normal["nodes"] for k, v in nodes.items()]
    if node_rows:
        with card():
            st.subheader("Agent node latency")
            node_summary = pd.DataFrame(node_rows).groupby("Node")["Seconds"].agg(["mean", "count"])
            chart = style_chart(
                alt.Chart(
                    node_summary.reset_index()
                ).mark_bar(color=NODE_BAR_COLOR, cornerRadiusEnd=4).encode(
                    x=alt.X("mean:Q", title="Mean seconds",
                            scale=alt.Scale(zero=True)),
                    y=alt.Y("Node:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
                    tooltip=[alt.Tooltip("Node:N", title="Node"),
                             alt.Tooltip("mean:Q", title="Mean seconds", format=".2f"),
                             alt.Tooltip("count:Q", title="Queries with node")],
                )
            )
            st.altair_chart(chart, **fit(st.altair_chart))
            st.dataframe(node_summary.rename(columns={"mean": "Mean seconds", "count": "Queries with node"}),
                         **fit(st.dataframe))
            st.caption("Node times are cumulative within each recorded request; nodes may run more than once.")

    with st.expander("Recent records (no question text)"):
        columns = ["query", "mode", "model", "blocked", "latency_ms", "llm_calls",
                   "llm_attempts", "input_tokens", "output_tokens", "complete", "cost"]
        st.dataframe(df[columns].tail(20).iloc[::-1], hide_index=True, **fit(st.dataframe))

    if public_demo_mode:
        st.caption(
            "Current-session observations only. No questions, answers, or document text are stored or shared across visitors."
        )
    else:
        st.caption("Sample/demo data only. Do not expose a monitoring page containing real user activity publicly.")


def main():
    st.set_page_config(page_title="Monitoring | Agentic RAG", page_icon=page_icon(), layout="wide")
    apply_theme(max_width=1400)
    public_demo_mode = get_settings().public_demo_mode
    with st.sidebar:
        render_nav()
    if public_demo_mode:
        render_header(
            "Monitoring & Observability",
            "Current-session observations only. No shared logs or provider calls.",
            [("Session-only", "info"), ("No shared logs", "muted")],
            eyebrow="Agentic RAG",
        )
    else:
        render_header(
            "Monitoring & Observability",
            "Read-only local query-log telemetry. No model or provider calls.",
            [("Read-only", "muted"), ("Local log", "info")],
            eyebrow="Agentic RAG",
        )
    render_dashboard(public_demo_mode=public_demo_mode)
    render_footer()


if __name__ == "__main__":
    main()
