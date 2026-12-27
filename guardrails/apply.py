"""Glue between the guardrail checks and the two entry points (standard pipeline and agent).

Everything here is switchable: set GUARDRAILS_ENABLED=false (and QUERY_LOG_ENABLED=false)
to reproduce the earlier evaluation runs exactly.
"""
from __future__ import annotations

import logging
import time

from core.query_log import log_query
from core.schemas import AnswerResponse
from core.token_usage import new_usage, usage_fields
from guardrails.injection import GuardResult, check_input, flag_chunks
from guardrails.output_checks import default_embed_fn, groundedness, verify_citations

logger = logging.getLogger(__name__)

NO_SAFE_CONTEXT_MESSAGE = (
    "I could not find enough safe information in the uploaded documents to answer that."
)
_DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _on(settings, name: str) -> bool:
    return bool(getattr(settings, name, True))


def check_question(question: str, settings) -> GuardResult:
    """Input guard. Always allowed when guardrails are disabled."""
    if not _on(settings, "guardrails_enabled"):
        return GuardResult(True)
    return check_input(question, max_length=getattr(settings, "max_query_length", 2000))


def blocked_response(guard: GuardResult, started: float | None = None) -> AnswerResponse:
    latency = round((time.perf_counter() - started) * 1000, 2) if started else 0.0
    return AnswerResponse(
        answer=guard.message,
        sources=[],
        latency_ms=latency,
        guardrails={"blocked": True, "input_flags": list(guard.flags)},
        llm_calls=0,
        **usage_fields(new_usage()),
    )


def screen_chunks(chunks, settings):
    """Drop retrieved chunks that look like injected instructions.

    Returns (kept_chunks, flag_descriptions).
    """
    if not _on(settings, "guardrails_enabled") or not chunks:
        return list(chunks), []
    flags = flag_chunks([rc.chunk.text for rc in chunks])
    kept = [rc for rc, f in zip(chunks, flags) if not f]
    info = [
        f"{rc.chunk.filename}:p{rc.chunk.page}:{','.join(f)}"
        for rc, f in zip(chunks, flags)
        if f
    ]
    return kept, info


def run_output_checks(answer, chunks, settings, check_citations, embed_fn=None) -> dict:
    """Citation verification (optional) and groundedness. Returns a JSON-friendly dict of flags."""
    if not _on(settings, "guardrails_enabled"):
        return {}
    out: dict = {}
    if check_citations:
        pairs = [(rc.chunk.filename, rc.chunk.page) for rc in chunks]
        cit = verify_citations(answer, pairs)
        out["citations_total"] = cit["total"]
        out["citations_invalid"] = [f"{f} p.{p}" for f, p in cit["invalid"]]
        out["missing_citations"] = not cit["has_citations"]
    try:
        fn = embed_fn or default_embed_fn(getattr(settings, "embedding_model", _DEFAULT_EMBEDDING_MODEL))
        grd = groundedness(answer, [rc.chunk.text for rc in chunks], fn)
        out["support_score"] = None if grd["score"] is None else round(grd["score"], 4)
        out["low_support"] = grd["low_support"]
    except Exception as exc:  # noqa: BLE001 - a failed check must not break the answer
        logger.warning("Groundedness check failed: %s", exc)
    return out


def guardrail_warnings(g: dict | None) -> list[str]:
    """Human-readable warnings for the UI. Blocked messages are shown as the answer itself."""
    g = g or {}
    msgs = []
    if g.get("chunk_flags"):
        msgs.append("Some retrieved passages looked like instructions and were ignored.")
    if g.get("citations_invalid"):
        msgs.append("Some citations do not match the retrieved passages: " + ", ".join(g["citations_invalid"]))
    if g.get("missing_citations"):
        msgs.append("This answer does not cite its sources.")
    if g.get("low_support"):
        msgs.append("Low support: the answer may not be well supported by the retrieved passages. Check the sources.")
    return msgs


def _node_ms(trace) -> dict:
    out: dict = {}
    for step in trace or []:
        node = step.get("node", "?")
        out[node] = round(out.get(node, 0) + float(step.get("elapsed_ms", 0) or 0), 2)
    return out


def log_response(question: str, response: AnswerResponse, mode: str, settings) -> None:
    """Append one record to the query log (never raises)."""
    if not _on(settings, "query_log_enabled"):
        return
    g = response.guardrails or {}
    log_query(
        {
            "mode": mode,
            "retrieval_mode": getattr(
                settings, "agent_retrieval_mode" if mode == "agentic" else "retrieval_mode", None
            ),
            "llm_model": getattr(settings, "llm_model", None),
            "question": question,
            "latency_ms": response.latency_ms,
            "latency_by_node_ms": _node_ms(getattr(response, "trace", None)),
            "attempts": getattr(response, "attempts", None),
            "llm_calls": getattr(response, "llm_calls", None),
            "llm_attempts": response.llm_attempts,
            "usage_calls": response.usage_calls,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "token_usage_complete": response.token_usage_complete,
            "abstained": getattr(response, "abstained", None),
            "blocked": bool(g.get("blocked", False)),
            "n_sources": len(response.sources or []),
            "guardrails": g,
        }
    )
