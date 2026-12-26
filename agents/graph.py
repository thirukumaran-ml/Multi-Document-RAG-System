"""Phase 4 LangGraph Agentic RAG workflow with MemorySaver checkpointing."""

import json
import re
import time
from collections.abc import Callable
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.prompts import (
    ABSTAIN_MESSAGE,
    DIRECT_ANSWER_PROMPT,
    GENERATE_PROMPT,
    GRADE_PROMPT,
    REWRITE_QUERY_PROMPT,
    REWRITE_QUERY_PROMPT_V2,
    ROUTE_AND_CONDENSE_PROMPT,
)
from core.config import Settings, get_settings
from core.logging import get_logger
from core.schemas import AnswerResponse, RetrievedChunk
from core.token_usage import new_usage, record_attempt, record_response, usage_fields
from generation.llm import extract_text
from guardrails.apply import (
    blocked_response,
    check_question,
    log_response,
    run_output_checks,
    screen_chunks,
)

logger = get_logger(__name__)

_TRANSIENT_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "timeout",
    "connection",
)


class AgentState(TypedDict, total=False):
    question: str
    history: list[dict[str, str]]
    standalone_query: str
    needs_retrieval: bool
    chunks: list[dict]
    first_chunks: list[dict]
    seen_queries: list[str]
    grade: dict[str, object]
    attempts: int
    duplicate_rewrite: bool
    answer: str
    sources: list[dict]
    abstained: bool
    trace: list[dict[str, object]]
    llm_calls: int
    guard_flags: list[str]
    token_usage: dict[str, int]


def _serialize_chunks(chunks: list[RetrievedChunk]) -> list[dict]:
    return [rc.model_dump() for rc in chunks]


def _deserialize_chunks(raw_chunks: list[dict | RetrievedChunk]) -> list[RetrievedChunk]:
    return [
        rc if isinstance(rc, RetrievedChunk) else RetrievedChunk.model_validate(rc)
        for rc in raw_chunks
    ]


def _parse_json_object(raw: str) -> dict | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except Exception:
            return None


def _invoke_llm_with_retry(llm, prompt: str, max_attempts: int = 3, usage: dict | None = None) -> str:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            record_attempt(usage)
            response = llm.invoke(prompt)
            record_response(usage, response)
            return extract_text(response.content)
        except Exception as exc:
            last_exc = exc
            is_transient = any(m in str(exc).lower() for m in _TRANSIENT_MARKERS)
            if not is_transient or attempt == max_attempts:
                break
            delay = 2 ** (attempt - 1)
            logger.warning("Transient agent LLM error (%d/%d); retrying in %ds.", attempt, max_attempts, delay)
            time.sleep(delay)
    raise last_exc if last_exc else RuntimeError("Unknown LLM error")


def _format_history(history: list[dict[str, str]], window_turns: int) -> str:
    if not history or window_turns <= 0:
        return "(none)"
    recent = history[-(window_turns * 2) :]
    return "\n".join(f"{t.get('role', 'user').capitalize()}: {t.get('content', '')}" for t in recent)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{rc.chunk.filename}, p.{rc.chunk.page}]\n{rc.chunk.text}" for rc in chunks
    )


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _trace_step(state: AgentState, node: str, info: str, start: float) -> list[dict[str, object]]:
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    return list(state.get("trace", [])) + [{"node": node, "info": info, "elapsed_ms": elapsed}]


def build_agent_graph(
    llm,
    retrieve_fn: Callable[[str, int], list[RetrievedChunk]],
    settings: Settings | None = None,
    checkpointer=None,
    agent_version: str = "v1",
):
    """Compile the LangGraph Agentic RAG state machine (v1 or v2)."""
    s = settings or get_settings()
    max_attempts = s.agent_max_attempts
    history_window = s.agent_history_window
    top_k = s.top_k
    is_v2 = agent_version == "v2"

    def invoke_with_usage(state: AgentState, prompt: str) -> tuple[str, dict]:
        usage = dict(state.get("token_usage", new_usage()))
        return _invoke_llm_with_retry(llm, prompt, usage=usage), usage

    def route_and_condense(state: AgentState) -> dict:
        t0 = time.perf_counter()
        prompt = ROUTE_AND_CONDENSE_PROMPT.format(
            history=_format_history(state.get("history", []), history_window),
            question=state["question"],
        )
        raw, usage = invoke_with_usage(state, prompt)
        parsed = _parse_json_object(raw)
        if parsed is None:
            logger.warning("route_and_condense JSON parse failed; falling back to retrieval.")
            needs_ret = True
            standalone = state["question"]
            info = "parse_fallback: retrieve=True"
        else:
            needs_ret = bool(parsed.get("needs_retrieval", True))
            standalone = str(parsed.get("standalone_query") or state["question"]).strip() or state["question"]
            info = f"needs_retrieval={needs_ret}; query={standalone}"
        return {
            "needs_retrieval": needs_ret,
            "standalone_query": standalone,
            "first_chunks": [],
            "seen_queries": [standalone],
            "attempts": 0,
            "duplicate_rewrite": False,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "token_usage": usage,
            "trace": _trace_step(state, "route_and_condense", info, t0),
        }

    def direct_answer(state: AgentState) -> dict:
        t0 = time.perf_counter()
        prompt = DIRECT_ANSWER_PROMPT.format(question=state["question"])
        answer, usage = invoke_with_usage(state, prompt)
        history = list(state.get("history", [])) + [
            {"role": "user", "content": state["question"]},
            {"role": "assistant", "content": answer},
        ]
        return {
            "answer": answer,
            "sources": [],
            "abstained": False,
            "history": history,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "token_usage": usage,
            "trace": _trace_step(state, "direct_answer", "answered without retrieval", t0),
        }

    def retrieve(state: AgentState) -> dict:
        t0 = time.perf_counter()
        query = state.get("standalone_query") or state["question"]
        chunks = retrieve_fn(query, top_k)
        chunks, flagged = screen_chunks(chunks, s)
        serialized = _serialize_chunks(chunks)
        note = f"; dropped {len(flagged)} suspicious chunk(s)" if flagged else ""
        update: dict = {
            "chunks": serialized,
            "guard_flags": list(state.get("guard_flags", [])) + flagged,
            "trace": _trace_step(state, "retrieve", f"retrieved {len(chunks)} chunk(s) for '{query}'{note}", t0),
        }
        if not state.get("first_chunks"):
            update["first_chunks"] = serialized
        return update

    def grade(state: AgentState) -> dict:
        t0 = time.perf_counter()
        chunks = _deserialize_chunks(state.get("chunks", [])[:top_k])
        if not chunks:
            g = {"sufficient": False, "reason": "No document chunks were retrieved."}
            return {
                "grade": g,
                "trace": _trace_step(state, "grade", f"sufficient=False ({g['reason']})", t0),
            }
        prompt = GRADE_PROMPT.format(
            question=state.get("standalone_query") or state["question"],
            context=_format_context(chunks),
        )
        raw, usage = invoke_with_usage(state, prompt)
        parsed = _parse_json_object(raw)
        if parsed is None:
            logger.warning("grade JSON parse failed; falling back to sufficient=True.")
            g = {"sufficient": True, "reason": "Fallback after JSON parse error."}
        else:
            g = {"sufficient": bool(parsed.get("sufficient", True)), "reason": str(parsed.get("reason", ""))}
        return {
            "grade": g,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "token_usage": usage,
            "trace": _trace_step(state, "grade", f"sufficient={g['sufficient']} ({g['reason']})", t0),
        }

    def rewrite_query(state: AgentState) -> dict:
        t0 = time.perf_counter()
        prev_q = state.get("standalone_query") or state["question"]
        seen = list(state.get("seen_queries") or [prev_q])
        reason = str(state.get("grade", {}).get("reason", "Insufficient evidence"))
        if is_v2:
            prompt = REWRITE_QUERY_PROMPT_V2.format(
                question=state["question"],
                previous_queries="; ".join(seen),
                reason=reason,
            )
        else:
            prompt = REWRITE_QUERY_PROMPT.format(
                question=state["question"], previous_query=prev_q, reason=reason
            )
        raw, usage = invoke_with_usage(state, prompt)
        new_q = raw.strip().strip('"')
        attempts = state.get("attempts", 0) + 1
        seen_norm = {_norm(q) for q in seen} if is_v2 else {_norm(prev_q)}
        if not new_q or _norm(new_q) in seen_norm:
            logger.warning("rewrite_query produced an identical or empty query; stopping retries.")
            return {
                "attempts": attempts,
                "duplicate_rewrite": True,
                "llm_calls": state.get("llm_calls", 0) + 1,
                "token_usage": usage,
                "trace": _trace_step(state, "rewrite_query", "duplicate query -> stopping retries", t0),
            }
        return {
            "standalone_query": new_q,
            "seen_queries": seen + [new_q],
            "attempts": attempts,
            "duplicate_rewrite": False,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "token_usage": usage,
            "trace": _trace_step(state, "rewrite_query", f"attempt {attempts}: '{new_q}'", t0),
        }

    def generate(state: AgentState) -> dict:
        t0 = time.perf_counter()
        raw_sources = state.get("chunks", [])[:top_k]
        sources = _deserialize_chunks(raw_sources)
        prompt = GENERATE_PROMPT.format(
            context=_format_context(sources),
            question=state.get("standalone_query") or state["question"],
        )
        answer, usage = invoke_with_usage(state, prompt)
        history = list(state.get("history", [])) + [
            {"role": "user", "content": state["question"]},
            {"role": "assistant", "content": answer},
        ]
        return {
            "answer": answer,
            "sources": raw_sources,
            "abstained": False,
            "history": history,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "token_usage": usage,
            "trace": _trace_step(state, "generate", f"generated answer from {len(sources)} source(s)", t0),
        }

    def abstain(state: AgentState) -> dict:
        t0 = time.perf_counter()
        if is_v2 and state.get("first_chunks"):
            raw_sources = state["first_chunks"][:top_k]
            info = f"abstained after {state.get('attempts', 0)} rewrite(s); kept first-attempt sources"
        else:
            raw_sources = state.get("chunks", [])[:top_k]
            info = f"abstained after {state.get('attempts', 0)} rewrite(s)"
        history = list(state.get("history", [])) + [
            {"role": "user", "content": state["question"]},
            {"role": "assistant", "content": ABSTAIN_MESSAGE},
        ]
        return {
            "answer": ABSTAIN_MESSAGE,
            "sources": raw_sources,
            "abstained": True,
            "history": history,
            "trace": _trace_step(state, "abstain", info, t0),
        }

    def _after_route(state: AgentState) -> str:
        return "retrieve" if state.get("needs_retrieval", True) else "direct_answer"

    def _after_grade(state: AgentState) -> str:
        if state.get("grade", {}).get("sufficient", False):
            return "generate"
        if state.get("attempts", 0) < max_attempts:
            return "rewrite_query"
        return "abstain"

    def _after_rewrite(state: AgentState) -> str:
        return "abstain" if state.get("duplicate_rewrite", False) else "retrieve"

    builder = StateGraph(AgentState)
    builder.add_node("route_and_condense", route_and_condense)
    builder.add_node("direct_answer", direct_answer)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade", grade)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("generate", generate)
    builder.add_node("abstain", abstain)

    builder.add_edge(START, "route_and_condense")
    builder.add_conditional_edges("route_and_condense", _after_route, ["retrieve", "direct_answer"])
    builder.add_edge("direct_answer", END)
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", _after_grade, ["generate", "rewrite_query", "abstain"])
    builder.add_conditional_edges("rewrite_query", _after_rewrite, ["retrieve", "abstain"])
    builder.add_edge("generate", END)
    builder.add_edge("abstain", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def run_agent(
    question: str,
    thread_id: str,
    graph,
    settings: Settings | None = None,
    embed_fn=None,
) -> AnswerResponse:
    """Invoke the compiled LangGraph agent for a single user turn and return AnswerResponse."""
    s = settings or get_settings()
    t0 = time.perf_counter()

    guard = check_question(question, s)
    if not guard.allowed:
        response = blocked_response(guard, t0)
        log_response(question, response, "agentic", s)
        return response

    final_state = graph.invoke(
        {
            "question": question,
            "trace": [],
            "llm_calls": 0,
            "attempts": 0,
            "duplicate_rewrite": False,
            "guard_flags": [],
            "token_usage": new_usage(),
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    answer = final_state.get("answer", ABSTAIN_MESSAGE)
    sources = _deserialize_chunks(final_state.get("sources", []))
    abstained = final_state.get("abstained", False)

    guardrails: dict = {"chunk_flags": list(final_state.get("guard_flags", []))}
    if sources and not abstained:
        guardrails.update(run_output_checks(answer, sources, s, check_citations=True, embed_fn=embed_fn))

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    response = AnswerResponse(
        answer=answer,
        sources=sources,
        latency_ms=latency_ms,
        trace=final_state.get("trace", []),
        attempts=final_state.get("attempts", 0),
        llm_calls=final_state.get("llm_calls", 0),
        standalone_query=final_state.get("standalone_query"),
        abstained=abstained,
        guardrails=guardrails,
        **usage_fields(final_state.get("token_usage")),
    )
    log_response(question, response, "agentic", s)
    return response
