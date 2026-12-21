"""Mock-only unit tests for the Phase 4 LangGraph Agentic RAG workflow."""

from types import SimpleNamespace

from agents.graph import build_agent_graph, run_agent
from agents.prompts import ABSTAIN_MESSAGE
from core.config import Settings
from core.schemas import Chunk, RetrievedChunk


class FakeLLM:
    """Returns queued responses in order and records all received prompts."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        content = self._responses.pop(0) if self._responses else ""
        return SimpleNamespace(content=content)


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="doc.pdf::11112222::p2::c0",
                document_id="11112222",
                filename="doc.pdf",
                page=2,
                text="Supervised learning trains models using labeled input-output pairs.",
            ),
            score=0.95,
            rank=1,
            score_type="rerank",
        )
    ]


def test_chitchat_routes_to_direct_answer_without_retrieval():
    llm = FakeLLM(['{"needs_retrieval": false, "standalone_query": "hi"}', "Hello! How can I help?"])
    retrieved_calls = []

    def fake_retrieve(q: str, k: int):
        retrieved_calls.append((q, k))
        return _sample_chunks()

    graph = build_agent_graph(llm, fake_retrieve, Settings(_env_file=None))
    resp = run_agent("hi", thread_id="t1", graph=graph)
    assert resp.answer == "Hello! How can I help?"
    assert resp.sources == []
    assert resp.abstained is False
    assert resp.llm_calls == 2
    assert retrieved_calls == []
    assert [step["node"] for step in resp.trace] == ["route_and_condense", "direct_answer"]


def test_followup_question_uses_history_for_condensation():
    llm = FakeLLM([
        '{"needs_retrieval": true, "standalone_query": "What is supervised learning?"}',
        '{"sufficient": true, "reason": "Found definition."}',
        "Supervised learning uses labeled data [doc.pdf, p.2].",
        '{"needs_retrieval": true, "standalone_query": "What are examples of supervised learning?"}',
        '{"sufficient": true, "reason": "Found examples."}',
        "Examples include classification and regression [doc.pdf, p.2].",
    ])
    queries = []

    def fake_retrieve(q: str, k: int):
        queries.append(q)
        return _sample_chunks()

    graph = build_agent_graph(llm, fake_retrieve, Settings(_env_file=None))
    run_agent("Tell me about supervised learning", thread_id="conv1", graph=graph)
    resp2 = run_agent("What are its examples?", thread_id="conv1", graph=graph)

    assert "Tell me about supervised learning" in llm.prompts[3]
    assert queries[1] == "What are examples of supervised learning?"
    assert resp2.standalone_query == "What are examples of supervised learning?"


def test_sufficient_grade_generates_once_with_zero_attempts():
    llm = FakeLLM([
        '{"needs_retrieval": true, "standalone_query": "supervised learning"}',
        '{"sufficient": true, "reason": "Context directly answers."}',
        "Supervised learning uses labeled pairs [doc.pdf, p.2].",
    ])
    graph = build_agent_graph(llm, lambda q, k: _sample_chunks(), Settings(_env_file=None))
    resp = run_agent("What is supervised learning?", thread_id="t2", graph=graph)
    assert resp.attempts == 0
    assert resp.llm_calls == 3
    assert resp.abstained is False
    assert len(resp.sources) == 1
    assert [s["node"] for s in resp.trace] == ["route_and_condense", "retrieve", "grade", "generate"]


def test_insufficient_then_sufficient_rewrites_once():
    llm = FakeLLM([
        '{"needs_retrieval": true, "standalone_query": "initial query"}',
        '{"sufficient": false, "reason": "Missing definition."}',
        "supervised learning labeled data",
        '{"sufficient": true, "reason": "Now sufficient."}',
        "Answer after rewrite [doc.pdf, p.2].",
    ])
    queries = []

    def fake_retrieve(q: str, k: int):
        queries.append(q)
        return _sample_chunks()

    graph = build_agent_graph(llm, fake_retrieve, Settings(_env_file=None))
    resp = run_agent("Explain it", thread_id="t3", graph=graph)
    assert resp.attempts == 1
    assert resp.llm_calls == 5
    assert resp.abstained is False
    assert queries == ["initial query", "supervised learning labeled data"]
    assert resp.answer == "Answer after rewrite [doc.pdf, p.2]."


def test_always_insufficient_hits_max_attempts_and_abstains():
    llm = FakeLLM([
        '{"needs_retrieval": true, "standalone_query": "q0"}',
        '{"sufficient": false, "reason": "no"}',
        "q1",
        '{"sufficient": false, "reason": "still no"}',
        "q2",
        '{"sufficient": false, "reason": "nope"}',
    ])
    s = Settings(_env_file=None, AGENT_MAX_ATTEMPTS=2)
    graph = build_agent_graph(llm, lambda q, k: _sample_chunks(), s)
    resp = run_agent("Unanswerable question", thread_id="t4", graph=graph)
    assert resp.attempts == 2
    assert resp.abstained is True
    assert resp.answer == ABSTAIN_MESSAGE
    assert resp.llm_calls == 6
    assert resp.trace[-1]["node"] == "abstain"


def test_duplicate_rewrite_stops_retrying_and_abstains():
    llm = FakeLLM([
        '{"needs_retrieval": true, "standalone_query": "same query"}',
        '{"sufficient": false, "reason": "missing"}',
        "Same  Query",  # normalized identical to previous
    ])
    graph = build_agent_graph(llm, lambda q, k: _sample_chunks(), Settings(_env_file=None, AGENT_MAX_ATTEMPTS=2))
    resp = run_agent("same query", thread_id="t5", graph=graph)
    assert resp.attempts == 1
    assert resp.abstained is True
    assert resp.answer == ABSTAIN_MESSAGE
    assert resp.trace[-1]["node"] == "abstain"


def test_json_parse_failure_fallbacks():
    llm = FakeLLM([
        "not json at all",  # route_and_condense fallback -> retrieve original question
        "also not json",    # grade fallback -> sufficient=True -> generate
        "Fallback generated answer.",
    ])
    graph = build_agent_graph(llm, lambda q, k: _sample_chunks(), Settings(_env_file=None))
    resp = run_agent("What is PCA?", thread_id="t6", graph=graph)
    assert resp.abstained is False
    assert resp.standalone_query == "What is PCA?"
    assert resp.answer == "Fallback generated answer."
    assert resp.llm_calls == 3
    assert len(resp.trace) == 4


def _make_chunk(cid: str, text: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(chunk_id=cid, document_id="11112222", filename="doc.pdf", page=1, text=text),
            score=0.9,
            rank=1,
            score_type="rerank",
        )
    ]


def test_agentic_v2_abstain_returns_first_attempt_chunks_and_preserves_key_terms():
    llm = FakeLLM([
        '{"needs_retrieval": true, "standalone_query": "K-means centroids (3, 9.5)"}',
        '{"sufficient": false, "reason": "Missing points."}',
        "K-means centroids (3, 9.5) cluster assignment",
        '{"sufficient": false, "reason": "Still missing."}',
        "K-means centroids (3, 9.5) Euclidean distance",
        '{"sufficient": false, "reason": "Nope."}',
    ])
    first = _make_chunk("doc.pdf::11112222::p1::c0", "First attempt evidence")
    second = _make_chunk("doc.pdf::11112222::p2::c0", "Second attempt evidence")
    third = _make_chunk("doc.pdf::11112222::p3::c0", "Third attempt evidence")
    pools = [first, second, third]

    def fake_retrieve(q: str, k: int):
        return pools.pop(0)

    graph = build_agent_graph(
        llm,
        fake_retrieve,
        Settings(_env_file=None, AGENT_MAX_ATTEMPTS=2),
        agent_version="v2",
    )
    resp = run_agent("K-means centroids (3, 9.5)", thread_id="v2_abstain", graph=graph)
    assert resp.abstained is True
    assert resp.attempts == 2
    assert resp.sources[0].chunk.chunk_id == "doc.pdf::11112222::p1::c0"
    assert "Keep ALL key terms" in llm.prompts[2]
    assert "K-means centroids (3, 9.5) cluster assignment" in llm.prompts[4]


def test_agentic_v2_stops_on_repeat_of_earlier_query_and_uses_sufficient_attempt():
    llm = FakeLLM([
        '{"needs_retrieval": true, "standalone_query": "initial query"}',
        '{"sufficient": false, "reason": "no"}',
        "second query",
        '{"sufficient": false, "reason": "no"}',
        "Initial Query",  # repeats attempt 0 (non-adjacent)
    ])
    first = _make_chunk("doc.pdf::11112222::p1::c0", "First chunk")
    second = _make_chunk("doc.pdf::11112222::p2::c0", "Second chunk")
    pools = [first, second]

    graph = build_agent_graph(
        llm,
        lambda q, k: pools.pop(0),
        Settings(_env_file=None, AGENT_MAX_ATTEMPTS=2),
        agent_version="v2",
    )
    resp = run_agent("initial query", thread_id="v2_dup", graph=graph)
    assert resp.abstained is True
    assert resp.attempts == 2
    assert resp.sources[0].chunk.chunk_id == "doc.pdf::11112222::p1::c0"

    llm_ok = FakeLLM([
        '{"needs_retrieval": true, "standalone_query": "q0"}',
        '{"sufficient": false, "reason": "no"}',
        "q0 synonym",
        '{"sufficient": true, "reason": "Found it."}',
        "Grounded answer [doc.pdf, p.2].",
    ])
    pools_ok = [first, second]
    graph_ok = build_agent_graph(
        llm_ok,
        lambda q, k: pools_ok.pop(0),
        Settings(_env_file=None, AGENT_MAX_ATTEMPTS=2),
        agent_version="v2",
    )
    resp_ok = run_agent("q0", thread_id="v2_ok", graph=graph_ok)
    assert resp_ok.abstained is False
    assert resp_ok.attempts == 1
    assert resp_ok.sources[0].chunk.chunk_id == "doc.pdf::11112222::p2::c0"
