"""Mock-only unit tests for BM25, RRF fusion, cross-encoder reranker, and retrieval modes."""

import pytest

from core.config import Settings
from core.exceptions import RAGError
from core.schemas import Chunk, RetrievedChunk
from generation.rag_pipeline import build_retrieval_strategy
from retrieval.bm25 import BM25Index, tokenize
from retrieval.fusion import hybrid_retrieve, reciprocal_rank_fusion
from retrieval.reranker import CrossEncoderReranker


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, filename="doc.pdf", page=1, text=text)


def test_tokenize_behavior():
    assert tokenize("A Supervised Learning Model, v2!") == ["supervised", "learning", "model", "v2"]
    assert tokenize("I a x") == []
    assert tokenize("") == []


def test_bm25_ranks_toy_corpus_and_edge_cases():
    chunks = [
        _chunk("c1", "supervised learning uses labeled training data"),
        _chunk("c2", "kmeans clustering partitions unlabeled observations"),
        _chunk("c3", "reinforcement learning maximizes cumulative reward"),
    ]
    idx = BM25Index(chunks)
    res = idx.search("kmeans clustering", top_n=10)
    assert len(res) == 3  # top_n capped at corpus size
    assert res[0].chunk.chunk_id == "c2"
    assert res[0].rank == 1
    assert res[0].score_type == "bm25"

    assert idx.search("", top_n=5) == []
    assert idx.search("a b", top_n=5) == []
    assert BM25Index([]).search("kmeans", top_n=5) == []


def test_rrf_hand_computed_scores_and_tie_breaking():
    c_a = _chunk("a", "alpha")
    c_b = _chunk("b", "beta")
    c_c = _chunk("c", "gamma")

    list1 = [
        RetrievedChunk(chunk=c_a, score=0.1, rank=1, score_type="distance"),
        RetrievedChunk(chunk=c_b, score=0.2, rank=2, score_type="distance"),
    ]
    list2 = [
        RetrievedChunk(chunk=c_b, score=3.0, rank=1, score_type="bm25"),
        RetrievedChunk(chunk=c_c, score=2.0, rank=2, score_type="bm25"),
    ]

    fused = reciprocal_rank_fusion([list1, list2], k=60, top_n=5)
    assert [r.chunk.chunk_id for r in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert fused[2].score == pytest.approx(1 / 62)
    assert all(r.score_type == "rrf" for r in fused)

    # Deterministic tie-breaking: same score -> better best-rank, then chunk_id
    c_d = _chunk("d", "delta")
    tie_list1 = [RetrievedChunk(chunk=c_d, score=1.0, rank=1)]
    tie_list2 = [RetrievedChunk(chunk=c_a, score=1.0, rank=1)]
    tied = reciprocal_rank_fusion([tie_list1, tie_list2], k=60, top_n=2)
    assert [r.chunk.chunk_id for r in tied] == ["a", "d"]


def test_hybrid_retrieve_with_fake_retrievers():
    c1 = _chunk("c1", "first")
    c2 = _chunk("c2", "second")
    dense_fn = lambda q, n: [RetrievedChunk(chunk=c1, score=0.1, rank=1, score_type="distance")]
    bm25_fn = lambda q, n: [
        RetrievedChunk(chunk=c2, score=5.0, rank=1, score_type="bm25"),
        RetrievedChunk(chunk=c1, score=2.0, rank=2, score_type="bm25"),
    ]
    out = hybrid_retrieve("query", dense_fn, bm25_fn, pool_size=20, rrf_k=60, top_n=2)
    assert out[0].chunk.chunk_id == "c1"
    assert out[0].score_type == "rrf"
    assert len(out) == 2


def test_reranker_orders_and_limits_top_k():
    class FakeCrossEncoder:
        def predict(self, pairs):
            return [0.2, 0.9, 0.5]

    candidates = [
        RetrievedChunk(chunk=_chunk("c1", "low"), score=0.1, rank=1),
        RetrievedChunk(chunk=_chunk("c2", "high"), score=0.1, rank=2),
        RetrievedChunk(chunk=_chunk("c3", "mid"), score=0.1, rank=3),
    ]
    rr = CrossEncoderReranker(model=FakeCrossEncoder())
    ranked = rr.rerank("query", candidates, top_k=2)
    assert [r.chunk.chunk_id for r in ranked] == ["c2", "c3"]
    assert [r.rank for r in ranked] == [1, 2]
    assert ranked[0].score == pytest.approx(0.9)
    assert all(r.score_type == "rerank" for r in ranked)


def test_reranker_load_failure_raises_rag_error(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("offline")

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", _boom)
    rr = CrossEncoderReranker(model_name="fake/missing-model")
    with pytest.raises(RAGError, match="Could not load reranker model"):
        rr.rerank("q", [RetrievedChunk(chunk=_chunk("c1", "text"), score=0.1, rank=1)], top_k=1)


def test_retrieval_mode_defaults_and_strategy_selection():
    s = Settings(_env_file=None)
    assert s.retrieval_mode == "vector"

    chunks = [_chunk("c1", "supervised learning"), _chunk("c2", "kmeans clustering")]
    fake_dense = lambda query, model, index, chunks, top_k: [
        RetrievedChunk(chunk=chunks[0], score=0.1, rank=1, score_type="distance")
    ]

    class FakeRR:
        def rerank(self, q, cands, top_k=5):
            return [RetrievedChunk(chunk=cands[0].chunk, score=0.99, rank=1, score_type="rerank")]

    vec_fn = build_retrieval_strategy("vector", None, None, chunks, s, dense_fn=fake_dense)
    assert vec_fn("q", 1)[0].score_type == "distance"

    bm25_fn = build_retrieval_strategy("bm25", None, None, chunks, s, dense_fn=fake_dense)
    assert bm25_fn("kmeans", 1)[0].score_type == "bm25"

    hyb_fn = build_retrieval_strategy("hybrid", None, None, chunks, s, dense_fn=fake_dense)
    assert hyb_fn("supervised", 1)[0].score_type == "rrf"

    rr_fn = build_retrieval_strategy("hybrid_rerank", None, None, chunks, s, reranker=FakeRR(), dense_fn=fake_dense)
    assert rr_fn("supervised", 1)[0].score_type == "rerank"

    with pytest.raises(ValueError, match="Unknown retrieval_mode"):
        build_retrieval_strategy("invalid", None, None, chunks, s, dense_fn=fake_dense)
