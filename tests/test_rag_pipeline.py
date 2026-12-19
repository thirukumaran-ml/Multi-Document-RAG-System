"""Tests for generation.rag_pipeline with mocked embedder, retriever, and LLM."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.schemas import AnswerResponse, Chunk, RetrievedChunk
from generation.rag_pipeline import RAGPipeline


def test_transient_llm_error_retries_and_succeeds(monkeypatch):
    monkeypatch.setattr("generation.rag_pipeline.time.sleep", lambda _: None)

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        RuntimeError("503 Service Unavailable"),
        TimeoutError("Request timeout"),
        SimpleNamespace(content=[{"type": "text", "text": "Recovered answer"}]),
    ]

    chunk = Chunk(chunk_id="a::p1::c0", filename="a.pdf", page=1, text="Context text")
    mock_retriever = MagicMock(
        return_value=[RetrievedChunk(chunk=chunk, score=0.1, rank=1)]
    )

    pipeline = RAGPipeline(
        embedding_model=MagicMock(),
        llm=mock_llm,
        retriever_fn=mock_retriever,
    )
    pipeline.index = MagicMock()
    pipeline.chunks = [chunk]

    resp = pipeline.answer_question("What is this?")
    assert isinstance(resp, AnswerResponse)
    assert resp.answer == "Recovered answer"
    assert mock_llm.invoke.call_count == 3


def test_non_transient_llm_error_does_not_retry(monkeypatch):
    monkeypatch.setattr("generation.rag_pipeline.time.sleep", lambda _: None)

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = ValueError("Invalid API key")

    chunk = Chunk(chunk_id="a::p1::c0", filename="a.pdf", page=1, text="Context text")
    mock_retriever = MagicMock(
        return_value=[RetrievedChunk(chunk=chunk, score=0.1, rank=1)]
    )

    pipeline = RAGPipeline(
        embedding_model=MagicMock(),
        llm=mock_llm,
        retriever_fn=mock_retriever,
    )
    pipeline.index = MagicMock()
    pipeline.chunks = [chunk]

    resp = pipeline.answer_question("What is this?")
    assert mock_llm.invoke.call_count == 1
    assert "Unable to generate an answer" in resp.answer


def test_pipeline_returns_answer_response_with_sources():
    chunk1 = Chunk(chunk_id="doc.pdf::11112222::p1::c0", document_id="11112222", filename="doc.pdf", page=1, text="Supervised learning uses labeled data.")
    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = np.array([[0.1, 0.2, 0.3, 0.4]], dtype="float32")

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SimpleNamespace(
        content=[{"type": "text", "text": "Supervised learning uses labeled data.", "extras": {"signature": "sig"}}]
    )

    mock_retriever = MagicMock(
        return_value=[RetrievedChunk(chunk=chunk1, score=0.05, rank=1)]
    )

    pipeline = RAGPipeline(
        embedding_model=mock_embedder,
        llm=mock_llm,
        retriever_fn=mock_retriever,
    )
    pipeline.index = MagicMock()
    pipeline.chunks = [chunk1]

    resp = pipeline.answer_question("What is supervised learning?")
    assert isinstance(resp, AnswerResponse)
    assert resp.answer == "Supervised learning uses labeled data."
    assert len(resp.sources) == 1
    assert resp.sources[0].chunk.filename == "doc.pdf"
    assert resp.sources[0].chunk.page == 1
    assert resp.latency_ms is not None
