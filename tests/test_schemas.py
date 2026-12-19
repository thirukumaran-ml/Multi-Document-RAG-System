"""Tests for core.schemas validation, chunk_id, and document_id uniqueness."""

import pytest
from pydantic import ValidationError

from core.schemas import AnswerResponse, Chunk, QueryRequest, RetrievedChunk
from ingestion.pdf_loader import compute_document_id
from ingestion.text_splitter import split_pages


def test_chunk_valid_and_strips_whitespace():
    chunk = Chunk(
        chunk_id=Chunk.make_id("doc.pdf", 1, 0, document_id="a1b2c3d4"),
        document_id=" a1b2c3d4 ",
        filename=" doc.pdf ",
        page=1,
        text="  Hello RAG world  ",
    )
    assert chunk.chunk_id == "doc.pdf::a1b2c3d4::p1::c0"
    assert chunk.document_id == "a1b2c3d4"
    assert chunk.filename == "doc.pdf"
    assert chunk.text == "Hello RAG world"
    assert chunk.char_count == len("Hello RAG world")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_id": "id", "filename": "a.pdf", "page": 0, "text": "valid"},
        {"chunk_id": "id", "filename": "a.pdf", "page": 1, "text": "   "},
        {"chunk_id": "   ", "filename": "a.pdf", "page": 1, "text": "valid"},
        {"chunk_id": "id", "filename": "", "page": 1, "text": "valid"},
    ],
)
def test_chunk_invalid_raises_validation_error(kwargs):
    with pytest.raises(ValidationError):
        Chunk(**kwargs)


def test_query_request_validation():
    req = QueryRequest(question="  What is RAG?  ", top_k=3)
    assert req.question == "What is RAG?"
    assert req.top_k == 3

    with pytest.raises(ValidationError):
        QueryRequest(question="   ")

    with pytest.raises(ValidationError):
        QueryRequest(question="a" * 2001)


def test_answer_response_schema():
    chunk = Chunk(chunk_id="a::p1::c0", filename="a.pdf", page=1, text="content")
    rc = RetrievedChunk(chunk=chunk, score=0.25, rank=1)
    resp = AnswerResponse(answer="  Answer text  ", sources=[rc], latency_ms=10.5)
    assert resp.answer == "Answer text"
    assert resp.sources[0].rank == 1


def test_same_filename_different_content_produces_different_chunk_ids(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    file_a = dir_a / "report.pdf"
    file_b = dir_b / "report.pdf"
    file_a.write_bytes(b"PDF content version A")
    file_b.write_bytes(b"PDF content version B")

    doc_id_a = compute_document_id(str(file_a))
    doc_id_b = compute_document_id(str(file_b))
    assert doc_id_a != doc_id_b
    assert len(doc_id_a) == 8

    chunks_a = split_pages([{"document_id": doc_id_a, "filename": "report.pdf", "page": 1, "text": "Alpha text"}])
    chunks_b = split_pages([{"document_id": doc_id_b, "filename": "report.pdf", "page": 1, "text": "Beta text"}])
    assert chunks_a[0].chunk_id != chunks_b[0].chunk_id
    # Re-running with same inputs yields identical chunk_id (stability)
    chunks_a2 = split_pages([{"document_id": doc_id_a, "filename": "report.pdf", "page": 1, "text": "Alpha text"}])
    assert chunks_a[0].chunk_id == chunks_a2[0].chunk_id
