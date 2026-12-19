"""Tests for retrieval.vector_store FAISS + JSON persistence and legacy pkl error."""

import numpy as np
import pytest

from core.exceptions import VectorStoreNotFoundError
from core.schemas import Chunk
from retrieval.vector_store import (
    create_faiss_index,
    load_chunks,
    load_faiss_index,
    save_chunks,
    save_faiss_index,
)


def test_vector_store_save_load_round_trip(tmp_path):
    chunks = [
        Chunk(chunk_id="doc.pdf::abcd1234::p1::c0", document_id="abcd1234", filename="doc.pdf", page=1, text="First chunk"),
        Chunk(chunk_id="doc.pdf::abcd1234::p2::c0", document_id="abcd1234", filename="doc.pdf", page=2, text="Second chunk"),
    ]
    embeddings = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype="float32")

    index = create_faiss_index(embeddings)
    index_path = str(tmp_path / "faiss_index.bin")
    chunks_path = str(tmp_path / "chunks.json")

    save_faiss_index(index, index_path)
    save_chunks(chunks, chunks_path)

    loaded_index = load_faiss_index(index_path)
    loaded_chunks = load_chunks(chunks_path)

    assert loaded_index.ntotal == 2
    assert loaded_chunks == chunks


def test_load_chunks_raises_for_legacy_pkl(tmp_path):
    (tmp_path / "chunks.pkl").write_bytes(b"legacy pickle")
    with pytest.raises(VectorStoreNotFoundError, match="chunks.pkl"):
        load_chunks(str(tmp_path / "chunks.json"))
