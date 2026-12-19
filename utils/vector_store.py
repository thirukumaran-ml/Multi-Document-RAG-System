"""Compatibility shim for utils.vector_store."""

from retrieval.vector_store import (
    create_faiss_index,
    load_chunks,
    load_faiss_index,
    save_chunks,
    save_faiss_index,
)

__all__ = [
    "create_faiss_index",
    "load_chunks",
    "load_faiss_index",
    "save_chunks",
    "save_faiss_index",
]
