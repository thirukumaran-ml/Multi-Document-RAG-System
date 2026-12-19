"""Semantic similarity retrieval returning ranked RetrievedChunk objects."""

import numpy as np

from core.schemas import Chunk, RetrievedChunk


def retrieve_relevant_chunks(
    query: str,
    model,
    index,
    chunks: list[Chunk],
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Retrieve the top-k most relevant chunks from the FAISS index."""
    if not chunks or index.ntotal == 0:
        return []

    effective_k = min(top_k, len(chunks), index.ntotal)
    query_embedding = model.encode([query])

    distances, indices = index.search(
        np.array(query_embedding).astype("float32"),
        effective_k,
    )

    results: list[RetrievedChunk] = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        if idx < 0 or idx >= len(chunks):
            continue
        results.append(
            RetrievedChunk(
                chunk=chunks[idx],
                score=float(dist),
                rank=rank,
                score_type="distance",
            )
        )

    return results
