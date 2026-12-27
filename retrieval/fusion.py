"""Reciprocal Rank Fusion (RRF) and hybrid dense + BM25 retrieval."""

from collections.abc import Callable

from core.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    rank_lists: list[list[RetrievedChunk]],
    k: int = 60,
    top_n: int = 20,
) -> list[RetrievedChunk]:
    """Fuse ranked lists using RRF: score = sum(1 / (k + rank)).

    Merges duplicate ``chunk_id`` entries and breaks ties deterministically by:
    1. higher fused score,
    2. better (lower) best individual rank,
    3. lexicographically smaller ``chunk_id``.
    """
    if top_n <= 0:
        return []

    fused: dict[str, dict[str, object]] = {}
    for rank_list in rank_lists:
        for rc in rank_list:
            cid = rc.chunk.chunk_id
            contrib = 1.0 / (k + rc.rank)
            if cid not in fused:
                fused[cid] = {
                    "chunk": rc.chunk,
                    "score": contrib,
                    "best_rank": rc.rank,
                }
            else:
                fused[cid]["score"] = float(fused[cid]["score"]) + contrib
                fused[cid]["best_rank"] = min(int(fused[cid]["best_rank"]), rc.rank)

    ordered = sorted(
        fused.items(),
        key=lambda item: (-float(item[1]["score"]), int(item[1]["best_rank"]), item[0]),
    )[:top_n]

    return [
        RetrievedChunk(
            chunk=entry["chunk"],
            score=float(entry["score"]),
            rank=rank,
            score_type="rrf",
        )
        for rank, (_, entry) in enumerate(ordered, start=1)
    ]


def hybrid_retrieve(
    query: str,
    dense_fn: Callable[[str, int], list[RetrievedChunk]],
    bm25_fn: Callable[[str, int], list[RetrievedChunk]],
    pool_size: int = 20,
    rrf_k: int = 60,
    top_n: int = 20,
) -> list[RetrievedChunk]:
    """Run dense top-N and BM25 top-N retrievers and fuse with RRF."""
    dense_results = dense_fn(query, pool_size)
    bm25_results = bm25_fn(query, pool_size)
    return reciprocal_rank_fusion([dense_results, bm25_results], k=rrf_k, top_n=top_n)
