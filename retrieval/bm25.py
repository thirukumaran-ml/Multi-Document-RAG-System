"""In-memory BM25 lexical retrieval over per-page Chunk objects."""

import re

from rank_bm25 import BM25Okapi

from core.schemas import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Deterministic tokenizer: lowercase, regex word tokens, drop length-1 tokens."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 1]


class BM25Index:
    """In-memory BM25Okapi index built directly from Chunk objects."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        tokenized = [tokenize(chunk.text) for chunk in self.chunks]
        self._has_tokens = any(tokenized)
        self._bm25 = BM25Okapi(tokenized) if self.chunks and self._has_tokens else None

    def search(self, query: str, top_n: int = 20) -> list[RetrievedChunk]:
        """Return up to top_n RetrievedChunk objects ranked by BM25 score (rank starts at 1)."""
        if not self.chunks or self._bm25 is None or top_n <= 0:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        effective_n = min(top_n, len(self.chunks))
        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: (-float(scores[i]), self.chunks[i].chunk_id),
        )[:effective_n]

        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=float(scores[idx]),
                rank=rank,
                score_type="bm25",
            )
            for rank, idx in enumerate(ranked_indices, start=1)
        ]


def build_bm25_index(chunks: list[Chunk]) -> BM25Index:
    """Construct an in-memory BM25Index from Chunk objects."""
    return BM25Index(chunks)
