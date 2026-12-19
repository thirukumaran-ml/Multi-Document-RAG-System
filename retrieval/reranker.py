"""Lazy-loaded CPU cross-encoder reranker."""

import time

from core.config import get_settings
from core.exceptions import RAGError
from core.logging import get_logger
from core.schemas import RetrievedChunk

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Reranks candidate chunks with a sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str | None = None, model=None):
        self.model_name = model_name or get_settings().reranker_model
        self._model = model

    def _get_model(self):
        if self._model is None:
            start = time.perf_counter()
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name, device="cpu")
            except Exception as exc:
                logger.exception("Failed to load cross-encoder model '%s'.", self.model_name)
                raise RAGError(
                    f"Could not load reranker model '{self.model_name}'. "
                    "Check model availability and network access."
                ) from exc
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info("Loaded cross-encoder '%s' on CPU in %.1f ms.", self.model_name, elapsed_ms)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score (query, chunk.text) pairs and return top_k sorted by descending score."""
        if not candidates or top_k <= 0:
            return []

        model = self._get_model()
        pairs = [(query, rc.chunk.text) for rc in candidates]
        raw_scores = model.predict(pairs)

        scored = sorted(
            zip(candidates, raw_scores),
            key=lambda item: (-float(item[1]), item[0].chunk.chunk_id),
        )[:top_k]

        return [
            RetrievedChunk(
                chunk=rc.chunk,
                score=float(score),
                rank=rank,
                score_type="rerank",
            )
            for rank, (rc, score) in enumerate(scored, start=1)
        ]
