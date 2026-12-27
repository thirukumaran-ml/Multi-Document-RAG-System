"""Pure retrieval, abstention, and clarification evaluation metrics (no I/O)."""

import re

_ABSTENTION_PHRASES = (
    "could not find the answer",
    "could not find enough information",
    "cannot find the answer",
    "not available in the context",
    "not available in the provided",
    "not mentioned in the",
    "not provided in the",
    "no information about",
    "cannot be answered from",
    "does not contain",
    "not in the context",
    "not in the provided document",
)

_CLARIFICATION_PHRASES = (
    "could you clarify",
    "please clarify",
    "please specify",
    "can you specify",
    "which one",
    "which model",
    "which algorithm",
    "which method",
    "what do you mean by",
    "more context",
    "more specific",
    "ambiguous",
    "underspecified",
    "referring to",
)


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for chunk-agnostic text matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def is_snippet_hit(
    snippet: str,
    chunk_text: str,
    overlap_threshold: float = 0.8,
) -> bool:
    """Return True if normalized snippet is in chunk_text or token overlap >= threshold."""
    norm_snippet = normalize_text(snippet)
    norm_chunk = normalize_text(chunk_text)
    if not norm_snippet or not norm_chunk:
        return False
    if norm_snippet in norm_chunk:
        return True

    snippet_tokens = _tokenize(norm_snippet)
    if not snippet_tokens:
        return False
    chunk_tokens = _tokenize(norm_chunk)
    overlap = len(snippet_tokens & chunk_tokens) / len(snippet_tokens)
    return overlap >= overlap_threshold


def hit_at_k(
    gold_snippets: list[str],
    retrieved_chunks: list[str],
    k: int,
    overlap_threshold: float = 0.8,
) -> float:
    """Return 1.0 if any gold snippet is matched in the top-k chunks, else 0.0."""
    top_chunks = retrieved_chunks[:k]
    for chunk in top_chunks:
        if any(is_snippet_hit(s, chunk, overlap_threshold) for s in gold_snippets):
            return 1.0
    return 0.0


def recall_at_k(
    gold_snippets: list[str],
    retrieved_chunks: list[str],
    k: int,
    overlap_threshold: float = 0.8,
) -> float:
    """Return the fraction of gold snippets matched in the top-k chunks."""
    if not gold_snippets:
        return 0.0
    top_chunks = retrieved_chunks[:k]
    found = sum(
        1
        for snippet in gold_snippets
        if any(is_snippet_hit(snippet, chunk, overlap_threshold) for chunk in top_chunks)
    )
    return found / len(gold_snippets)


def reciprocal_rank(
    gold_snippets: list[str],
    retrieved_chunks: list[str],
    overlap_threshold: float = 0.8,
) -> float:
    """Return 1/rank of the first retrieved chunk matching any gold snippet, else 0.0."""
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if any(is_snippet_hit(s, chunk, overlap_threshold) for s in gold_snippets):
            return 1.0 / rank
    return 0.0


def is_abstention(answer: str) -> bool:
    """Heuristic check for whether an answer abstains due to missing context."""
    norm = normalize_text(answer)
    return any(phrase in norm for phrase in _ABSTENTION_PHRASES)


def is_clarification(answer: str) -> bool:
    """Heuristic check for whether an answer asks the user to clarify an ambiguous query."""
    norm = normalize_text(answer)
    return any(phrase in norm for phrase in _CLARIFICATION_PHRASES)


def evaluate_question(
    category: str,
    gold_snippets: list[str],
    retrieved_chunks: list[str],
    answer: str,
    overlap_threshold: float = 0.8,
) -> dict[str, float | bool | None]:
    """Compute per-question metrics.

    Evidence-dependent retrieval metrics are skipped (returned as ``None``)
    whenever ``gold_snippets`` is empty or ``category == "unanswerable"``.
    """
    skip_retrieval = category == "unanswerable" or not gold_snippets

    if skip_retrieval:
        retrieval_metrics: dict[str, float | None] = {
            "hit_1": None,
            "hit_3": None,
            "hit_5": None,
            "recall_1": None,
            "recall_3": None,
            "recall_5": None,
            "mrr": None,
        }
    else:
        retrieval_metrics = {
            "hit_1": hit_at_k(gold_snippets, retrieved_chunks, 1, overlap_threshold),
            "hit_3": hit_at_k(gold_snippets, retrieved_chunks, 3, overlap_threshold),
            "hit_5": hit_at_k(gold_snippets, retrieved_chunks, 5, overlap_threshold),
            "recall_1": recall_at_k(gold_snippets, retrieved_chunks, 1, overlap_threshold),
            "recall_3": recall_at_k(gold_snippets, retrieved_chunks, 3, overlap_threshold),
            "recall_5": recall_at_k(gold_snippets, retrieved_chunks, 5, overlap_threshold),
            "mrr": reciprocal_rank(gold_snippets, retrieved_chunks, overlap_threshold),
        }

    return {
        **retrieval_metrics,
        "abstained": is_abstention(answer) if category == "unanswerable" else None,
        "clarification_requested": is_clarification(answer) if category == "ambiguous" else None,
    }
