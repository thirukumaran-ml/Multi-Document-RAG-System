"""Output checks: citation verification and an embedding-based support (groundedness) score.

Both checks only produce FLAGS; they never edit or block the answer.
The groundedness score is a similarity proxy for "is this answer supported by the
retrieved text?". It is not hallucination detection.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Callable, Iterable

import numpy as np

# Matches bracketed/parenthesized blocks containing one or more .pdf citations.
_CITATION_BLOCK = re.compile(r"[\[(]([^\[\]()]*?\.pdf[^\[\]()]*?)[\])]", re.IGNORECASE)
_FILE_SPAN = re.compile(r"([^,;()\[\]]+?\.pdf)\b", re.IGNORECASE)
_PAGE_PREFIX = re.compile(r"^\s*,?\s*(?:pp?|pages?|pg)\.?\s*\d+", re.IGNORECASE)
_PAGE_TOKEN = re.compile(r"(\d+)\s*[-\u2013]\s*(\d+)|(\d+)")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_MAX_PAGE_RANGE = 50

DEFAULT_THRESHOLD = 0.40  # pre-declared; do not tune on dev results


def _norm_name(name: str) -> str:
    return os.path.basename(name.strip().replace("\\", "/")).lower()


def _parse_citation_block(inner: str) -> list[tuple[str, int]]:
    """Extract (filename, page) pairs from a single bracketed/parenthesized citation block."""
    file_matches = list(_FILE_SPAN.finditer(inner))
    if not file_matches:
        return []

    pairs: list[tuple[str, int]] = []
    for idx, match in enumerate(file_matches):
        filename = match.group(1).strip()
        tail_start = match.end()
        tail_end = file_matches[idx + 1].start() if idx + 1 < len(file_matches) else len(inner)
        tail = inner[tail_start:tail_end]
        if not _PAGE_PREFIX.match(tail):
            continue
        for tok in _PAGE_TOKEN.finditer(tail):
            if tok.group(1) is not None and tok.group(2) is not None:
                start_p, end_p = int(tok.group(1)), int(tok.group(2))
                if end_p >= start_p and (end_p - start_p) < _MAX_PAGE_RANGE:
                    pairs.extend((filename, p) for p in range(start_p, end_p + 1))
                else:
                    pairs.append((filename, start_p))
            elif tok.group(3) is not None:
                pairs.append((filename, int(tok.group(3))))
    return pairs


def _extract_citations(answer: str) -> list[tuple[str, int]]:
    cites: list[tuple[str, int]] = []
    for block in _CITATION_BLOCK.finditer(answer or ""):
        cites.extend(_parse_citation_block(block.group(1)))
    return cites


def verify_citations(answer: str, allowed_pairs: Iterable[tuple[str, int]]) -> dict:
    """Check that every cited (filename, page) exists among the chunks used.

    Returns {"total", "valid", "invalid": [(file, page)], "has_citations"}.
    """
    allowed = {(_norm_name(f), int(p)) for f, p in allowed_pairs}
    cites = _extract_citations(answer)
    valid_count = 0
    seen_invalid: set[tuple[str, int]] = set()
    invalid: list[tuple[str, int]] = []
    for f, p in cites:
        key = (_norm_name(f), p)
        if key in allowed:
            valid_count += 1
        elif key not in seen_invalid:
            seen_invalid.add(key)
            invalid.append((f, p))
    return {
        "total": len(cites),
        "valid": valid_count,
        "invalid": invalid,
        "has_citations": bool(cites),
    }


def _sentences(answer: str) -> list[str]:
    text = _CITATION_BLOCK.sub(
        lambda m: "" if _parse_citation_block(m.group(1)) else m.group(0),
        answer or "",
    )
    sents = (s.strip(" \t\u2022*-\u2013\u2014#>`") for s in _SENT_SPLIT.split(text))
    return [s for s in sents if len(s.split()) >= 4]


def groundedness(
    answer: str,
    chunk_texts: list[str],
    embed_fn: Callable[[list[str]], np.ndarray],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """Support score = mean over answer sentences of the max cosine similarity to any chunk.

    `embed_fn` maps a list of strings to a 2-D array (injected; fake in tests).
    Returns {"score": float | None, "low_support": bool, "n_sentences": int}.
    Not evaluable (score None, low_support False) when there are no usable sentences or chunks.
    """
    sents = _sentences(answer)
    chunks = [t for t in chunk_texts if t and t.strip()]
    if not sents or not chunks:
        return {"score": None, "low_support": False, "n_sentences": len(sents)}
    emb = np.asarray(embed_fn(sents + chunks), dtype=float)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    s, c = emb[: len(sents)], emb[len(sents):]
    score = float((s @ c.T).max(axis=1).mean())
    return {"score": score, "low_support": score < threshold, "n_sentences": len(sents)}


@lru_cache(maxsize=1)
def _load_model(model_name: str):
    from sentence_transformers import SentenceTransformer  # lazy: heavy import

    return SentenceTransformer(model_name)


def default_embed_fn(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Local embedding function (same model family as retrieval; no API calls)."""
    model = _load_model(model_name)
    return lambda texts: model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)


def auroc(pos_scores, neg_scores) -> float:
    """P(pos > neg) + 0.5 * P(tie): the Mann-Whitney AUROC. NaN if either group is empty."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)
