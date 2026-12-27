"""FAISS vector index and JSON chunk metadata persistence."""

import json
from pathlib import Path
import faiss
import numpy as np

from core.exceptions import VectorStoreNotFoundError
from core.logging import get_logger
from core.schemas import Chunk

logger = get_logger(__name__)


def create_faiss_index(embeddings) -> faiss.IndexFlatL2:
    """Build an exact L2 FAISS index from embedding vectors."""
    arr = np.array(embeddings).astype("float32")
    dimension = arr.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(arr)
    return index


def save_faiss_index(index: faiss.Index, path: str) -> None:
    """Persist a FAISS index to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, path)
    logger.info("Saved FAISS index (%d vectors) to '%s'.", index.ntotal, path)


def load_faiss_index(path: str) -> faiss.Index:
    """Load a FAISS index from disk."""
    if not Path(path).exists():
        raise VectorStoreNotFoundError(
            f"FAISS index not found at '{path}'. Please upload and process PDFs first."
        )
    return faiss.read_index(path)


def save_chunks(chunks: list[Chunk], path: str) -> None:
    """Persist Chunk metadata as UTF-8 JSON (replaces legacy pickle format)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.model_dump() for chunk in chunks]
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved %d chunk(s) metadata to '%s'.", len(chunks), path)


def load_chunks(path: str) -> list[Chunk]:
    """Load Chunk metadata from JSON, raising VectorStoreNotFoundError if legacy chunks.pkl exists."""
    target = Path(path)
    if not target.exists():
        legacy_pkl = target.parent / "chunks.pkl"
        if legacy_pkl.exists():
            raise VectorStoreNotFoundError(
                "A legacy vector store (chunks.pkl) was found, which does not contain filename or page metadata. "
                "Please re-upload and process your PDFs to rebuild the vector store."
            )
        raise VectorStoreNotFoundError(
            f"Chunk metadata not found at '{target}'. Please upload and process PDFs first."
        )

    raw_items = json.loads(target.read_text(encoding="utf-8"))
    return [Chunk.model_validate(item) for item in raw_items]
