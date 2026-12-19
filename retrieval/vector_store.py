"""FAISS vector index and JSON chunk metadata persistence."""

import json
from pathlib import Path
import faiss
import numpy as np

from core.schemas import Chunk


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


def load_faiss_index(path: str) -> faiss.Index:
    """Load a FAISS index from disk."""
    if not Path(path).exists():
        raise FileNotFoundError(f"FAISS index not found at '{path}'.")
    return faiss.read_index(path)


def save_chunks(chunks: list[Chunk], path: str) -> None:
    """Persist Chunk metadata as UTF-8 JSON (replaces legacy pickle format)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.model_dump() for chunk in chunks]
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_chunks(path: str) -> list[Chunk]:
    """Load Chunk metadata from JSON, raising a clear error if only legacy chunks.pkl exists."""
    target = Path(path)
    if not target.exists():
        legacy_pkl = target.parent / "chunks.pkl"
        if legacy_pkl.exists():
            raise ValueError(
                f"Legacy pickle metadata found at '{legacy_pkl}', but '{target}' is missing. "
                "Please re-upload and process your PDFs to rebuild the vector store in JSON format "
                "with filename and page metadata."
            )
        raise FileNotFoundError(f"Chunk metadata file not found at '{target}'.")

    raw_items = json.loads(target.read_text(encoding="utf-8"))
    return [Chunk.model_validate(item) for item in raw_items]
