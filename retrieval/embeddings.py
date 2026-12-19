"""Embedding model loader."""

from sentence_transformers import SentenceTransformer

from core.config import get_settings


def load_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load the SentenceTransformer embedding model from config."""
    resolved_name = model_name or get_settings().embedding_model
    return SentenceTransformer(resolved_name)
