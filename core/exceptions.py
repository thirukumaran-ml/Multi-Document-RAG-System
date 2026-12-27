"""Custom exception hierarchy for the RAG system."""


class RAGError(Exception):
    """Base exception for all RAG pipeline errors."""


class PDFExtractionError(RAGError):
    """Raised when a PDF cannot be read, is corrupt, or is encrypted."""


class EmptyDocumentError(RAGError):
    """Raised when uploaded PDF(s) contain no extractable text."""


class VectorStoreNotFoundError(RAGError):
    """Raised when the FAISS index or chunk metadata cannot be loaded."""


class LLMError(RAGError):
    """Raised when the LLM fails to generate a response."""


class RateLimitError(LLMError):
    """Raised when the LLM provider rejects requests due to quota or rate limits."""
