"""Pydantic data schemas for chunks, retrieval results, queries, and answers."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from core.config import get_settings


def _strip_and_require_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty or whitespace-only.")
    return stripped


class Chunk(BaseModel):
    """A text chunk extracted from a specific PDF page with stable identity."""

    chunk_id: str
    document_id: str = Field(default="")
    filename: str
    page: int = Field(ge=1)
    text: str
    char_count: int = Field(default=0, ge=0)

    @field_validator("chunk_id", "filename", "text")
    @classmethod
    def validate_non_empty_strings(cls, value: str, info) -> str:
        return _strip_and_require_non_empty(value, info.field_name)

    @field_validator("document_id")
    @classmethod
    def strip_document_id(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def populate_char_count(self) -> "Chunk":
        if self.char_count == 0:
            self.char_count = len(self.text)
        return self

    @classmethod
    def make_id(
        cls,
        filename: str,
        page: int,
        index: int,
        document_id: str = "",
    ) -> str:
        """Build a deterministic chunk ID, including document_id when provided."""
        if document_id:
            return f"{filename}::{document_id}::p{page}::c{index}"
        return f"{filename}::p{page}::c{index}"


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its similarity score, score type, and 1-based rank."""

    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
    score_type: Literal["distance", "bm25", "rrf", "rerank"] | None = None


class QueryRequest(BaseModel):
    """Validated user question and optional top-k override."""

    question: str
    top_k: int | None = Field(default=None, ge=1)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        stripped = _strip_and_require_non_empty(value, "question")
        max_len = get_settings().max_query_length
        if len(stripped) > max_len:
            raise ValueError(
                f"question exceeds maximum length of {max_len} characters (got {len(stripped)})."
            )
        return stripped


class AnswerResponse(BaseModel):
    """Structured RAG response containing the answer, retrieved sources, and latency."""
    guardrails: dict | None = None

    answer: str
    sources: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0.0)
    trace: list[dict[str, object]] | None = None
    attempts: int | None = Field(default=None, ge=0)
    llm_calls: int | None = Field(default=None, ge=0)
    llm_attempts: int | None = Field(default=None, ge=0)
    usage_calls: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    token_usage_complete: bool | None = None
    standalone_query: str | None = None
    abstained: bool | None = None

    @field_validator("answer")
    @classmethod
    def strip_answer(cls, value: str) -> str:
        return value.strip()
