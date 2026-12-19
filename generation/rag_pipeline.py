"""RAG pipeline orchestrating metadata-aware ingestion, retrieval, and generation."""

import os
import time

from core.config import Settings, get_settings
from core.exceptions import EmptyDocumentError, LLMError, RateLimitError
from core.logging import get_logger
from core.schemas import AnswerResponse, Chunk, QueryRequest, RetrievedChunk
from generation.llm import extract_text, load_llm
from generation.prompts import build_prompt
from ingestion.pdf_loader import extract_pages_from_pdf
from ingestion.text_splitter import split_pages
from retrieval import vector_store as default_vector_store
from retrieval.embeddings import load_embedding_model
from retrieval.retriever import retrieve_relevant_chunks

logger = get_logger(__name__)

_TRANSIENT_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "timeout",
    "connection",
)


class RAGPipeline:
    """End-to-end RAG pipeline with dependency injection for embedder, vector store, retriever, and LLM."""

    def __init__(
        self,
        embedding_model=None,
        llm=None,
        retriever_fn=None,
        vector_store=None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.embedding_model = (
            embedding_model
            if embedding_model is not None
            else load_embedding_model(self.settings.embedding_model)
        )
        self.llm = llm if llm is not None else load_llm()
        self.retriever_fn = retriever_fn or retrieve_relevant_chunks
        self.vector_store = vector_store or default_vector_store

        self.index = None
        self.chunks: list[Chunk] | None = None

    # ==========================================
    # PROCESS MULTIPLE PDFS
    # ==========================================

    def process_pdfs(
        self,
        pdf_paths: list[str],
        filenames: list[str] | None = None,
    ) -> None:
        """Extract pages, split into metadata-rich chunks, embed, and persist to disk."""
        all_chunks: list[Chunk] = []

        for idx, pdf_path in enumerate(pdf_paths):
            orig_name = filenames[idx] if filenames and idx < len(filenames) else None
            pages = extract_pages_from_pdf(pdf_path, filename=orig_name)
            chunks = split_pages(pages)
            all_chunks.extend(chunks)

        if not all_chunks:
            self.chunks = []
            self.index = None
            raise EmptyDocumentError(
                "No extractable text was found in the uploaded PDF(s). "
                "Scanned or image-only PDFs are not supported."
            )

        self.chunks = all_chunks
        embeddings = self.embedding_model.encode([c.text for c in self.chunks])
        self.index = self.vector_store.create_faiss_index(embeddings)

        os.makedirs(self.settings.vectorstore_dir, exist_ok=True)
        self.vector_store.save_faiss_index(self.index, self.settings.faiss_index_path)
        self.vector_store.save_chunks(self.chunks, self.settings.chunks_path)
        logger.info("Processed %d PDF(s) into %d chunk(s).", len(pdf_paths), len(self.chunks))

    # ==========================================
    # LOAD SAVED VECTOR STORE
    # ==========================================

    def load_vectorstore(self) -> None:
        """Load persisted FAISS index and JSON chunk metadata from disk."""
        self.index = self.vector_store.load_faiss_index(self.settings.faiss_index_path)
        self.chunks = self.vector_store.load_chunks(self.settings.chunks_path)
        logger.info("Loaded vector store with %d chunk(s).", len(self.chunks))

    # ==========================================
    # LLM INVOCATION WITH RETRIES
    # ==========================================

    def _invoke_with_retry(self, prompt: str, max_attempts: int = 3) -> str:
        """Invoke the LLM with exponential backoff on transient errors."""
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                response = self.llm.invoke(prompt)
                return extract_text(response.content)
            except Exception as exc:
                last_exc = exc
                msg_lower = str(exc).lower()
                is_transient = any(marker in msg_lower for marker in _TRANSIENT_MARKERS)

                if not is_transient or attempt == max_attempts:
                    break

                delay = 2 ** (attempt - 1)
                logger.warning(
                    "Transient LLM error on attempt %d/%d; retrying in %ds.",
                    attempt,
                    max_attempts,
                    delay,
                )
                time.sleep(delay)

        error_text = str(last_exc) if last_exc else "Unknown LLM error"
        if "RESOURCE_EXHAUSTED" in error_text.upper() or "429" in error_text:
            raise RateLimitError(error_text) from last_exc
        raise LLMError(error_text) from last_exc

    # ==========================================
    # QUESTION ANSWERING
    # ==========================================

    def answer_question(self, question: str, top_k: int | None = None) -> AnswerResponse:
        """Retrieve relevant chunks and generate a grounded answer."""
        if self.index is None or not self.chunks:
            return AnswerResponse(
                answer="Please upload and process PDF files first.",
                sources=[],
            )

        request = QueryRequest(question=question, top_k=top_k)
        k = request.top_k if request.top_k is not None else self.settings.top_k

        start_time = time.perf_counter()

        retrieved_chunks: list[RetrievedChunk] = self.retriever_fn(
            query=request.question,
            model=self.embedding_model,
            index=self.index,
            chunks=self.chunks,
            top_k=k,
        )

        context = "\n\n".join(rc.chunk.text for rc in retrieved_chunks)
        prompt = build_prompt(context=context, question=request.question)

        try:
            answer = self._invoke_with_retry(prompt)
        except RateLimitError:
            logger.warning("Gemini API quota exceeded; returning top-1 chunk fallback.")
            if retrieved_chunks:
                answer = (
                    "⚠️ Gemini API quota exceeded.\n\n"
                    "Showing the most relevant retrieved content instead:\n\n"
                    f"{retrieved_chunks[0].chunk.text}"
                )
            else:
                answer = "⚠️ Gemini API quota exceeded. Please try again later."
        except LLMError as exc:
            logger.error("LLM generation failed: %s", exc)
            answer = "⚠️ Unable to generate an answer right now due to an LLM service error. Please try again."

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info("Answered query in %.2f ms using %d source chunk(s).", latency_ms, len(retrieved_chunks))

        return AnswerResponse(
            answer=answer,
            sources=retrieved_chunks,
            latency_ms=latency_ms,
        )
