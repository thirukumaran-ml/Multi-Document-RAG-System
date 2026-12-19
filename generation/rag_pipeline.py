"""RAG pipeline orchestrating metadata-aware ingestion, retrieval, and generation."""

import os
import time

from core.config import get_settings
from core.schemas import AnswerResponse, Chunk, QueryRequest, RetrievedChunk
from generation.llm import extract_text, load_llm
from generation.prompts import build_prompt
from ingestion.pdf_loader import extract_pages_from_pdf
from ingestion.text_splitter import split_pages
from retrieval.embeddings import load_embedding_model
from retrieval.retriever import retrieve_relevant_chunks
from retrieval.vector_store import (
    create_faiss_index,
    load_chunks,
    load_faiss_index,
    save_chunks,
    save_faiss_index,
)


class RAGPipeline:
    """End-to-end RAG pipeline for multi-PDF ingestion and question answering."""

    def __init__(self):
        self.settings = get_settings()
        self.embedding_model = load_embedding_model()
        self.llm = load_llm()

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

        self.chunks = all_chunks

        if not self.chunks:
            self.index = None
            return

        embeddings = self.embedding_model.encode([c.text for c in self.chunks])
        self.index = create_faiss_index(embeddings)

        os.makedirs(self.settings.vectorstore_dir, exist_ok=True)
        save_faiss_index(self.index, self.settings.faiss_index_path)
        save_chunks(self.chunks, self.settings.chunks_path)

    # ==========================================
    # LOAD SAVED VECTOR STORE
    # ==========================================

    def load_vectorstore(self) -> None:
        """Load persisted FAISS index and JSON chunk metadata from disk."""
        self.index = load_faiss_index(self.settings.faiss_index_path)
        self.chunks = load_chunks(self.settings.chunks_path)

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

        retrieved_chunks: list[RetrievedChunk] = retrieve_relevant_chunks(
            query=request.question,
            model=self.embedding_model,
            index=self.index,
            chunks=self.chunks,
            top_k=k,
        )

        context = "\n\n".join(rc.chunk.text for rc in retrieved_chunks)
        prompt = build_prompt(context=context, question=request.question)

        try:
            response = self.llm.invoke(prompt)
            answer = extract_text(response.content)
        except Exception as e:
            error_message = str(e)
            if "RESOURCE_EXHAUSTED" in error_message and retrieved_chunks:
                answer = (
                    "⚠️ Gemini API quota exceeded.\n\n"
                    "Showing the most relevant retrieved content instead:\n\n"
                    f"{retrieved_chunks[0].chunk.text}"
                )
            else:
                answer = f"⚠️ Error generating answer.\n\n{error_message}"

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return AnswerResponse(
            answer=answer,
            sources=retrieved_chunks,
            latency_ms=latency_ms,
        )
