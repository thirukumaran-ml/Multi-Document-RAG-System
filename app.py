import inspect
import os
import re
import tempfile
import uuid
from contextlib import nullcontext
from pathlib import Path

import streamlit as st

# Propagate Streamlit Secrets into environment variables before loading settings
try:
    for _secret_key in ("GOOGLE_API_KEY", "PUBLIC_DEMO_MODE", "LLM_MODEL"):
        if _secret_key in st.secrets and not os.getenv(_secret_key):
            os.environ[_secret_key] = str(st.secrets[_secret_key])
except Exception:
    pass

import pandas as pd
from pydantic import ValidationError
from pypdf import PdfReader

from core.config import get_settings
from core.exceptions import (
    EmptyDocumentError,
    PDFExtractionError,
    RAGError,
    VectorStoreNotFoundError,
)
from agents.graph import build_agent_graph, run_agent
from core.logging import get_logger
from generation.rag_pipeline import RAGPipeline, build_retrieval_strategy
from guardrails.apply import guardrail_warnings
from retrieval.embeddings import load_embedding_model
from retrieval.reranker import CrossEncoderReranker
from ui_theme import (
    apply_theme,
    avatar,
    card,
    empty_state,
    fit,
    icon,
    kv_row,
    page_icon,
    render_footer,
    render_header,
    render_nav,
    render_query_allowance,
    section_label,
)

logger = get_logger(__name__)
settings = get_settings()

STANDARD = "Standard RAG"
AGENTIC = "Agentic RAG"
DEMO_DOCS_DIR = Path(__file__).resolve().parent / "demo_docs"
MAX_DEMO_FILES = 3
MAX_DEMO_FILE_MB = 5
MAX_DEMO_FILE_BYTES = MAX_DEMO_FILE_MB * 1024 * 1024
MAX_DEMO_TOTAL_PAGES = 50
MAX_DEMO_QUERIES = 10
_SUPPORTS_MAX_UPLOAD_SIZE = "max_upload_size" in inspect.signature(st.file_uploader).parameters
RETRIEVAL_LABELS = {
    "vector": "Vector (FAISS)",
    "bm25": "BM25",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + cross-encoder rerank",
}
PIPELINE_HELP = {
    STANDARD: "Retrieves passages and answers in a single pass. Faster, with one LLM call.",
    AGENTIC: (
        "Routes the question, grades the retrieved evidence, rewrites the query and retries, "
        "or declines when the evidence is insufficient. Slower, with several LLM calls."
    ),
}


def _retrieval_label(mode: str) -> str:
    return RETRIEVAL_LABELS.get(mode, str(mode))


def _score_label(score: float, score_type: str | None) -> str:
    if score_type in ("bm25", "rrf", "rerank"):
        return f"{score_type.upper()} score {score:.4f} (higher is better)"
    return f"Distance {score:.4f} (lower is closer)"


def _serialize_sources(sources) -> list[dict]:
    """Keep what the UI needs from each retrieved chunk so it survives Streamlit reruns."""
    items = []
    for source in sources or []:
        text = source.chunk.text
        items.append(
            {
                "filename": source.chunk.filename,
                "page": source.chunk.page,
                "chunk_id": source.chunk.chunk_id,
                "score": float(source.score),
                "score_type": getattr(source, "score_type", None),
                "preview": text[:500] + ("..." if len(text) > 500 else ""),
            }
        )
    return items


def _render_guardrails(guardrails: dict | None) -> None:
    if not guardrails:
        return
    if guardrails.get("blocked"):
        st.error("This request was blocked by input screening.")
    warnings = guardrail_warnings(guardrails)
    for warning in warnings:
        st.warning(warning)
    if not warnings and not guardrails.get("blocked"):
        st.caption("No guardrail warnings.")
    with st.expander("Guardrail details"):
        score = guardrails.get("support_score")
        c1, c2, c3 = st.columns(3)
        c1.metric("Support score", f"{score:.2f}" if isinstance(score, (int, float)) else "N/A")
        c2.metric("Citations checked", guardrails.get("citations_total", "N/A"))
        c3.metric("Flagged passages", len(guardrails.get("chunk_flags") or []))
        st.json(guardrails)


def _render_sources(message: dict) -> None:
    sources = message.get("sources") or []
    if not sources:
        if not message.get("error"):
            st.caption("No document sources were used for this reply.")
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            with card():
                left, right = st.columns([3, 2])
                left.markdown(f"**Source {i}**")
                right.caption(_score_label(src["score"], src.get("score_type")))
                st.text(f"{src['filename']}  |  page {src['page']}")
                st.caption(f"Chunk ID: {src['chunk_id']}")
                st.text(src["preview"])


def _render_trace(message: dict) -> None:
    trace = message.get("trace")
    if not trace:
        return
    with st.expander("Agent Execution Trace"):
        st.caption("Recorded workflow steps and timings for this reply. This is an execution log, not model reasoning.")
        latency = message.get("latency_ms")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rewrite attempts", message.get("attempts") if message.get("attempts") is not None else "N/A")
        c2.metric("LLM calls", message.get("llm_calls") if message.get("llm_calls") is not None else "N/A")
        c3.metric("Total latency", f"{latency / 1000:.1f} s" if isinstance(latency, (int, float)) else "N/A")
        if message.get("standalone_query"):
            st.caption("Search query used for retrieval")
            st.text(message["standalone_query"])
        rewrites = [s for s in trace if s.get("node") == "rewrite_query"]
        if rewrites:
            st.caption(f"Query rewrite steps: {len(rewrites)}")
        frame = pd.DataFrame(
            [
                {
                    "Step": i,
                    "Node": step.get("node"),
                    "Time (ms)": pd.to_numeric(step.get("elapsed_ms"), errors="coerce"),
                    "Details": step.get("info"),
                }
                for i, step in enumerate(trace, start=1)
            ]
        )
        top = frame["Time (ms)"].max()
        max_ms = float(top) if pd.notna(top) and top > 0 else 1.0
        st.dataframe(
            frame,
            hide_index=True,
            column_config={
                "Time (ms)": st.column_config.ProgressColumn(
                    "Time (ms)", format="%.0f", min_value=0.0, max_value=max_ms
                )
            },
            **fit(st.dataframe),
        )


def _render_meta(message: dict) -> None:
    parts = []
    if message.get("pipeline"):
        parts.append(message["pipeline"])
    latency = message.get("latency_ms")
    if isinstance(latency, (int, float)):
        parts.append(f"{latency / 1000:.1f} s")
    if message.get("sources") is not None and not message.get("error"):
        parts.append(f"{len(message['sources'])} source(s)")
    if message.get("llm_calls") is not None:
        parts.append(f"{message['llm_calls']} LLM call(s)")
    if parts:
        st.caption("  |  ".join(parts))


_PROTECTED_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$)")
_INLINE_CITATION_RE = re.compile(
    r"[ \t]*[\[(][^\[\]()\n]*?\.pdf\s*,\s*(?:pp?|pages?|pg)\.?\s*\d+[^\[\]()\n]*?[\])]",
    re.IGNORECASE,
)


def _strip_inline_citations(text: str) -> str:
    """Remove inline PDF citations from UI-rendered text while preserving code and math."""
    if not text or ".pdf" not in text.lower():
        return text
    parts = _PROTECTED_SPAN_RE.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _INLINE_CITATION_RE.sub("", parts[i])
    return "".join(parts)


def _render_assistant_message(message: dict) -> None:
    content = message["content"]
    if message.get("error"):
        st.error(content)
    elif content.startswith("\u26a0"):
        st.warning(content)
    else:
        st.markdown(_strip_inline_citations(content))
    _render_meta(message)
    _render_guardrails(message.get("guardrails"))
    _render_sources(message)
    _render_trace(message)


@st.cache_resource
def get_cached_embedding_model():
    return load_embedding_model(settings.embedding_model)


@st.cache_resource
def get_cached_reranker():
    return CrossEncoderReranker(settings.reranker_model)


def _get_or_build_agent_graph(rag: RAGPipeline):
    if "agent_graph" not in st.session_state:
        rag_settings = rag.settings
        mode = rag_settings.agent_retrieval_mode
        reranker = get_cached_reranker() if mode == "hybrid_rerank" else None
        retrieve_fn = build_retrieval_strategy(
            mode=mode,
            embedding_model=rag.embedding_model,
            index=rag.index,
            chunks=rag.chunks,
            settings=rag_settings,
            bm25_index=rag.bm25_index,
            reranker=reranker,
        )
        st.session_state.agent_graph = build_agent_graph(
            llm=rag.llm,
            retrieve_fn=retrieve_fn,
            settings=rag_settings,
        )
    return st.session_state.agent_graph


def _node_ms(trace) -> dict:
    out: dict = {}
    for step in trace or []:
        node = step.get("node", "?")
        out[node] = round(out.get(node, 0) + float(step.get("elapsed_ms", 0) or 0), 2)
    return out


def _record_session_metric(result, mode: str, llm_model: str | None) -> None:
    """Store metadata-only metrics in session_state for public-demo monitoring."""
    g = getattr(result, "guardrails", None) or {}
    st.session_state.session_query_records.append(
        {
            "mode": mode,
            "llm_model": llm_model,
            "blocked": bool(g.get("blocked", False)),
            "abstained": getattr(result, "abstained", None),
            "latency_ms": getattr(result, "latency_ms", None),
            "latency_by_node_ms": _node_ms(getattr(result, "trace", None)),
            "llm_calls": getattr(result, "llm_calls", None),
            "llm_attempts": getattr(result, "llm_attempts", None),
            "input_tokens": getattr(result, "input_tokens", None),
            "output_tokens": getattr(result, "output_tokens", None),
            "token_usage_complete": getattr(result, "token_usage_complete", None),
            "guardrails": {k: g[k] for k in ("support_score", "low_support") if k in g},
        }
    )


def _ingest_pdfs(pdf_paths: list[str], filenames: list[str], active_settings) -> bool:
    """Process PDFs into a session RAGPipeline and reset chat/agent state on success."""
    try:
        # Public stores exist only during ingestion; session pipelines keep the in-memory index.
        storage = tempfile.TemporaryDirectory(prefix="rag_demo_") if active_settings.public_demo_mode else nullcontext(None)
        with storage as directory:
            pipeline_settings = (
                active_settings.model_copy(update={"vectorstore_dir": directory})
                if directory is not None else active_settings
            )
            reranker = get_cached_reranker() if pipeline_settings.retrieval_mode == "hybrid_rerank" else None
            rag = RAGPipeline(
                embedding_model=get_cached_embedding_model(),
                settings=pipeline_settings,
                reranker=reranker,
            )
            rag.process_pdfs(pdf_paths, filenames=filenames)

        st.session_state.rag = rag
        st.session_state.doc_names = sorted({c.filename for c in (rag.chunks or [])})
        st.session_state.pop("agent_graph", None)
        st.session_state.messages = []
        st.session_state.thread_id = uuid.uuid4().hex
        return True
    except (PDFExtractionError, EmptyDocumentError) as exc:
        st.error(str(exc))
    except Exception:
        logger.exception("Unexpected error processing PDFs.")
        st.error("An unexpected error occurred while processing the PDFs. Please check the files and try again.")
    return False


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Agentic RAG with Evaluation, Guardrails and Monitoring",
    page_icon=page_icon(),
    layout="wide"
)
apply_theme(max_width=1100)

# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex

if settings.public_demo_mode:
    if "demo_queries_used" not in st.session_state:
        st.session_state.demo_queries_used = 0
    if "session_query_records" not in st.session_state:
        st.session_state.session_query_records = []
    active_settings = settings
else:
    active_settings = settings

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    render_nav()

    if active_settings.public_demo_mode:
        remaining_queries = max(0, MAX_DEMO_QUERIES - st.session_state.demo_queries_used)
        render_query_allowance(remaining_queries, MAX_DEMO_QUERIES)

    # ---- Documents ----
    section_label("Documents")

    sample_pdfs = sorted(DEMO_DOCS_DIR.glob("*.pdf")) if DEMO_DOCS_DIR.is_dir() else []
    if sample_pdfs:
        if st.button(
            "Try Sample Documents",
            **icon("auto_stories"),
            **fit(st.button),
        ):
            with st.spinner("Processing sample documents..."):
                if _ingest_pdfs(
                    [str(p) for p in sample_pdfs],
                    [p.name for p in sample_pdfs],
                    active_settings,
                ):
                    st.success("Sample documents loaded.")

    uploader_kwargs = (
        {"max_upload_size": MAX_DEMO_FILE_MB}
        if active_settings.public_demo_mode and _SUPPORTS_MAX_UPLOAD_SIZE
        else {}
    )
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        **uploader_kwargs,
    )

    if active_settings.public_demo_mode:
        st.caption(
            f"Demo limits: max {MAX_DEMO_FILES} PDFs, 5 MB each, {MAX_DEMO_TOTAL_PAGES} pages total, "
            f"{MAX_DEMO_QUERIES} queries/session. Do not upload confidential documents."
        )

    process_clicked = False
    if uploaded_files:
        for pdf in uploaded_files:
            st.text(pdf.name)
        process_clicked = st.button(
            "Process documents",
            type="primary",
            **icon("upload_file"),
            **fit(st.button),
        )

    if process_clicked:
        limit_error = None
        if active_settings.public_demo_mode:
            if len(uploaded_files) > MAX_DEMO_FILES:
                limit_error = f"Public demo allows at most {MAX_DEMO_FILES} PDF files at once."
            else:
                oversized = [f.name for f in uploaded_files if f.size > MAX_DEMO_FILE_BYTES]
                if oversized:
                    limit_error = (
                        f"File size limit (5 MB) exceeded by: {', '.join(oversized)}."
                    )

        if limit_error:
            st.error(limit_error)
        else:
            try:
                # A context manager removes copied uploads even when validation or ingestion fails.
                with tempfile.TemporaryDirectory(prefix="rag_upload_") as upload_dir:
                    pdf_paths, filenames = [], []
                    for i, uploaded_file in enumerate(uploaded_files):
                        path = Path(upload_dir) / f"{i}.pdf"
                        path.write_bytes(uploaded_file.getvalue())
                        pdf_paths.append(str(path))
                        filenames.append(uploaded_file.name)
                    valid_upload = True
                    if active_settings.public_demo_mode:
                        total_pages = 0
                        for path in pdf_paths:
                            try:
                                reader = PdfReader(path)
                                if reader.is_encrypted:
                                    raise ValueError("Encrypted PDF")
                                pages = len(reader.pages)
                                if pages < 1:
                                    raise ValueError("Empty PDF")
                                total_pages += pages
                            except Exception:
                                st.error("A PDF is unreadable, encrypted or empty. Please upload a valid PDF.")
                                valid_upload = False
                                break
                            if total_pages > MAX_DEMO_TOTAL_PAGES:
                                st.error(f"Public demo allows at most {MAX_DEMO_TOTAL_PAGES} pages total.")
                                valid_upload = False
                                break
                    if valid_upload:
                        with st.spinner("Processing documents..."):
                            if _ingest_pdfs(pdf_paths, filenames, active_settings):
                                st.success("Documents processed successfully.")
            except OSError:
                st.error("Unable to handle the temporary PDF files. Please try again.")

    if not active_settings.public_demo_mode:
        if os.path.exists(active_settings.faiss_index_path):
            if st.button(
                "Load saved vector database",
                **icon("database"),
                **fit(st.button),
            ):
                try:
                    reranker = (
                        get_cached_reranker()
                        if active_settings.retrieval_mode == "hybrid_rerank"
                        else None
                    )
                    rag = RAGPipeline(
                        embedding_model=get_cached_embedding_model(),
                        settings=active_settings,
                        reranker=reranker,
                    )

                    rag.load_vectorstore()

                    st.session_state.rag = rag
                    st.session_state.doc_names = sorted({c.filename for c in (rag.chunks or [])})
                    st.session_state.pop("agent_graph", None)

                    st.success("Vector database loaded.")
                except VectorStoreNotFoundError as exc:
                    st.warning(str(exc))
                except Exception:
                    logger.exception("Unexpected error loading saved vector store.")
                    st.error("Unable to load the saved vector database. Please re-upload and process your PDFs.")
        else:
            st.caption("No saved vector database found.")

    if st.button("Clear chat", **icon("delete"), **fit(st.button)):

        st.session_state.messages = []
        st.session_state.thread_id = uuid.uuid4().hex

        st.rerun()

    # ---- Pipeline ----
    section_label("Pipeline")

    pipeline = st.radio(
        "Pipeline",
        [STANDARD, AGENTIC],
        index=1,
        key="pipeline_mode",
        label_visibility="collapsed",
    )
    agentic_mode = pipeline == AGENTIC
    active_retrieval = settings.agent_retrieval_mode if agentic_mode else settings.retrieval_mode
    st.caption(PIPELINE_HELP[pipeline])

    # ---- System information ----
    section_label("System information")

    rag_ready = "rag" in st.session_state
    if rag_ready:
        chunks = st.session_state.rag.chunks or []
        doc_names = st.session_state.get("doc_names")
        if doc_names is None:
            doc_names = sorted({c.filename for c in chunks})
        m1, m2 = st.columns(2)
        m1.metric("Documents", len(doc_names))
        m2.metric("Chunks", len(chunks))
        kv_row("Vector database", "Ready")
        if doc_names:
            with st.expander(f"Indexed documents ({len(doc_names)})"):
                for name in doc_names:
                    st.text(name)
    else:
        kv_row("Vector database", "Not loaded")
    kv_row("Retrieval", _retrieval_label(active_retrieval))
    kv_row("Embedding model", active_settings.embedding_model.split("/")[-1])
    kv_row("Gemini model", getattr(active_settings, "llm_model", None) or "Gemini")

# ==========================================
# HEADER
# ==========================================

if rag_ready:
    ready_pill = (f"Documents ready: {len(st.session_state.rag.chunks or [])} chunks", "ok")
else:
    ready_pill = ("No documents loaded", "warn")

render_header(
    "Agentic RAG with Evaluation, Guardrails and Monitoring",
    "Grounded multi-document Q&A with hybrid retrieval, adaptive query rewriting, and citation-verified responses.",
    [
        (f"{pipeline}: {_retrieval_label(active_retrieval)}", "violet" if agentic_mode else "info"),
        ready_pill,
    ],
    eyebrow="Document Intelligence",
)

# ==========================================
# CHAT INTERFACE
# ==========================================

if rag_ready:

    hint = st.empty()
    if not st.session_state.messages:
        hint.info("Your documents are ready. Ask a question below to get started.")

    # Display chat history

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"],
            **avatar("person" if message["role"] == "user" else "auto_awesome"),
        ):

            if message["role"] == "assistant":
                _render_assistant_message(message)
            else:
                st.markdown(
                    message["content"]
                )

    # User Input
    demo_limit_reached = (
        active_settings.public_demo_mode
        and st.session_state.demo_queries_used >= MAX_DEMO_QUERIES
    )
    if demo_limit_reached:
        st.warning(
            f"Public demo query limit reached ({MAX_DEMO_QUERIES}/{MAX_DEMO_QUERIES} for this session)."
        )
        st.chat_input(
            f"Session query limit reached ({MAX_DEMO_QUERIES}/{MAX_DEMO_QUERIES})",
            disabled=True,
        )
        question = None
    else:
        question = st.chat_input(
            "Ask a question about your documents..."
        )

    if question:

        hint.empty()
        if active_settings.public_demo_mode:
            st.session_state.demo_queries_used += 1

        # Store User Message

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message(
            "user",
            **avatar("person"),
        ):

            st.markdown(
                question
            )

        # Generate Answer

        with st.chat_message(
            "assistant",
            **avatar("auto_awesome"),
        ):

            with st.spinner(
                "Generating answer..."
            ):

                trace = None
                attempts = None
                llm_calls = None
                guardrails = None
                latency_ms = None
                standalone_query = None
                error = False
                try:
                    if agentic_mode:
                        graph = _get_or_build_agent_graph(st.session_state.rag)
                        result = run_agent(
                            question=question,
                            thread_id=st.session_state.thread_id,
                            graph=graph,
                            settings=st.session_state.rag.settings,
                            embed_fn=lambda texts: st.session_state.rag.embedding_model.encode(
                                list(texts), convert_to_numpy=True, show_progress_bar=False
                            ),
                        )
                        trace = result.trace
                        attempts = result.attempts
                        llm_calls = result.llm_calls
                        standalone_query = getattr(result, "standalone_query", None)
                    else:
                        result = (
                            st.session_state.rag.answer_question(
                                question
                            )
                        )

                    answer = result.answer

                    sources = result.sources
                    latency_ms = getattr(result, "latency_ms", None)
                    guardrails = result.guardrails if active_settings.guardrails_enabled else None
                    if active_settings.public_demo_mode:
                        _record_session_metric(
                            result,
                            mode="agentic" if agentic_mode else "standard",
                            llm_model=getattr(active_settings, "llm_model", None),
                        )
                except ValidationError as exc:
                    answer = f"Invalid question: {exc.errors()[0]['msg']}"
                    sources = []
                    error = True
                except RAGError as exc:
                    answer = str(exc)
                    sources = []
                    error = True
                except Exception:
                    logger.exception("Unexpected error answering question.")
                    answer = "An unexpected error occurred while generating the answer. Please try again."
                    sources = []
                    error = True

            # Store Assistant Message (everything the UI needs to re-render it after a rerun)

            assistant_message = {
                "role": "assistant",
                "content": answer,
                "guardrails": guardrails,
                "sources": _serialize_sources(sources),
                "trace": trace,
                "attempts": attempts,
                "llm_calls": llm_calls,
                "standalone_query": standalone_query,
                "latency_ms": latency_ms,
                "pipeline": pipeline,
                "error": error,
            }
            st.session_state.messages.append(assistant_message)

            # Display Assistant Message

            _render_assistant_message(assistant_message)

else:

    empty_state(
        "Start with your documents",
        "Upload one or more PDFs, build the index, then ask questions. Every answer links back to the pages it came from.",
        [
            ("Upload", "Add PDF files from the sidebar."),
            ("Process", "Build the vector index, or load a saved one."),
            ("Ask", "Choose a pipeline and start the conversation."),
        ],
    )
    st.chat_input(
        "Process your documents to start asking questions",
        disabled=True,
    )

# ==========================================
# FOOTER
# ==========================================

render_footer()
