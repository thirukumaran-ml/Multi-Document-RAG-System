import streamlit as st
import tempfile
import os
import uuid

# Propagate Streamlit Secrets into environment variables before loading settings
try:
    if "GOOGLE_API_KEY" in st.secrets and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass

from pydantic import ValidationError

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

logger = get_logger(__name__)
settings = get_settings()


def _render_guardrails(guardrails: dict | None) -> None:
    if not guardrails:
        return
    for warning in guardrail_warnings(guardrails):
        st.warning(warning)
    with st.expander("Guardrails"):
        st.json(guardrails)


@st.cache_resource
def get_cached_embedding_model():
    return load_embedding_model(settings.embedding_model)


@st.cache_resource
def get_cached_reranker():
    return CrossEncoderReranker(settings.reranker_model)


def _get_or_build_agent_graph(rag: RAGPipeline):
    if "agent_graph" not in st.session_state:
        mode = settings.agent_retrieval_mode
        reranker = get_cached_reranker() if mode == "hybrid_rerank" else None
        retrieve_fn = build_retrieval_strategy(
            mode=mode,
            embedding_model=rag.embedding_model,
            index=rag.index,
            chunks=rag.chunks,
            settings=settings,
            bm25_index=rag.bm25_index,
            reranker=reranker,
        )
        st.session_state.agent_graph = build_agent_graph(
            llm=rag.llm,
            retrieve_fn=retrieve_fn,
            settings=settings,
        )
    return st.session_state.agent_graph


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="PDF Question Answering System (RAG)",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex

# ==========================================
# HEADER
# ==========================================

st.title("🤖 PDF Question Answering System (RAG)")

st.markdown("""
Ask questions across multiple PDF documents using:

- Gemini 2.5 Flash
- FAISS Vector Search
- Sentence Transformers
- Retrieval Augmented Generation (RAG)
""")

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("⚙️ Controls")

    agentic_mode = st.toggle("Agentic mode", value=True)

    if st.button("🗑 Clear Chat"):

        st.session_state.messages = []
        st.session_state.thread_id = uuid.uuid4().hex

        st.rerun()

    if os.path.exists(
        settings.faiss_index_path
    ):

        if st.button(
            "⚡ Load Saved Vector DB"
        ):

            try:
                rag = RAGPipeline(
                    embedding_model=get_cached_embedding_model(),
                    settings=settings,
                )

                rag.load_vectorstore()

                st.session_state.rag = rag
                st.session_state.pop("agent_graph", None)

                st.success(
                    "Vector Database Loaded!"
                )
            except VectorStoreNotFoundError as exc:
                st.warning(str(exc))
            except Exception as exc:
                logger.exception("Unexpected error loading saved vector store.")
                st.error("Unable to load the saved vector database. Please re-upload and process your PDFs.")

    st.divider()

    st.header("📊 System Information")

    if "rag" in st.session_state:

        st.metric(
            "Chunks Loaded",
            len(st.session_state.rag.chunks)
        )

        st.success(
            "Vector DB Ready"
        )

        st.write(
            "Embedding Model"
        )

        st.code(
            "all-MiniLM-L6-v2"
        )

    else:

        st.warning(
            "No Vector DB Loaded"
        )

# ==========================================
# MULTI PDF UPLOAD
# ==========================================

uploaded_files = st.file_uploader(
    "Upload PDF Files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    st.success(
        f"{len(uploaded_files)} PDF(s) uploaded"
    )

    for pdf in uploaded_files:

        st.write(
            f"📄 {pdf.name}"
        )

    if st.button(
        "Process PDFs"
    ):

        pdf_paths = []
        filenames = []

        for uploaded_file in uploaded_files:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp_file:

                tmp_file.write(
                    uploaded_file.read()
                )

                pdf_paths.append(
                    tmp_file.name
                )
                filenames.append(
                    uploaded_file.name
                )

        with st.spinner(
            "Processing PDF files..."
        ):

            try:
                rag = RAGPipeline(
                    embedding_model=get_cached_embedding_model(),
                    settings=settings,
                )

                rag.process_pdfs(
                    pdf_paths,
                    filenames=filenames,
                )

                st.session_state.rag = rag
                st.session_state.pop("agent_graph", None)

                st.session_state.messages = []
                st.session_state.thread_id = uuid.uuid4().hex

                st.success(
                    "PDFs processed successfully!"
                )
            except (PDFExtractionError, EmptyDocumentError) as exc:
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected error processing PDFs.")
                st.error("An unexpected error occurred while processing the PDFs. Please check the files and try again.")
            finally:
                for path in pdf_paths:
                    if os.path.exists(path):
                        try:
                            os.remove(path)
                        except OSError:
                            pass

# ==========================================
# CHAT INTERFACE
# ==========================================

if "rag" in st.session_state:

    st.divider()

    st.subheader(
        "💬 Chat with your PDFs"
    )

    # Display chat history

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )
            if message["role"] == "assistant":
                _render_guardrails(message.get("guardrails"))

    # User Input

    question = st.chat_input(
        "Ask a question about your PDFs..."
    )

    if question:

        # Store User Message

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message(
            "user"
        ):

            st.markdown(
                question
            )

        # Generate Answer

        with st.spinner(
            "Generating Answer..."
        ):

            trace = None
            attempts = None
            llm_calls = None
            guardrails = None
            try:
                if agentic_mode:
                    graph = _get_or_build_agent_graph(st.session_state.rag)
                    result = run_agent(
                        question=question,
                        thread_id=st.session_state.thread_id,
                        graph=graph,
                    )
                    trace = result.trace
                    attempts = result.attempts
                    llm_calls = result.llm_calls
                else:
                    result = (
                        st.session_state.rag.answer_question(
                            question
                        )
                    )

                answer = result.answer

                sources = result.sources
                guardrails = result.guardrails if settings.guardrails_enabled else None
            except ValidationError as exc:
                answer = f"⚠️ Invalid question: {exc.errors()[0]['msg']}"
                sources = []
            except RAGError as exc:
                answer = f"⚠️ {exc}"
                sources = []
            except Exception:
                logger.exception("Unexpected error answering question.")
                answer = "⚠️ An unexpected error occurred while generating the answer. Please try again."
                sources = []

        # Store Assistant Message

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "guardrails": guardrails
            }
        )

        # Display Assistant Message

        with st.chat_message(
            "assistant"
        ):

            st.markdown(
                answer
            )
            _render_guardrails(guardrails)

            with st.expander(
                "📚 Sources Used"
            ):

                for i, source in enumerate(
                    sources,
                    start=1
                ):

                    st.markdown(
                        f"### Source {i} — `{source.chunk.filename}` (Page {source.chunk.page})"
                    )
                    if source.score_type in ("bm25", "rrf", "rerank"):
                        score_label = f"{source.score_type.upper()} score: `{source.score:.4f}` (higher = better)"
                    else:
                        score_label = f"Distance: `{source.score:.4f}` (lower = closer)"
                    st.caption(
                        f"Chunk ID: `{source.chunk.chunk_id}` | {score_label}"
                    )

                    text = source.chunk.text
                    preview = text[:500]

                    if len(text) > 500:
                        preview += "..."

                    st.write(
                        preview
                    )

            if trace:
                with st.expander("🧭 Agent trace"):
                    st.caption(
                        f"Attempts (rewrites): `{attempts}` | LLM calls: `{llm_calls}`"
                    )
                    for step in trace:
                        st.markdown(
                            f"- **`{step.get('node')}`** ({step.get('elapsed_ms')} ms): {step.get('info')}"
                        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Built with Streamlit • Gemini • FAISS • Sentence Transformers"
)