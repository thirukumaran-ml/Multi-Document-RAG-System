# Technical Project Handover Documentation

**Project:** PDF Question Answering System (Multi-Document RAG)  
**Repository:** `https://github.com/thirukumaran-ml/Multi-Document-RAG-System.git`  
**Document Purpose:** Comprehensive technical handover for onboarding a developer or AI assistant to maintain, operate, and extend the existing baseline RAG system into an Agentic RAG System with LLM Evaluation, Guardrails, and Performance Monitoring.

---

## Current handover — 24 December 2026 (read first)

**Goal:** A technically sound, small, explained and deployable Agentic RAG portfolio project for a B.Sc. Statistics graduate and M.Sc. Applied Data Science student targeting Data Scientist, Data Analyst and BI Analyst roles. Do not repeat completed work or tune models unnecessarily. Sections 1–13 preserve the original baseline snapshot; Sections 14–18 preserve implementation history. Their old statuses and plans are historical and superseded by this summary and Sections 19–21.

### Verified checkpoint

- Current development branch: `agentic-rag-upgrade`; clean and synchronized with GitHub at `69e61159`. Remote tag `v5-ragas-eval` points to the same commit, `69e611592c827697dfed4d0a8607d6453a7a2fea`.
- `main` synchronized at `0e713118` (earlier dev-container merge), not merged with the upgrade branch. Preserve original backup `backup-original-rag` at `e3a95f95`.
- Latest local suite: **88 passed, 1 pytest/anyio deprecation warning, 16.12 s**, with evaluation flags off in the terminal. Earlier run: 88 passed, 1 warning, 43.59 s. Dedicated guardrail integration-test file absent; a guardrails-on smoke test remains.
- Phase 1–4.1: completed; Phase 5 automated dev RAGAS evaluation: completed; manual evaluation: pending; Phase 6: partly complete (guardrails integrated and pushed; UI, targeted integration coverage, offline evaluation and docs outstanding); Phases 7–9: pending.
- The held-out test split has not been run. No additional dev RAGAS calls are needed.

### Working agreement

The owner runs Windows PowerShell commands in the local repo and pastes results; the AI does not execute there. Work only on the upgrade branch, one step at a time. Request exact relevant files before assuming signatures or schemas. Provide complete files or anchor-checked patches that write nothing on mismatch. Explain each result with n, caveats, commit message and next step. Avoid adding dependencies without approval, keep tests mock-only and under about 40 s, and cache/resume Gemini calls. Main app and tests use `testenv`; RAGAS uses separate `evalenv` pinned to 0.4.4. Never edit frozen `baseline/` or `evaluation/benchmark.json`; never edit the backup branch. Never commit secrets, data, vector stores, logs or raw evaluation results. Run evaluations with both `GUARDRAILS_ENABLED=false` and `QUERY_LOG_ENABLED=false`; enable both for actual app smoke tests. Use the held-out test exactly once at the end. Do not tune pre-declared settings on dev; clearly label dev-informed decisions. Report n and do not claim superiority with small dev samples.

**Next action:** Inspect existing manual-review CSV headers and completion counts so correctness can be attributed to the right answers. Then finish Phase 6.

---

## 1. Project Overview (Historical Baseline Snapshot)

### Project Name and Objective
- **Project Name:** PDF Question Answering System (RAG) (also titled **AI Document Assistant (RAG)** in `README.md`)
- **Objective:** Enable users to upload one or more PDF documents via a web interface, index their textual content into a local vector database, and ask natural language questions answered using Retrieval-Augmented Generation (RAG).

### Problem Statement
Users working with multiple PDF documents need a way to query across document contents without manually reading or keyword-searching every file. The system extracts text from uploaded PDFs, chunks and embeds it into a vector space, retrieves semantically relevant passages for a user query, and synthesizes a grounded answer using a Large Language Model (LLM).

### Current Functionalities
- Multi-PDF upload and ingestion via a Streamlit web UI (`app.py`).
- Text extraction from PDFs using `pypdf` (`utils/pdf_loader.py`).
- Recursive character-based text chunking (`utils/text_splitter.py`).
- Local dense vector embedding generation using `sentence-transformers/all-MiniLM-L6-v2` (`utils/embeddings.py`).
- Vector indexing and persistence using `faiss-cpu` (`IndexFlatL2`) and `pickle` (`utils/vector_store.py`).
- Reloading a previously persisted local vector store (`vectorstore/faiss_index.bin` and `vectorstore/chunks.pkl`) from the sidebar.
- Top-k semantic retrieval (`top_k=5`) and grounded answer generation using Google's `gemini-2.5-flash` (`utils/rag_pipeline.py`, `utils/llm.py`, `utils/prompts.py`).
- Chat-style Q&A interface with expandable retrieved source previews (up to 500 characters per chunk).

### Current Development Status
- **Stage:** Working baseline / MVP prototype.
- **State:** Core single-turn RAG pipeline and Streamlit UI are implemented and backed by a local virtual environment (`testenv/`) and a pre-built local `vectorstore/` containing 69 chunks (384-dimensional embeddings).
- **Gaps:** No automated tests, no evaluation framework, no guardrails, no observability/tracing, no API backend, no containerization for the RAG app, and no multi-turn conversational memory passed to the LLM.

---

## 2. Technology Stack

| Layer / Category | Technology | Specific Model / Version (from `requirements.txt` & code) |
| :--- | :--- | :--- |
| **Programming Language** | Python | `3.12.7` (verified in `testenv\Scripts\python.exe`) |
| **Frontend / UI** | Streamlit | `streamlit==1.58.0` |
| **Backend Architecture** | Monolithic Python (in-process) | Executed directly inside Streamlit (`app.py`); no separate REST API |
| **LLM Provider & Model** | Google Gemini via LangChain | `gemini-2.5-flash` via `langchain-google-genai==4.2.4`, `google-genai==2.7.0` |
| **Embedding Model** | Sentence Transformers (Hugging Face) | `sentence-transformers/all-MiniLM-L6-v2` (`sentence-transformers==5.5.1`, `transformers==5.9.0`, `torch==2.12.0`) |
| **Vector Database** | FAISS (CPU, in-memory + disk binary) | `faiss-cpu==1.14.2` (`faiss.IndexFlatL2`) |
| **PDF Processing** | PyPDF | `pypdf==6.12.2` |
| **Text Splitting** | LangChain Text Splitters | `langchain-text-splitters==1.1.2` (`RecursiveCharacterTextSplitter`) |
| **RAG / Agent Frameworks (Installed)** | LangChain / LangGraph / LangSmith | `langchain==1.3.2`, `langchain-core==1.4.0`, `langchain-community==0.4.2`, `langgraph==1.2.2`, `langsmith==0.8.6` *(Note: `langgraph` and `langsmith` are installed in `requirements.txt` but not yet used in code)* |
| **Environment Config** | python-dotenv | `python-dotenv==1.2.2` |
| **Data / Numerical** | NumPy, Pandas, Pickle | `numpy==2.4.6`, `pandas==3.0.3`, Python stdlib `pickle` |
| **Validation / Web Servers (Installed)** | Pydantic, Starlette, Uvicorn | `pydantic==2.13.4`, `starlette==1.2.0`, `uvicorn==0.48.0` *(not used in current RAG app)* |

---

## 3. Project Directory Structure

```text
PDF Question Answering System (RAG)/
├── app.py                          # Main Streamlit application entry point
├── README.md                       # Project overview, setup, and usage guide
├── requirements.txt                # Pinned Python dependencies (UTF-16LE encoded)
├── .env                            # Local environment variables (gitignored; contains GOOGLE_API_KEY)
├── .gitignore                      # Ignores testenv/, venv/, .env, vectorstore/, __pycache__/, data/, etc.
├── data/                           # Local sample data directory (gitignored)
│   └── Sample.pdf                  # Sample PDF (~1.1 MB)
├── vectorstore/                    # Persisted local vector store (gitignored)
│   ├── faiss_index.bin             # Serialized FAISS IndexFlatL2 (69 vectors, dim=384)
│   └── chunks.pkl                  # Pickled Python list of 69 text chunk strings
├── utils/                          # Core RAG pipeline modules
│   ├── __init__.py                 # (Not present; Python 3.12 treats utils as a namespace package)
│   ├── embeddings.py               # Loads SentenceTransformer embedding model
│   ├── llm.py                      # Loads ChatGoogleGenerativeAI (gemini-2.5-flash)
│   ├── pdf_loader.py               # Extracts raw text from PDF files using pypdf
│   ├── prompts.py                  # Defines the RAG prompt template
│   ├── rag_pipeline.py             # Orchestrates PDF ingestion, indexing, retrieval, and QA
│   ├── retriever.py                # Performs FAISS L2 similarity search
│   ├── text_splitter.py            # Splits text into overlapping character chunks
│   └── vector_store.py             # Creates, saves, and loads FAISS index and pickled chunks
├── testenv/                        # Local Python 3.12.7 virtual environment (gitignored)
└── Insurance-Premium-Prediction/   # Unrelated nested Git repository (Hugging Face Spaces Streamlit template)
    ├── .git/
    ├── .gitattributes
    ├── Dockerfile
    ├── README.md
    ├── requirements.txt
    └── src/streamlit_app.py
```

### Application Entry Points
- **Primary Entry Point:** `app.py` (launched via `streamlit run app.py`).
- **Core Pipeline Class:** `RAGPipeline` in `utils/rag_pipeline.py` (instantiated and invoked by `app.py`).
- **Unrelated Subdirectory Note:** `Insurance-Premium-Prediction/` is an embedded Git repository containing a generic Hugging Face Spaces Streamlit spiral-plot template (`src/streamlit_app.py`, `Dockerfile`) committed in `e3a95f95` ("Initial deployment"). It is not imported or used by the RAG application.

---

## 4. Current System Architecture

### End-to-End Workflow

1. **Initialization (`app.py`):**
   - Sets Streamlit page config and initializes `st.session_state.messages` as an empty list.
   - Renders sidebar controls ("Clear Chat", "Load Saved Vector DB" if `vectorstore/faiss_index.bin` exists) and system metrics.
2. **Ingestion & Indexing (`Process PDFs` flow):**
   - User uploads one or more `.pdf` files via `st.file_uploader`.
   - `app.py` writes each `UploadedFile` into a temporary file on disk using `tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")`.
   - `app.py` instantiates `RAGPipeline()`, which eagerly loads `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` and `ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)`.
   - `RAGPipeline.process_pdfs(pdf_paths)` iterates over each path:
     - Calls `extract_text_from_pdf(pdf_path)` to concatenate text across all pages.
     - Calls `split_text(text)` using `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`.
     - Appends resulting string chunks to `all_chunks`.
   - Encodes `self.chunks` into dense embeddings via `self.embedding_model.encode(self.chunks)`.
   - Builds a `faiss.IndexFlatL2(dimension)` index and adds all embeddings.
   - Persists the index to `vectorstore/faiss_index.bin` and the chunk list to `vectorstore/chunks.pkl`.
   - Stores the `RAGPipeline` instance in `st.session_state.rag` and resets `st.session_state.messages = []`.
3. **Loading Saved Index (`Load Saved Vector DB` flow):**
   - Instantiates `RAGPipeline()` and calls `rag.load_vectorstore()`, reading `vectorstore/faiss_index.bin` and `vectorstore/chunks.pkl` into `self.index` and `self.chunks`.
4. **Retrieval & Generation (`answer_question` flow):**
   - User submits a query in `st.chat_input`.
   - `app.py` appends the user message to `st.session_state.messages` and calls `st.session_state.rag.answer_question(question)`.
   - `retrieve_relevant_chunks(...)` encodes the query with `all-MiniLM-L6-v2`, casts to `float32`, and runs `index.search(..., top_k=5)`.
   - Retrieved chunks are joined with `"\n\n"` into a single `context` string.
   - `build_prompt(context, question)` formats the context and question into a strict grounding prompt.
   - `self.llm.invoke(prompt)` sends the prompt to `gemini-2.5-flash`.
   - On success, returns `{"answer": response.content, "sources": retrieved_chunks}`.
   - On exception, catches `RESOURCE_EXHAUSTED` (returning a quota warning + `retrieved_chunks[0]`) or other errors (returning the error message).
   - `app.py` renders the assistant answer and an expandable `"📚 Sources Used"` section showing the first 500 characters of each retrieved chunk.

### Architecture Diagram

```mermaid
flowchart TD
    subgraph UI["Streamlit Frontend (app.py)"]
        A[Upload Multiple PDFs] --> B[Write Temp PDFs to Disk]
        L[Click Load Saved Vector DB] --> M[RAGPipeline.load_vectorstore]
        Q[User Query via st.chat_input] --> R[RAGPipeline.answer_question]
    end

    subgraph Ingestion["Document Ingestion & Indexing"]
        B --> C["extract_text_from_pdf (pypdf)"]
        C --> D["split_text (RecursiveCharacterTextSplitter: 1000/200)"]
        D --> E["embedding_model.encode (all-MiniLM-L6-v2, 384d)"]
        E --> F["create_faiss_index (IndexFlatL2)"]
        F --> G[(vectorstore/faiss_index.bin & chunks.pkl)]
    end

    subgraph Retrieval["Retrieval & Generation"]
        M --> G
        R --> H["Query Embedding (all-MiniLM-L6-v2)"]
        H --> I["FAISS index.search (top_k=5, L2)"]
        G --> I
        I --> J["Join Chunks + build_prompt"]
        J --> K["ChatGoogleGenerativeAI (gemini-2.5-flash, temp=0)"]
        K --> O[Answer + 5 Source Chunks]
        K -.->|RESOURCE_EXHAUSTED| P[Fallback: Top-1 Chunk]
    end

    O --> UI
    P --> UI
```

---

## 5. Detailed Component Breakdown

### 1. `app.py` (Streamlit UI)
- **File Location:** `app.py`
- **Important Elements:** Page config, `st.session_state.messages`, `st.session_state.rag`, sidebar controls (`Clear Chat`, `Load Saved Vector DB`), `st.file_uploader`, `Process PDFs` button handler, `st.chat_input` loop, `st.expander("📚 Sources Used")`.
- **Inputs / Outputs:** Accepts uploaded PDF files (`UploadedFile`), button clicks, and chat questions; outputs rendered markdown answers, chunk count metrics, and 500-char source previews.
- **Dependencies:** `streamlit`, `tempfile`, `os`, `utils.rag_pipeline.RAGPipeline`.
- **Implementation Logic:** Manages UI state via `st.session_state`. Creates temporary PDF files on every "Process PDFs" click and passes their paths to `RAGPipeline.process_pdfs()`.
- **Interactions:** Sole consumer of `RAGPipeline`.

### 2. `utils/rag_pipeline.py` (`RAGPipeline`)
- **File Location:** `utils/rag_pipeline.py`
- **Important Classes & Methods:**
  - `RAGPipeline.__init__(self)`: Loads `self.embedding_model` and `self.llm`; initializes `self.index = None`, `self.chunks = None`.
  - `RAGPipeline.process_pdfs(self, pdf_paths)`: Extracts text, splits into chunks, encodes embeddings, builds FAISS index, and saves index + chunks to `vectorstore/`.
  - `RAGPipeline.load_vectorstore(self)`: Loads `vectorstore/faiss_index.bin` and `vectorstore/chunks.pkl`.
  - `RAGPipeline.answer_question(self, question)`: Guards against `self.index is None`, retrieves `top_k=5` chunks, builds prompt, invokes LLM with error handling, returns `{"answer": str, "sources": list[str]}`.
- **Dependencies:** `os`, all other `utils/*` modules.
- **Interactions:** Central orchestrator between UI (`app.py`) and all utility modules.

### 3. `utils/pdf_loader.py`
- **File Location:** `utils/pdf_loader.py`
- **Important Functions:** `extract_text_from_pdf(pdf_path) -> str | None`
- **Dependencies:** `pypdf.PdfReader`.
- **Implementation Logic:** Iterates through `reader.pages`, extracts text per page, appends `"\n"`, and returns the combined string. Catches any `Exception`, prints to stdout, and returns `None`.
- **Interactions:** Called by `RAGPipeline.process_pdfs`.

### 4. `utils/text_splitter.py`
- **File Location:** `utils/text_splitter.py`
- **Important Functions:** `split_text(text) -> list[str]`
- **Dependencies:** `langchain_text_splitters.RecursiveCharacterTextSplitter`.
- **Implementation Logic:** Configures `chunk_size=1000`, `chunk_overlap=200`, `length_function=len`, and splits raw text into string chunks.
- **Interactions:** Called by `RAGPipeline.process_pdfs`.

### 5. `utils/embeddings.py`
- **File Location:** `utils/embeddings.py`
- **Important Functions:** `load_embedding_model() -> SentenceTransformer`
- **Dependencies:** `sentence_transformers.SentenceTransformer`.
- **Implementation Logic:** Instantiates `"sentence-transformers/all-MiniLM-L6-v2"`.
- **Interactions:** Called by `RAGPipeline.__init__`; model instance is passed to `retrieve_relevant_chunks` and used directly in `process_pdfs`.

### 6. `utils/vector_store.py`
- **File Location:** `utils/vector_store.py`
- **Important Functions:**
  - `create_faiss_index(embeddings) -> faiss.IndexFlatL2`
  - `save_faiss_index(index, path)`
  - `load_faiss_index(path) -> faiss.Index`
  - `save_chunks(chunks, path)`
  - `load_chunks(path) -> list[str]`
- **Dependencies:** `faiss`, `numpy`, `pickle`.
- **Implementation Logic:** Converts embeddings to `np.float32`, creates `faiss.IndexFlatL2(embeddings.shape[1])`, adds vectors, and serializes index via `faiss.write_index` and chunks via `pickle.dump`.
- **Interactions:** Called by `RAGPipeline.process_pdfs` and `RAGPipeline.load_vectorstore`.

### 7. `utils/retriever.py`
- **File Location:** `utils/retriever.py`
- **Important Functions:** `retrieve_relevant_chunks(query, model, index, chunks, top_k=3) -> list[str]`
- **Dependencies:** `numpy`.
- **Implementation Logic:** Encodes `[query]`, converts to `float32`, calls `index.search(..., top_k)`, and maps `indices[0]` back to `chunks[i]`.
- **Interactions:** Called by `RAGPipeline.answer_question` (which overrides `top_k=5`).

### 8. `utils/prompts.py`
- **File Location:** `utils/prompts.py`
- **Important Functions:** `build_prompt(context, question) -> str`
- **Dependencies:** None (pure Python f-string).
- **Implementation Logic:** Formats `context` and `question` into a single prompt instructing the LLM to answer only from context or reply `"I could not find the answer in the provided document."`.
- **Interactions:** Called by `RAGPipeline.answer_question`.

### 9. `utils/llm.py`
- **File Location:** `utils/llm.py`
- **Important Functions:** `load_llm() -> ChatGoogleGenerativeAI`
- **Dependencies:** `os`, `dotenv.load_dotenv`, `langchain_google_genai.ChatGoogleGenerativeAI`, optional `streamlit`.
- **Implementation Logic:** Calls `load_dotenv()`, attempts to read `GOOGLE_API_KEY` from `st.secrets` (falling back to `os.getenv("GOOGLE_API_KEY")`), and returns `ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=0)`.
- **Interactions:** Called by `RAGPipeline.__init__`.

---

## 6. RAG Pipeline Configuration

| Parameter / Component | Configured Value / Behavior | Source File |
| :--- | :--- | :--- |
| **Document Loader** | `pypdf.PdfReader` (page-by-page `extract_text()`) | `utils/pdf_loader.py` |
| **Text Splitting Strategy** | `RecursiveCharacterTextSplitter` | `utils/text_splitter.py` |
| **Chunk Size** | `1000` characters (`length_function=len`) | `utils/text_splitter.py` |
| **Chunk Overlap** | `200` characters | `utils/text_splitter.py` |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` | `utils/embeddings.py` |
| **Embedding Dimensions** | `384` (verified in `vectorstore/faiss_index.bin`) | `vectorstore/faiss_index.bin` |
| **Vector Index Type** | `faiss.IndexFlatL2` (exact L2 / Euclidean distance) | `utils/vector_store.py` |
| **Similarity Search Method** | Dense vector L2 distance (`index.search`) | `utils/retriever.py` |
| **Top-k Retrieval** | `5` in `RAGPipeline.answer_question` (function default is `3`) | `utils/rag_pipeline.py`, `utils/retriever.py` |
| **LLM Provider & Model** | `ChatGoogleGenerativeAI`, `model="gemini-2.5-flash"` | `utils/llm.py` |
| **Temperature** | `0` | `utils/llm.py` |
| **Other Generation Params** | Defaults (no `max_tokens`, `top_p`, or `timeout` set) | `utils/llm.py` |
| **Conversation History** | UI-only (`st.session_state.messages`); **not** passed to retriever or LLM | `app.py`, `utils/rag_pipeline.py` |
| **Source Citation Handling** | Raw chunk text list (`sources`), displayed truncated to `500` chars in UI; no filename or page metadata | `app.py`, `utils/rag_pipeline.py` |

### Exact Prompt Template (`utils/prompts.py`)
```text
You are a helpful AI assistant.

Answer ONLY using the information provided in the context.

If the answer is not available in the context, say:
"I could not find the answer in the provided document."

Context:
{context}

Question:
{question}

Answer:
```

---

## 7. Environment and Setup

### Python & Virtual Environment
- **Python Version:** `3.12.7` (verified in `testenv/`).
- **Virtual Environment:** Located at `testenv/` (Windows layout: `testenv\Scripts\python.exe`, `testenv\Scripts\streamlit.exe`).
- **Create / Activate (Windows PowerShell):**
  ```powershell
  python -m venv testenv
  .\testenv\Scripts\Activate.ps1
  ```

### Dependency Installation
```powershell
pip install -r requirements.txt
```
> **Note:** `requirements.txt` is currently encoded as **UTF-16LE with BOM** (`\xff\xfe`). This works with `pip` on Windows, but may require conversion to UTF-8 for Linux/Docker environments or certain CI tools.

### Required Environment Variables
Create a `.env` file in the project root (or configure Streamlit Secrets `.streamlit/secrets.toml` for cloud deployment):
```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

### Running the Application Locally
```powershell
.\testenv\Scripts\streamlit.exe run app.py
```
(Or `streamlit run app.py` when `testenv` is activated.)

### Platform-Specific Requirements
- Developed on **Windows** (`testenv\Scripts\...`, PowerShell-generated `requirements.txt`).
- Uses `faiss-cpu` and `torch==2.12.0` (CPU inference for `all-MiniLM-L6-v2`).
- First run requires internet access to download `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face Hub (if not cached) and to call the Google Gemini API.

---

## 8. Current Features and Implementation Status

| Feature | Status | Details |
| :--- | :--- | :--- |
| Multi-PDF upload & text extraction | **Fully implemented** | `app.py` + `utils/pdf_loader.py` |
| Text chunking (`1000` / `200`) | **Fully implemented** | `utils/text_splitter.py` |
| Sentence-Transformers embedding (`all-MiniLM-L6-v2`) | **Fully implemented** | `utils/embeddings.py` |
| FAISS `IndexFlatL2` indexing & local persistence | **Fully implemented** | `utils/vector_store.py` |
| Load saved vector store from disk | **Fully implemented** | Sidebar button in `app.py` + `RAGPipeline.load_vectorstore()` |
| Top-k semantic retrieval & Gemini 2.5 Flash QA | **Fully implemented** | `utils/retriever.py`, `utils/prompts.py`, `utils/llm.py`, `utils/rag_pipeline.py` |
| Gemini quota exhaustion (`RESOURCE_EXHAUSTED`) fallback | **Fully implemented** | Returns top-1 retrieved chunk on quota error (`utils/rag_pipeline.py`) |
| Chat UI & source chunk previews | **Fully implemented** | `app.py` (500-char preview per chunk) |
| Source citations (document name & page numbers) | **Partially implemented** | Displays raw chunk text only; filename and page numbers are not tracked |
| Conversational memory | **Partially implemented** | Stored in `st.session_state.messages` for UI display only; not sent to LLM |
| Hybrid search (BM25 + Vector), Reranking, Agentic RAG | **Not implemented** | Listed in `README.md` Future Improvements only |
| Evaluation (RAGAS / Retrieval metrics), Guardrails, Tracing | **Not implemented** | `langgraph` & `langsmith` are in `requirements.txt` but unused |
| Automated tests (Pytest), FastAPI backend, Docker | **Not implemented** | No test suite, API server, or RAG Dockerfile exists |
| Live runtime / Streamlit Cloud deployment | **Unverified** | `st.secrets` support exists in `utils/llm.py`, but no live deployment is verifiable |

---

## 9. Testing and Evaluation

- **Existing Tests & Validation Methods:** None. There are no unit tests, integration tests, or test directories in the repository.
- **Evaluation Metrics & Results:** None. Neither retrieval quality (Precision@K, Recall@K, MRR) nor generation quality (faithfulness, answer relevance, groundedness) is currently measured.
- **Error Handling Mechanisms:**
  - `utils/pdf_loader.py`: `try/except` catches PDF read errors, prints to stdout, and returns `None`.
  - `utils/llm.py`: `try/except` around `st.secrets.get(...)` falls back to `os.getenv("GOOGLE_API_KEY")`.
  - `utils/rag_pipeline.py`: Checks `if self.index is None`; wraps `self.llm.invoke(prompt)` in `try/except` with special handling for `"RESOURCE_EXHAUSTED"`.
- **Known Failure Scenarios (Observed in Code):**
  1. **Corrupted/Unreadable PDF:** `extract_text_from_pdf` returns `None`, which is passed directly to `split_text(None)` in `process_pdfs`, raising a `TypeError` in `RecursiveCharacterTextSplitter.split_text`.
  2. **Empty PDF / Image-Only Scanned PDF:** `all_chunks` becomes empty `[]`; `self.embedding_model.encode([])` produces a 1D or empty array, causing `embeddings.shape[1]` in `create_faiss_index` to raise `IndexError`.
  3. **Small Corpus (`len(chunks) < top_k`):** `faiss` returns `-1` for missing neighbor indices when `ntotal < 5`; `chunks[-1]` silently returns the last chunk repeatedly or fails if `chunks` is empty.
  4. **Missing Vector Store Files:** Clicking "Load Saved Vector DB" when `chunks.pkl` is missing (while `faiss_index.bin` exists) will raise `FileNotFoundError`.
  5. **Missing API Key:** `load_llm()` does not validate `api_key is not None`, deferring failure until `self.llm.invoke()`.

---

## 10. Known Issues and Technical Limitations

### Confirmed Issues (Directly Supported by Code)
- **Architectural & State Limitations:**
  - **No Conversational Context:** Each question is answered in isolation; follow-up questions like "What about the second point?" fail because `st.session_state.messages` is never passed to `RAGPipeline.answer_question()`.
  - **Global Overwrite of Vector Store:** Every call to `process_pdfs()` overwrites `vectorstore/faiss_index.bin` and `vectorstore/chunks.pkl`, preventing multi-user isolation or incremental document addition.
  - **No Document/Page Metadata:** `chunks` is a flat `list[str]`. Source attribution cannot identify which PDF file or page number a chunk came from.
- **Performance Bottlenecks:**
  - **Repeated Model Loading:** `RAGPipeline()` is re-instantiated on every "Process PDFs" or "Load Saved Vector DB" click, reloading `SentenceTransformer` and `ChatGoogleGenerativeAI` from scratch without `@st.cache_resource`.
  - **Temporary File Leak:** `app.py` creates temp files with `tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")` and never deletes them after `process_pdfs()` completes.
- **Security Vulnerabilities:**
  - **`pickle.load` Deserialization Risk:** `utils/vector_store.py` uses `pickle.load()` on `chunks.pkl`, which allows arbitrary code execution if the file is tampered with.
  - **No Prompt Injection / Guardrails:** User queries and untrusted PDF text are interpolated directly into an f-string prompt (`utils/prompts.py`) with no input sanitization, output validation, or PII/safety filtering.
- **Maintainability & Packaging:**
  - **`requirements.txt` Encoding:** Saved as UTF-16LE with BOM, which Git marks as binary and non-Windows tools may fail to parse.
  - **Unrelated Submodule:** `Insurance-Premium-Prediction/` is committed as a nested git repo in the project root, unrelated to the RAG system.
  - **No Tests, Type Hints, or Logging:** Uses `print()` in `pdf_loader.py`, no `logging` module, minimal docstrings, and zero automated tests.

### Potential Risks
- **Hallucination Risk:** Relies solely on prompt instruction (`temperature=0`) to stay grounded; no post-generation faithfulness check or citation verification exists.
- **Scalability Limits:** `faiss.IndexFlatL2` performs brute-force exact search and `chunks.pkl` loads all text into memory, which will degrade in latency and RAM on large document collections.
- **API Key / Quota Exposure:** Single shared `GOOGLE_API_KEY` with free-tier rate limits (`RESOURCE_EXHAUSTED` already anticipated in code).

---

## 11. Git and Deployment Status

- **Current Branch:** `main` (ahead of `origin/main` by 1 commit).
- **Remote URL:** `https://github.com/thirukumaran-ml/Multi-Document-RAG-System.git`
- **Working Tree Status:** Clean (`nothing to commit, working tree clean`).
- **Latest Commits:**
  - `e3a95f95` (2026-06-08): `Initial deployment` — added `Insurance-Premium-Prediction` (nested gitlink).
  - `10387289` (2026-05-31): `Initial commit - Multi-Document Question Answering using RAG` — added core RAG files (`app.py`, `README.md`, `requirements.txt`, `.gitignore`, `utils/*`).
- **Existing Deployment Configuration:**
  - No `Dockerfile`, `docker-compose.yml`, CI/CD workflow, or cloud manifest exists for the RAG application.
  - `utils/llm.py` includes `st.secrets.get("GOOGLE_API_KEY", ...)` indicating intent to support Streamlit Community Cloud.
  - `Insurance-Premium-Prediction/Dockerfile` is for an unrelated Hugging Face Spaces template and should not be confused with the RAG app.
- **Current Deployment Status:** Unverified / local only.

---

## 12. Future Upgrade Readiness

| Planned Enhancement | Current Status | Reusable Components | Components to Modify | New Components Required | Compatibility Issues / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Advanced RAG** | Not implemented | `RAGPipeline`, `utils/*` | `utils/rag_pipeline.py`, `utils/text_splitter.py` | Metadata schema (`Document` objects with `source`, `page`), parent-child/semantic chunkers | Current `list[str]` chunks lack metadata; must migrate to `langchain_core.documents.Document` or Pydantic models |
| **Hybrid Retrieval (Semantic + BM25)** | Not implemented | `utils/retriever.py`, `utils/vector_store.py` | `utils/retriever.py`, `utils/vector_store.py` | BM25 index builder/loader (e.g., `rank_bm25`) persisted alongside FAISS | Need `rank-bm25` package; `chunks.pkl` must stay synchronized with both FAISS and BM25 indices |
| **Reciprocal Rank Fusion (RRF)** | Not implemented | `retrieve_relevant_chunks` | `utils/retriever.py` | RRF scoring/merging function | Requires returning ranked chunk IDs/scores rather than plain strings |
| **Cross-Encoder Reranking** | Not implemented | `sentence-transformers` library | `utils/retriever.py`, `utils/rag_pipeline.py` | Cross-Encoder loader (e.g., `CrossEncoder`) & rerank step | Increases CPU latency; model download/caching needed |
| **LangGraph Agentic Workflows** | Installed (`langgraph==1.2.2`), unused | `utils/llm.py`, `utils/retriever.py`, `utils/prompts.py` | `utils/rag_pipeline.py` | Graph state (`TypedDict`/`BaseModel`), nodes, conditional edges | Clean fit; `langgraph` and `langchain-core==1.4.0` are already compatible in `requirements.txt` |
| **Query Classification & Rewriting** | Not implemented | `ChatGoogleGenerativeAI` (`utils/llm.py`) | `utils/prompts.py`, `utils/rag_pipeline.py` | Query router/rewriter node + prompts | Adds extra LLM call(s) per query (latency & quota impact) |
| **Self-Correcting Retrieval** | Not implemented | `utils/retriever.py`, `utils/llm.py` | `utils/rag_pipeline.py` | Relevance grader node + fallback/web-search or rewrite loop | Requires LangGraph cyclic edges and max-retry guard |
| **RAGAS Evaluation** | Not implemented | `RAGPipeline.answer_question` | `utils/rag_pipeline.py` (expose contexts cleanly) | Eval dataset, RAGAS runner script | `ragas` not in `requirements.txt`; note Gemini API rate limits during batch evals |
| **Retrieval Metrics (P@K, R@K, MRR)** | Not implemented | `utils/retriever.py` | `utils/retriever.py` (return chunk IDs/metadata) | Ground-truth Q&A-to-chunk mapping + metric calculator | Current string-only chunks make exact ID matching brittle |
| **Hallucination Detection & Mitigation** | Prompt-only (`temperature=0`) | `utils/prompts.py` | `utils/rag_pipeline.py`, `utils/prompts.py` | Groundedness/faithfulness grader node | Adds 1+ LLM/NLI check per response |
| **Prompt Injection Mitigation** | Not implemented | None | `utils/prompts.py`, `utils/pdf_loader.py` | Input sanitizer, delimiter hardening, classifier | Untrusted PDFs can inject instructions into `context` |
| **LLM Input & Output Guardrails** | Not implemented | `utils/rag_pipeline.py` | `utils/rag_pipeline.py` | Input/output guardrail middleware (PII, toxicity, topic) | Must handle blocked responses gracefully in UI/API |
| **Pydantic Structured Outputs** | Installed (`pydantic==2.13.4`), unused | `utils/llm.py` | `utils/rag_pipeline.py`, `utils/prompts.py` | Pydantic schemas (`AnswerResponse`, `Citation`, `Grade`) | Use `llm.with_structured_output(...)` with `langchain-google-genai==4.2.4` |
| **LangSmith Tracing & Observability** | Installed (`langsmith==0.8.6`), unused | `ChatGoogleGenerativeAI` | `.env`, `utils/rag_pipeline.py` | `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `@traceable` | SentenceTransformer/FAISS steps need `@traceable` to appear in traces |
| **Latency, Token & Cost Monitoring** | Not implemented | `response.usage_metadata` (if returned) | `utils/rag_pipeline.py`, `app.py` | Timing decorators, token/cost logger | Requires capturing `response_metadata`/`usage_metadata` from Gemini |
| **FastAPI Backend** | `starlette`/`uvicorn` installed; `fastapi` missing | All `utils/*` modules | Decouple `st.secrets` in `utils/llm.py`; `app.py` to call API | `fastapi` dependency, API router (`POST /ingest`, `POST /query`) | `utils/llm.py` currently imports `streamlit` inside `load_llm()` |
| **Docker Containerization** | Not implemented for RAG app | `requirements.txt` (after UTF-8 fix) | Convert `requirements.txt` to UTF-8 | `Dockerfile`, `.dockerignore`, `docker-compose.yml` | Large image size due to `torch==2.12.0`; UTF-16LE `requirements.txt` will break Linux `pip` |
| **Automated Testing (Pytest)** | Not implemented | `utils/*` modular functions | `utils/pdf_loader.py`, `utils/rag_pipeline.py` (DI for LLM/embedder) | `pytest` dependency, `tests/` suite with mocked LLM | `RAGPipeline.__init__` eagerly loads heavy models; needs dependency injection for fast unit tests |
| **Statistical Comparison (Baseline vs Agentic)** | Not implemented | Current `RAGPipeline` as baseline | Preserve baseline interface | Benchmark harness, paired statistical tests (`scipy==1.17.1` installed) | `scipy` is already installed; keep current `RAGPipeline` intact as the control baseline |

---

## 13. Developer Handover Summary

- **What Has Been Completed:** A clean, modular baseline RAG prototype (`app.py` + `utils/*`) supporting multi-PDF upload, `pypdf` extraction, `RecursiveCharacterTextSplitter` chunking (`1000`/`200`), `all-MiniLM-L6-v2` embeddings (`384d`), `FAISS IndexFlatL2` persistence, and `gemini-2.5-flash` Q&A.
- **What Currently Works:** Local Streamlit UI, PDF ingestion and vector store creation/reloading (69 chunks verified in `vectorstore/`), semantic retrieval (`top_k=5`), and single-turn Q&A with basic Gemini quota fallback.
- **What Remains Incomplete:** Document/page metadata tracking, conversational memory, hybrid search/reranking, LangGraph agentic orchestration, guardrails, RAGAS/retrieval evaluation, LangSmith tracing, FastAPI backend, Dockerization, and Pytest coverage.
- **Important Architectural Decisions:**
  - Business logic is separated from `app.py` into `utils/`, making it straightforward to wrap in FastAPI or LangGraph—except for `st.secrets` in `utils/llm.py` and eager model loading in `RAGPipeline.__init__()`.
  - `langgraph`, `langsmith`, `pydantic`, `scipy`, `starlette`, and `uvicorn` are already pinned in `requirements.txt`.
- **Recommended Starting Point:**
  1. Convert `requirements.txt` from UTF-16LE to UTF-8 and clean up/remove the unrelated `Insurance-Premium-Prediction/` submodule if not needed.
  2. Refactor `RAGPipeline` to accept injected dependencies (for testability) and store structured `Document` metadata (filename, page number, chunk ID) alongside FAISS/BM25 indices.
  3. Add a `tests/` directory with `pytest` and preserve the current `RAGPipeline` as the baseline for future statistical comparison against the Agentic RAG pipeline.
- **Files to Inspect First:**
  1. [app.py](file:///c:/Projects/PDF%20Question%20Answering%20System%20%28RAG%29/app.py) — UI flow and session state.
  2. [utils/rag_pipeline.py](file:///c:/Projects/PDF%20Question%20Answering%20System%20%28RAG%29/utils/rag_pipeline.py) — Core orchestration and error handling.
  3. [utils/llm.py](file:///c:/Projects/PDF%20Question%20Answering%20System%20%28RAG%29/utils/llm.py) — Gemini configuration and secret loading.
  4. [utils/vector_store.py](file:///c:/Projects/PDF%20Question%20Answering%20System%20%28RAG%29/utils/vector_store.py) and [utils/retriever.py](file:///c:/Projects/PDF%20Question%20Answering%20System%20%28RAG%29/utils/retriever.py) — Indexing and search mechanics.
  5. [requirements.txt](file:///c:/Projects/PDF%20Question%20Answering%20System%20%28RAG%29/requirements.txt) — Exact pinned environment.

---

## 14. Phase 1 Changes (Foundation Upgrade)

On branch `agentic-rag-upgrade`, the project foundation was refactored while preserving baseline behavior:

- **Packaging & Config:** Converted `requirements.txt` from UTF-16LE to UTF-8, added `requirements-dev.txt` (`pytest==9.2.0`), added `.env.example`, and centralized settings in `core/config.py` (`pydantic-settings`). `st.secrets` handling was moved exclusively to `app.py`.
- **Modular Structure & Frozen Baseline:** Split `utils/` into `core/`, `ingestion/`, `retrieval/`, `generation/`, plus Phase 2/4/6 placeholders (`evaluation/`, `agents/`, `guardrails/`) and `tests/`. The original pipeline from `backup-original-rag` is frozen in `baseline/` (using `vectorstore_baseline/` and `chunks.pkl` with whole-text chunking as the Phase 8 control, tagged `v0-baseline-refactored`).
- **Metadata-Aware Per-Page Chunking & JSON Persistence:** `ingestion/pdf_loader.py` and `ingestion/text_splitter.py` now extract and chunk **per page** (rather than whole-document concatenation), attaching `document_id` (first 8 chars of SHA-256), `filename`, `page`, and a stable `chunk_id` (`{filename}::{document_id}::p{page}::c{index}`). `retrieval/vector_store.py` persists chunks as `vectorstore/chunks.json` and raises `VectorStoreNotFoundError` if legacy `chunks.pkl` is encountered.
- **Schemas, Error Handling, Logging & DI:** Added Pydantic models in `core/schemas.py`, custom exceptions in `core/exceptions.py`, standard Python logging in `core/logging.py`, Gemini content-block normalization (`extract_text`), exponential-backoff retries (max 3) on transient LLM errors, and constructor dependency injection in `generation/rag_pipeline.py`.
- **Testing:** Added an offline `pytest` suite (`tests/`) covering config, schemas, PDF loading, vector store persistence, LLM retries, pipeline DI, and `baseline/` isolation.

---

## 15. Phase 2: Baseline Evaluation & Next Steps

> **Note:** Sections 1–13 above document the original pre-upgrade snapshot; Sections 14–15 reflect the current state on branch `agentic-rag-upgrade`.

### Phase 2 Status
- **Benchmark:** Frozen at `35` validated items across 3 PDFs (`Sample.pdf`, `UNIT 2.pdf`, `Unit III- DR and KMeans.pdf`) in `evaluation/benchmark.json` (tag `v2-benchmark-frozen`).
- **Evaluation Runner & Report:** Implemented in `evaluation/metrics.py` and `evaluation/run_eval.py` with per-question answer caching (`evaluation/results/cache_<config>.json`).
- **Dev Split Results (`n=23`, `top_k=5`, `0` errors):** Recorded in `evaluation/results/baseline_report.md`:

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | Recall@5 | MRR | Latency p50 / Max (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.600 (n=15) | 0.933 (n=15) | 1.000 (n=15) | 0.856 (n=15) | 0.967 (n=15) | 0.750 (n=15) | 983.1 / 45606.5 (n=23) |
| `new_vector` | 0.733 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.789 (n=15) | 0.967 (n=15) | 0.822 (n=15) | 1184.2 / 29105.3 (n=23) |

- **Held-out Test Split:** **Not run yet** (reserved for final evaluation).
- **Manual Check:** `evaluation/results/manual_check.csv` (10 sampled dev questions) is generated and awaiting owner scoring (`0` wrong, `1` partial, `2` correct).

### Key Findings
- **Ceiling at `k=5`:** Both configs achieve `Hit@5 = 1.000` and `Recall@5 = 0.967` (`n=15`), making `k=5` uninformative on this benchmark.
- **Small-Sample Noise:** `Hit@1` (`0.600` vs `0.733`) and `MRR` (`0.750` vs `0.822`) differences correspond to ~2 questions out of `15` and are within noise; `multi_doc` (`n=3` dev) is exploratory only.
- **Latency Outliers:** Cached answers preserve original live-call latencies; one-time model loading and ingestion are excluded from per-query timings, while retry backoff sleeps (`time.sleep`) are inside `generation_ms`. The slowest rows (`baseline` `q034`: `45.6 s` gen; `new_vector` `q021`: `29.1 s` gen, `q036`: `10.8 s` gen) were mid/late-run generation spikes rather than first-call warm-up (`q001` retrieval was `36.6 ms` baseline / `126.0 ms` new_vector).
- **Heuristic Rates:** Abstention (`unanswerable`, `n=4`) and clarification (`ambiguous`, `n=4`) rely on keyword heuristics.

### Design Implications for Later Phases
- **Phase 3 (Retrieval):** Judge changes on `Hit@1`, `MRR`, and `Recall@3` rather than `Hit@5`.
- **Phase 5 (Generation Eval):** Answer-level quality requires RAGAS alongside `manual_check.csv`.
- **Phase 8 (Statistical Comparison):** Because evidence-scored sample sizes are small (`15` dev, `~8` test), report `n` and bootstrap confidence intervals, use paired tests and effect sizes, and consider pooling `dev` and `test` for the final comparison.

### Open Decision for Owner (Not Implemented)
- **Benchmark v2 (~15 harder paraphrased/multi-hop questions):** Adding harder questions would provide stronger statistical power and retrieval headroom above the `k=5` ceiling, at the cost of extra manual review effort and a slightly larger benchmark footprint while keeping the project small.

### Next Steps
1. Owner fills `evaluation/results/manual_check.csv`.
2. Owner decides whether to create benchmark `v2` (~15 harder questions).
3. Run the frozen `test` split once for `baseline` and `new_vector` only when requested by the owner.
4. **Phase 3 Ablation Plan:** Evaluate (a) `baseline`, (b) `new_vector` (vector-only), (c) BM25-only, (d) hybrid + Reciprocal Rank Fusion (RRF), and (e) hybrid + RRF + cross-encoder rerank using `evaluation/run_eval.py`.

---

## 16. Phase 3: Advanced Retrieval (BM25, Hybrid + RRF, Cross-Encoder Rerank)

### What Was Built
- **Dependency:** Added pinned `rank-bm25==0.2.2` to `requirements.txt`.
- **BM25 (`retrieval/bm25.py`):** Deterministic regex tokenizer (lowercase, `\w+`, drops length-1 tokens) and in-memory `BM25Index` built from `chunks.json` (no extra disk persistence).
- **RRF Fusion (`retrieval/fusion.py`):** `reciprocal_rank_fusion` (`sum(1/(k + rank))`) merging duplicate `chunk_id`s with deterministic tie-breaking (higher score, better best-rank, smaller `chunk_id`), plus `hybrid_retrieve`.
- **Cross-Encoder Reranker (`retrieval/reranker.py`):** Lazy-loaded CPU `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), logs load time once, injectable for tests, raises `RAGError` on load failure (no silent fallback).
- **Config, Pipeline & UI:** Added `RETRIEVAL_MODE` (`vector` default), `RETRIEVAL_POOL_SIZE` (`20`), `RRF_K` (`60`), and `RERANKER_MODEL` in `core/config.py`; added `score_type` (`distance | bm25 | rrf | rerank`) on `RetrievedChunk` in `core/schemas.py`; added `build_retrieval_strategy` in `generation/rag_pipeline.py`; updated score labels in `app.py`.
- **Eval & Tests:** Extended `evaluation/run_eval.py` with `bm25`, `hybrid_rrf`, `hybrid_rerank`, and `--retrieval-only`; added mock-only `tests/test_retrieval_advanced.py`.

### Fixed Settings (Set Before Viewing Dev Results)
- Candidate pool `N = 20` per retriever, RRF `k = 60`, final `top_k = 5`. Not tuned on dev results.
- *(Exploratory idea for later: test alternative pool sizes `N` or tuned `rrf_k` only on a larger benchmark.)*

### Phase 3 Dev Retrieval Ablation (`evaluation/results/baseline_report.md`)

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | MRR | Ret Mean (ms) | Ret p50 | Ret p95 | Ret Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.600 (n=15) | 0.933 (n=15) | 1.000 (n=15) | 0.856 (n=15) | 0.750 (n=15) | 27.3 (n=23) | 27.5 | 36.3 | 36.6 |
| `new_vector` | 0.733 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.789 (n=15) | 0.822 (n=15) | 36.8 (n=23) | 30.4 | 42.9 | 161.2 |
| `bm25` | 0.867 (n=15) | 0.867 (n=15) | 0.867 (n=15) | 0.833 (n=15) | 0.867 (n=15) | 0.7 (n=23) | 0.5 | 1.6 | 1.8 |
| `hybrid_rrf` | 0.733 (n=15) | 0.867 (n=15) | 0.867 (n=15) | 0.833 (n=15) | 0.800 (n=15) | 17.4 (n=23) | 16.8 | 22.6 | 35.0 |
| `hybrid_rerank` | 0.800 (n=15) | 0.800 (n=15) | 1.000 (n=15) | 0.756 (n=15) | 0.843 (n=15) | 1334.8 (n=23) | 1377.0 | 1717.5 | 1812.8 |

### Open Caveats
- Small evidence-scored dev sample (`n=15`): differences of 1–2 questions are within noise.
- `Hit@5` is saturated on this benchmark; no best configuration is claimed from dev alone.
- Held-out `test` split has **not** been run.

### Next Steps
1. Owner decides when to run the frozen `test` split once across all configs together (no selecting a "best" config from test results).
2. Begin **Phase 4 (LangGraph agentic workflow)**.

---

## 17. Phase 4: Agentic RAG with LangGraph

### What Was Built
- **Prompts (`agents/prompts.py`):** Strict prompts for `route_and_condense`, `grade`, `rewrite_query` (JSON-only for route/grade), `direct_answer`, and `generate` (with `[filename, p.N]` citations and data-only instruction).
- **Graph (`agents/graph.py`):** LangGraph state machine (`AgentState`) using `MemorySaver` checkpointing keyed by `thread_id`, nodes `route_and_condense -> direct_answer | retrieve -> grade -> generate | rewrite_query | abstain`, transient-error retries (max 3), JSON parse fallbacks, duplicate-rewrite guard, per-step `trace`, and `llm_calls` counter. Exposes `run_agent(question, thread_id, graph) -> AnswerResponse`.
- **Config & Schema:** Added `AGENT_MAX_ATTEMPTS` (`2`), `AGENT_HISTORY_WINDOW` (`4`), and `AGENT_RETRIEVAL_MODE` (`hybrid_rerank`) in `core/config.py`; added optional `trace`, `attempts`, `llm_calls`, `standalone_query`, `abstained` fields to `AnswerResponse` in `core/schemas.py`.
- **Streamlit UI (`app.py`):** Added **Agentic mode** toggle, `st.cache_resource` caching for embedding and cross-encoder models, session `thread_id`, and **🧭 Agent trace** expander.
- **Tests (`tests/test_agent_graph.py`):** Mock-only tests covering chitchat routing, history condensation, single-pass generation, rewrite-then-generate, max-attempts abstention, duplicate-rewrite abstention, and JSON parse fallbacks.
- **Evaluation:** Extended `evaluation/run_eval.py` with config `agentic` (single-turn dev split, cached in `evaluation/results/cache_agentic.json`) and generated `evaluation/results/manual_check_agentic.csv`.

### Fixed Settings (Set Before Viewing Dev Results)
- `max_attempts = 2` (max query rewrites), `history_window = 4` turns, grader evaluates top `5` retrieved chunks, `agent_retrieval_mode = hybrid_rerank` (design decision, not tuned on dev results).

### Phase 4 Dev Results (`evaluation/results/baseline_report.md`)

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | MRR | Abstain (unans, heuristic) | Abstain (unans, agent) | Clarify (ambig, heuristic) | Mean Attempts | Mean LLM Calls | Total Mean / p50 / p95 / Max (ms) | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `new_vector` | 0.733 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.789 (n=15) | 0.822 (n=15) | 1.000 (n=4) | N/A (n=0) | 0.250 (n=4) | 0.00 | 1.00 | 3216.0 / 1184.2 / 10438.7 / 29105.3 (n=23) | 0 (n=23) |
| `agentic` | 0.733 (n=15) | 0.800 (n=15) | 0.933 (n=15) | 0.744 (n=15) | 0.797 (n=15) | 0.000 (n=4) | 1.000 (n=4) | 0.000 (n=4) | 0.74 | 4.22 | 15570.3 / 8798.8 / 49902.9 / 56348.2 (n=23) | 0 (n=23) |

### Caveats & Known Issues
- **Abstention heuristic mismatch:** The agent abstained on `4/4` (`1.000`) unanswerable dev items (`agent_abstained=True`), but `evaluation/metrics.py`'s keyword heuristic scored `0.000` because `ABSTAIN_MESSAGE` (`"I could not find enough information in the uploaded documents..."`) does not contain the exact substring `"could not find the answer"`.
- **Small sample & dev-only:** `n=15` evidence-scored dev items, `n=4` unanswerable, `n=4` ambiguous. Answer quality is not yet evaluated (RAGAS is Phase 5).
- **Latency & cost:** `agentic` averages `4.22` LLM calls and `8.8 s` median latency per query vs `1.00` call and `1.2 s` median for `new_vector`.
- **Transient disconnect:** `q028` hit a one-time server disconnect on the initial run and succeeded cleanly upon resuming from the cache.

### Next Steps
1. Owner reviews `manual_check.csv` and `manual_check_agentic.csv`.
2. Begin **Phase 5 (RAGAS answer-quality evaluation)**.
3. Run the frozen `test` split **once** at the end for all configurations together.

---

## 18. Phase 4.1: Error Analysis & Measurement Fixes

### Phase 4 Error Analysis (Read-Only, Saved Dev Results)

**(a) Questions where `agentic` lost `Hit@3` or `Hit@5` vs `new_vector` (`3` of `15`):**
1. **`q011` (`single_doc`):** `new_vector` H3=1.0, H5=1.0 | `agentic` H3=0.0, H5=1.0 (`attempts=0`, `abstained=False`).
   - Original & standalone query (unchanged): *"What are the three disadvantages of One-Hot Encoding mentioned in the text?"*
   - Grade (attempt 0): `sufficient=True` (*explicitly lists Sparsity, No Semantic Meaning, Dimensionality Explosion*).
   - Final top-1 chunk: `UNIT 2.pdf, p.3` (from first attempt; no retry).
2. **`q012` (`single_doc`):** `new_vector` H3=1.0, H5=1.0 | `agentic` H3=0.0, H5=1.0 (`attempts=2`, `abstained=True`).
   - Original: *"In the two-document Bag of Words example, which vocabulary word has the highest count in both documents, and what is that count?"*
   - Attempt 0 grade: `sufficient=False` (*does not show frequency vectors/counts*). Rewrite 1: `'Bag of Words document term matrix frequency counts vocabulary highest'` → `sufficient=False`. Rewrite 2: `'term frequency matrix highest count word two documents'` → `sufficient=False`.
   - Final top-1 chunk: `UNIT 2.pdf, p.8` (from retry attempt 2; abstained).
3. **`q021` (`single_doc`):** `new_vector` H3=1.0, H5=1.0 | `agentic` H3=0.0, H5=0.0 (`attempts=1`, `abstained=False`).
   - Original: *"In the K-means worked example, which points are assigned to Cluster 1 when the three current centroids are (3, 9.5), (6.5, 5.25), and (1.5, 3.5)?"*
   - Attempt 0 grade: `sufficient=False` (*missing dataset points/calculations*). Rewrite 1: `'K-means clustering step iteration example points centroids assignment'` → `sufficient=True` (*explains working steps*).
   - Final top-1 chunk: `Unit III- DR and KMeans.pdf, p.18` (from retry attempt 1).

**(b) Answerable dev questions (`single_doc` + `multi_doc`, `n=15`) & false-abstention rates:**
- Agent abstained on `1/15` (`q012`, `attempts=2`, `hit_5=1.0`): false-abstention rate `0.067` (agent flag and updated heuristic).
- `q021` had `hit_5=0.0`, `agent_abstained=False`, `attempts=1`; `q025` (`attempts=1`, `hit_5=1.0`); `q026` (`attempts=2`, `hit_5=1.0`). All other 11 answerable items had `attempts=0`, `hit_5=1.0`, `agent_abstained=False`.
- Updated heuristic false-abstention rates on answerable (`n=15`): `baseline`: `0.067` (`1/15`), `new_vector`: `0.200` (`3/15`), `agentic`: `0.067` (`1/15`).

**(c) Single-turn questions altered by `route_and_condense` (`1/23`):**
- `q032` (`unanswerable`): `"a worked DBSCAN example"` → `"the worked DBSCAN example"`.

**(d) Per-node latency from dev traces (`agentic_dev.csv`):**
- `generate`: calls=`17`, mean=`7032.2 ms`, max=`42808.4 ms`
- `route_and_condense`: calls=`23`, mean=`3813.0 ms`, max=`44588.8 ms`
- `grade`: calls=`40`, mean=`1929.0 ms`, max=`19348.6 ms`
- `retrieve`: calls=`40`, mean=`1374.6 ms`, max=`3785.3 ms`
- `rewrite_query`: calls=`17`, mean=`1072.3 ms`, max=`5528.2 ms`
- `abstain`: calls=`6`, mean=`0.0 ms`, max=`0.0 ms`

**(e) Ambiguous dev questions (`n=4`):**
- `q036` (*"How does this learning model work?"*): answered (`abstained=False`, `attempts=0`) — `"Based on the provided documents, reinforcement learning works as a feedback-based learning model..."`
- `q037` (*"What is the main problem with it?"*): answered (`abstained=False`, `attempts=0`) — `"The biggest catch with Label Encoding (the \"Ordinal\" issue) is that it makes the computer think there is an order or rank [UNIT 2.pdf, p.3]..."`
- `q038` (*"Why is it needed?"*): generated fallback text (`abstained=False`, `attempts=1`) — `"I could not find enough information in the uploaded documents."`
- `q041` (*"How is it defined?"*): abstained (`abstained=True`, `attempts=2`) — `"I could not find enough information in the uploaded documents to answer this question."`

### Fixed in Phase 4.1
- **Abstention heuristic (`evaluation/metrics.py`):** Added `"could not find enough information"` matching `ABSTAIN_MESSAGE` in `agents/prompts.py`, plus unit tests in `tests/test_eval_metrics.py`.
- **Report (`evaluation/run_eval.py`, `evaluation/results/baseline_report.md`):** Added the **Abstention & False-Abstention Summary** table (separate columns for heuristic vs agent flag, unanswerable vs answerable) and noted the abstention/false-abstention trade-off in **How to Read This Report**.
- **Checkpoint serialization (`agents/graph.py`):** Stored `chunks` and `sources` as JSON-serializable dicts in `AgentState` (`_serialize_chunks` / `_deserialize_chunks`); verified zero warnings under `LANGGRAPH_STRICT_MSGPACK=true`.

### Historical Design Decisions Before Phase 5

Rewrite and evidence selection were subsequently addressed in the limited forms described in Section 19. Clarification and latency tuning are out of scope.
1. **Rewrite prompt preserves key terms:** Keep original nouns/numbers and add at most a few synonyms instead of dropping specifics (as happened in `q021`). *Trade-off:* reduces topic drift during retries, at the risk of narrower lexical recall when the original phrasing mismatches the document.
2. **Keep best attempt's evidence instead of last attempt:** Track the highest-scoring or first-sufficient chunk pool rather than overwriting `chunks` on every retry. *Trade-off:* prevents a bad rewrite from degrading final sources (e.g., `q012`/`q021`), but adds small state/scoring logic to choose which attempt wins.
3. **Add a clarification route for ambiguous questions:** Extend `route_and_condense` to detect underspecified queries and ask a clarifying question directly. *Trade-off:* improves UX on ambiguous queries without extra LLM calls, at the risk of false positives asking for clarification on answerable short queries.
4. **Latency reduction options:** Use a faster/lighter model for `route_and_condense` and `grade` (which account for 63 of 80 LLM calls in traces). *Trade-off:* cuts median latency and quota pressure significantly, but introduces a second model config to maintain and may reduce grading strictness.

---

## 19. Phase 5: LLM Evaluation with RAGAS & `agentic_v2`

### What Was Built
- **`agentic_v2` (`agents/prompts.py`, `agents/graph.py`, `evaluation/run_eval.py`):** Pre-declared fixes added as a separate config (`agentic` kept untouched):
  1. `REWRITE_QUERY_PROMPT_V2` keeps all key terms (names, numbers, acronyms, technical terms), allows at most two synonyms/related terms, and avoids repeating any previously seen query (`seen_queries`).
  2. Evidence selection on `abstain` returns `first_chunks` (first attempt's chunks) rather than the last failed retry.
  - **Caveat:** Both changes were motivated by Phase 4.1 dev-set error analysis (**dev-informed**), so `agentic_v2` dev metrics are not a clean held-out comparison on `dev`.
- **Isolated `evalenv/` (`requirements-eval.txt`):** `ragas==0.4.4` requires transitive upgrades conflicting with `testenv/` pins (e.g., `huggingface_hub` major bump `1.x -> 2.x`, `datasets` vs `fsspec==2026.4.0`, `langchain-core` `1.4.0 -> 1.9.6`). Following Option B, `testenv/` and `requirements.txt` remain untouched; `ragas==0.4.4`, `langchain-google-genai`, `sentence-transformers`, `pandas`, and `python-dotenv` are installed and pinned in `requirements-eval.txt`.
- **Self-contained CLI (`evaluation/ragas_eval.py`):** Imports no project packages; imports `ragas` lazily so pure helpers (sample building, resume filtering, incremental CSV append, aggregation, call estimation) are unit-tested in `testenv/` (`tests/test_ragas_eval.py`). Uses local `sentence-transformers/all-MiniLM-L6-v2` embeddings (zero API embedding calls) and `ResponseRelevancy(strictness=1)` because `gemini-2.5-flash` rejects multiple candidates.
- **Settings:** Judge model configurable via `RAGAS_JUDGE_MODEL` (default: `gemini-2.5-flash`, `temperature=0`). `unanswerable` and `ambiguous` items are excluded from RAGAS scoring.
- **Report (`evaluation/run_eval.py`, `evaluation/results/baseline_report.md`):** Added `agentic_v2` to the agentic table (with dev-informed note), added **Phase 5 RAGAS (dev, answerable questions)** with `n`, NaN/error counts, abstained counts, optional noise check, and side-by-side manual check support.

### Phase 5 Dev Results (`evaluation/results/baseline_report.md`)

**Agentic Retrieval (`agentic_v2` is dev-informed):**

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | MRR | Abstain (unans, agent) | False Abstain (ans, agent) | Mean Attempts | Mean LLM Calls | Total Mean / p50 / p95 / Max (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `new_vector` | 0.733 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.789 (n=15) | 0.822 (n=15) | N/A (n=0) | N/A (n=0) | 0.00 | 1.00 | 3216.0 / 1184.2 / 10438.7 / 29105.3 (n=23) |
| `agentic` | 0.733 (n=15) | 0.800 (n=15) | 0.933 (n=15) | 0.744 (n=15) | 0.797 (n=15) | 1.000 (n=4) | 0.067 (n=15) | 0.74 | 4.22 | 15570.3 / 8798.8 / 49902.9 / 56348.2 (n=23) |
| `agentic_v2` | 0.867 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.789 (n=15) | 0.897 (n=15) | 1.000 (n=4) | 0.067 (n=15) | 0.78 | 4.30 | 14543.5 / 9959.2 / 41216.4 / 49907.9 (n=23) |

**Final RAGAS results (dev, all answerable questions):**

| Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | NaN/Failed | Flagged abstentions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 1.000 (n=15) | 0.654 (n=15) | 0.583 (n=15) | 0.967 (n=15) | 0 err / 0 NaN | 1/15 |
| `new_vector` | 0.844 (n=15) | 0.549 (n=15) | 0.663 (n=15) | 0.967 (n=15) | 0 err / 0 NaN | 3/15 |
| `agentic_v2` | 0.927 (n=15) | 0.703 (n=15) | 0.684 (n=15) | 0.900 (n=15) | 0 err / 0 NaN | 2/15 |

Active `ragas_baseline.csv`, `ragas_new_vector.csv`, `ragas_agentic_v2.csv` each contain 15 unique IDs, all four scores populated and no recorded errors. The older `ragas_agentic_v2.bak.csv` contains two missing rows per metric (8 NaN cells) and is excluded from reporting. 45 scored config/question pairs are not 45 independent questions. Confirm identical paired IDs before formal inference.

**Sensitivity analysis (excluding flagged refusals; descriptive only):**

| Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Rows retained |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 1.000 (n=14) | 0.701 (n=14) | 0.624 (n=14) | 1.000 (n=14) | 14/15 |
| `new_vector` | 0.972 (n=12) | 0.686 (n=12) | 0.646 (n=12) | 1.000 (n=12) | 12/15 |
| `agentic_v2` | 1.000 (n=13) | 0.750 (n=13) | 0.713 (n=13) | 0.962 (n=13) | 13/15 |

### Reporting correction (verified 24 December 2026)

- The original table counted only the RAGAS CSV abstained flag, which missed standard refusals. In `evaluation/run_eval.py`, join saved dev answer rows by ID and calculate the union of the existing keyword heuristic and agent flag. Agentic v2 keyword heuristic flags 2/15 and agent flag 1/15, union 2/15. Original category-specific saved abstention flag is not sufficient to identify answerable false abstentions.
- Check missing/duplicate IDs and dev membership; treat non-finite scores as missing. Keep both all-question and sensitivity tables with n. Explicit filenames exclude the backup. Raw scores and frozen benchmark unchanged. Reporting regeneration required zero Gemini calls.
- `08fb9eb1` fixed retrying blank RAGAS rows and recording exception types; all dev scoring is now complete, and no further dev judge calls are necessary.
- `69e61159` committed the report update and was pushed. `v5-ragas-eval` was updated before its first push and now refers to that commit (which also includes earlier Phase 6 work). Syntax, anchor mismatch, synthetic reporting, combined abstention, ID guard and backup exclusion checks passed in sandbox. Local tests: 88 passed, 1 warning, 16.12 s; evaluation flags disabled.

### Caveats

Agentic v2 has numerically higher answer relevancy and context precision but lower context recall than both controls on n=15 dev questions; no statistical superiority established. New Vector faithfulness rises from 0.844 (n=15) to 0.972 (n=12) excluding flagged refusals, suggesting refusal behavior contributes to the difference, not proving a causal effect of per-page chunking. Different subset sizes mean the sensitivity table is not a paired comparison. Keyword checks can misclassify; near-perfect faithfulness may be judge leniency or easy questions. Gemini 2.5 Flash judges Gemini-generated answers (self-preference risk). Judge scores are noisy, dev-informed changes are not held-out evidence, and the benchmark is small and LLM-drafted from overlapping texts. Test split not run. RAGAS 0.4.4 and anyio deprecations are not blockers, so no upgrades solely to silence warnings.

Manual evaluation remains pending; the current report says not completed. Existing report code creates a file containing two answer columns and one correctness field. Do not apply one score to multiple configurations; inspect headers and attribute per-answer judgments correctly.

---

## 20. Phase 6: Guardrails-lite — partial, not closed

### Verified commits

| Commit | Change |
| :--- | :--- |
| `f6d99a14` | Integrated guardrails into standard and agent pipelines; added guardrails/injection.py, guardrails/output_checks.py, guardrails/apply.py, core/query_log.py and tests/test_guardrails.py; updated graph, pipeline, config and schemas |
| `18472d0c` | Ignore query logs |
| `08fb9eb1` | Retry blank RAGAS rows and record exception type |
| `0e14cf62` | Remove accidentally tracked terminal Git-diff artifact; inspected contents had no visible credentials |
| `69e61159` | Correct RAGAS abstention reporting and add sensitivity analysis |

All pushed. The temporary `phase6_patch.py` is absent, as expected; do not reapply it. Dedicated `tests/test_guardrails_integration.py` absent. Streamlit warning integration is not verified (app.py did not show guardrails references in source search). No v6 tag yet.

### Guardrail architecture

- Settings fields `guardrails_enabled`, `query_log_enabled` default true; `AnswerResponse.guardrails` is optional. Integration uses shared helpers in guardrails/apply.py for input checking, suspicious chunk screening, output checks, and query logging. Inspect actual function signatures before changes.
- Input checks use empty/overlong input validation and Unicode-normalized regex prompt injection rules. Rule-based defense is bypassable and can falsely flag valid input. Chunk screening drops suspicious retrieved instructions. Citation checks compare agent-requested citations with retrieved filename/page metadata; not applicable to prompts that do not request citations.
- Output checks flag rather than block or modify answers. Pre-declared groundedness score: mean across answer sentences of maximum cosine similarity to any retrieved chunk using local all-MiniLM-L6-v2, flag below 0.40. This is a proxy, not hallucination detection. Verify actual implementation before claiming all details work.
- Query logs go to ignored `logs/queries.jsonl`. Avoid private content and secrets in records or third-party traces. Existing local tests pass, but guardrails-on smoke test and targeted mock integration coverage still needed.

---

## 21. Remaining roadmap — ordered, lean

### A. Manual evaluation (next)

Inspect `evaluation/results/manual_check.csv` and `manual_check_agentic.csv` (if present): headers, IDs or question mapping, sample categories, and completion counts. Keep existing 10-question seed-42 sample where possible. Owner scores each actual answer 0 wrong / 1 partial / 2 correct using saved reference and evidence; correctly handle ambiguous/unanswerable cases. Distinguish agentic v1 and v2 answers. Correct side-by-side reporting if needed so one correctness value is not attributed to all configurations. Report n per config and label exploratory owner review; no extra Gemini calls.

### B. Close Phase 6

1. Request `app.py`, `guardrails/apply.py`, existing guardrail tests and appropriate entry-point sources. Add Streamlit warnings and an expander with guardrail metadata; preserve chat history. Do not guess helper names/signatures.
2. Add only missing mock integration coverage for blocked query avoiding retrieve/LLM, disabled flags, suspicious chunks, metadata/logging. Reuse mocks, no network or model downloads.
3. With both flags true, smoke-test normal question, harmless injection test, normal question. Verify block and log records; use only sample PDFs.
4. Offline guardrail evaluation: 15 synthetic adversarial prompts, 3 poisoned chunks, and 5 owner-written cases without looking at regexes. Report n for input block rate, benign false-positive rate on the 35 frozen benchmark questions (input checks only, not held-out system evaluation), poisoned chunk detections and false flags on saved real chunks. Cite validity on agent answers where metadata exists; do not invent missing file/page metadata. Groundedness: 15 matched and 15 seeded mismatched dev answer/context pairs, group means, AUROC and flag rates at 0.40; no threshold tuning. Use saved results and no Gemini calls; inspect CSV/metadata/benchmark structures first. Report shared author and small n limitations, bypassability and proxy limitations.
5. README, handover, pytest and tag `v6-guardrails`. Raw results remain ignored. Place the concise guardrail summary in tracked docs or request approval for a specific `guardrail_report.md` exception (currently only baseline_report.md is tracked in results).

### C. Phase 7: Monitoring-lite

Capture input/output tokens via existing response usage_metadata per LLM call in standard and agent modes, distinguishing missing vs zero metadata. Extend existing JSONL log with token counts, estimated cost, latency, abstention and guardrail flags. One small Streamlit Monitoring view over local JSONL: latency distribution/node latency if available, tokens, cost, block/abstention and guardrail rates. Verify official current Gemini pricing before estimates; distinguish paid-tier estimated cost from actual free-tier cost. Optional LangSmith environment-only tracing with sample data. No databases or new monitoring infrastructure. Tag `v7-monitoring`.

### D. Phase 8: Paired statistics and ONE held-out evaluation

Pre-declare three primary contrasts: new_vector vs baseline; hybrid_rerank vs new_vector; agentic_v2 vs new_vector. Primary retrieval metrics Hit@1 and reciprocal rank, RAGAS faithfulness/context recall only for configs with generation scores (hybrid_rerank retrieval-only, do not invent RAGAS results or add unnecessary API calls). Pair by question ID; metrics and valid n separately. Paired bootstrap 95% CI of mean differences, exact McNemar for binary outcomes, Wilcoxon signed-rank for continuous scores, Holm correction across applicable contrasts per metric family, mean paired difference and proportionate detectable-effect discussion. SciPy 1.17.1 already pinned in main requirements; verify installed. Dev 23 total/15 evidence-scored; test 12 total/about 8 evidence-scored. Use dev as exploratory; report held-out test separately and any pooled results explicitly exploratory due to dev-informed changes. Test split has not been run. Evaluate it once at the end for all final configs together, no winner selection or tuning and resume only missing/errored items with cached Gemini calls. Retrieval-only configs require no Gemini calls; generation and RAGAS restricted to baseline, new_vector, agentic_v2; check split-specific CLI/output paths first to preserve dev artifacts. Both flags false. Tag `v8-final-eval`.

### E. Phase 9 and polish

Minimal FastAPI endpoints /health and /query reusing existing pipeline/schemas, ask before dependency addition; no auth/database for portfolio demo. CPU-only Dockerfile, pinned deps, consider model prefetch. Streamlit deployed to Hugging Face Spaces Docker SDK (port 7860), API key through secret, sample PDFs only for public demo, per-session limit and warning on private documents. Consider standard hybrid_rerank default with Agentic mode toggle for latency; not an evaluation superiority claim. No Vercel for heavy backend. Optional tiny GitHub Actions pytest workflow. Final README architecture/results with n and honest limitations, DESIGN_NOTES.md for interviews, short demo and resume bullets. Merge into main only after final verification and owner approval.

**Out of scope:** benchmark expansion, retriever/agent tuning, new clarification route, judge model experiments, new guardrail libraries, PII detection, LLM hallucination checker, advanced statistics, Prometheus/Grafana/OpenTelemetry, Kubernetes/AWS/GCP, multi-service Docker deployment, unnecessary refactoring.

### PowerShell reference

```powershell
git branch --show-current
git status
git --no-pager log --oneline -5

# Tests in testenv
python -m pytest -q

# Regenerate saved dev report without extra Gemini calls
$env:GUARDRAILS_ENABLED="false"
$env:QUERY_LOG_ENABLED="false"
python -m evaluation.run_eval report

# Re-enable before local app smoke testing
$env:GUARDRAILS_ENABLED="true"
$env:QUERY_LOG_ENABLED="true"
streamlit run app.py
```

Use evalenv only for RAGAS and preserve completed dev scores. Do not run the held-out split yet. Commit small reviewed steps with explicit files, not blind git add ., push only the upgrade branch and milestone tags. Update this handover at verified checkpoints.
