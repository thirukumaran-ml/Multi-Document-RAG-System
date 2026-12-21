# 🤖 AI Document Assistant (RAG)

A Retrieval-Augmented Generation (RAG) application that allows users to upload multiple PDF documents and ask questions using natural language.

The application combines semantic search, vector databases, and Google's Gemini LLM to provide context-aware answers directly from uploaded documents.

---

## 🚀 Features

* 📄 Multi-PDF Upload
* ✂️ Intelligent Text Chunking
* 🔍 Semantic Search using Sentence Transformers
* 🗄️ FAISS Vector Database
* 💬 ChatGPT-style Interface
* 📚 Source Citations
* ⚡ Persistent Vector Database
* 🤖 Gemini 2.5 Flash Integration
* 🎨 Streamlit User Interface

---

## 🏗️ Architecture

PDF Upload

↓

Text Extraction

↓

Text Chunking

↓

Sentence Embeddings

(all-MiniLM-L6-v2)

↓

FAISS Vector Store

↓

Retriever

↓

Gemini 2.5 Flash

↓

Answer + Sources

---

## 🛠️ Tech Stack

### Frontend

* Streamlit

### NLP & RAG

* LangChain
* Sentence Transformers
* FAISS

### LLM

* Google Gemini 2.5 Flash

### PDF Processing

* PyPDF

---

## 📂 Project Structure

```text
PDF Question Answering System (RAG)
├── app.py                  # Streamlit application entry point
├── requirements.txt        # Pinned runtime dependencies (UTF-8)
├── requirements-dev.txt    # Runtime + pytest test dependencies
├── .env.example            # Environment variable template
├── README.md
├── handover.md
├── core/                   # Config, Pydantic schemas, logging, exceptions
├── ingestion/              # Metadata-aware PDF loading and per-page chunking
├── retrieval/              # Embeddings, FAISS + JSON vector store, retriever
├── generation/             # Gemini LLM loader, prompts, DI-enabled RAGPipeline
├── baseline/               # Frozen original pipeline (whole-text chunking, control)
├── evaluation/             # Phase 2 placeholder
├── agents/                 # Phase 4 placeholder
├── guardrails/             # Phase 6 placeholder
├── tests/                  # Automated pytest suite (mocked, offline)
├── data/
└── vectorstore/
```

## ⚙️ Installation

```bash
git clone <repository-url>
cd "PDF Question Answering System (RAG)"
pip install -r requirements.txt
# For development / running tests:
pip install -r requirements-dev.txt
```

## 🔑 Environment Variables

Copy `.env.example` to `.env` and set your Gemini API key:

```bash
cp .env.example .env
```

```env
GOOGLE_API_KEY=your_google_api_key_here
```

## ▶️ Run Application

```bash
streamlit run app.py
```

## 🤖 Agentic Mode

Toggle **Agentic mode** in the Streamlit sidebar (enabled by default). When disabled, the app uses the single-pass `RAGPipeline`.

```mermaid
flowchart LR
    S((START)) --> R[route_and_condense]
    R -->|needs_retrieval=false| D[direct_answer] --> E((END))
    R -->|needs_retrieval=true| RET[retrieve]
    RET --> G[grade]
    G -->|sufficient=true| GEN[generate] --> E
    G -->|insufficient & attempts < max| RW[rewrite_query]
    RW -->|new query| RET
    RW -->|duplicate query| ABS[abstain]
    G -->|insufficient & attempts >= max| ABS --> E
```

- **Default Settings (`core/config.py`):** `AGENT_MAX_ATTEMPTS=2` (max query rewrites), `AGENT_HISTORY_WINDOW=4` (last 4 turns via LangGraph `MemorySaver`), `AGENT_RETRIEVAL_MODE=hybrid_rerank`.
- **Agent Trace:** Expand **🧭 Agent trace** under any answer to inspect each node, elapsed time, rewritten queries, grader reason, attempt count, and total LLM calls.

## 🔍 Retrieval Modes

Set `RETRIEVAL_MODE` in `.env` (default: `vector`):

| Mode | Description |
| :--- | :--- |
| `vector` | Dense FAISS L2 search using `all-MiniLM-L6-v2` (default; lower distance = closer). |
| `bm25` | In-memory BM25Okapi lexical search over `chunks.json` (higher score = better). |
| `hybrid` | Dense top-`N` + BM25 top-`N` merged with Reciprocal Rank Fusion (`RRF_K=60`). |
| `hybrid_rerank` | `hybrid` candidate pool (`RETRIEVAL_POOL_SIZE=20`) reranked on CPU with `cross-encoder/ms-marco-MiniLM-L-6-v2`. |

> **First-use note:** `hybrid_rerank` downloads `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face on first use and runs on CPU (~1.3s median retrieval latency on the 119-chunk corpus).

## 🧪 Run Tests

```bash
pytest -v
```

## 📏 RAGAS Evaluation (Isolated `evalenv/`)

Because `ragas==0.4.4` requires newer transitive dependencies than `requirements.txt`, RAGAS runs in a separate virtual environment (`evalenv/`, gitignored) while the rest of the project stays in `testenv/`:

```bash
python -m venv evalenv
evalenv\Scripts\pip install -r requirements-eval.txt
evalenv\Scripts\python -m evaluation.ragas_eval run --configs baseline new_vector agentic_v2 --batch-size 5
```

- **Resume & caching:** Results are appended incrementally to `evaluation/results/ragas_<config>.csv`. Re-running skips completed `(config, id)` pairs and retries errored/quota-failed rows.
- **Embeddings & judge:** Embeddings use the local `sentence-transformers/all-MiniLM-L6-v2` model (no API embedding calls). Set `RAGAS_JUDGE_MODEL` in `.env` (default: `gemini-2.5-flash`). Using the same model family for generation and judging introduces self-judging bias risk; prefer a separate judge model when quota allows.
- **`agentic_v2` caveat:** The two `agentic_v2` tweaks (key-term-preserving rewrite prompt and first-attempt sources on abstain) were motivated by `dev`-set error analysis and should not be treated as a clean held-out comparison on `dev`.

---

## 📊 Evaluation

1. **Corpus:** Place benchmark PDFs in `evaluation/corpus/` (gitignored; used alongside `data/Sample.pdf`). On load, `evaluation/benchmark.json` verifies every PDF's SHA-256 hash.
2. **Draft & Validate Benchmark:**
   ```bash
   python -m evaluation.benchmark draft      # writes evaluation/benchmark_draft.json
   python -m evaluation.benchmark validate   # writes approved items to evaluation/benchmark.json
   ```
3. **Run Evaluation & Generate Report:**
   ```bash
   python -m evaluation.run_eval run --config baseline --split dev --top-k 5
   python -m evaluation.run_eval run --config new_vector --split dev --top-k 5
   python -m evaluation.run_eval report
   ```
4. **Outputs (`evaluation/results/`):**
   - `<config>_<split>.csv` & `<config>_<split>_meta.json` — per-question metrics, latencies, and run metadata.
   - `baseline_report.md` — summary tables and reading guide.
   - `manual_check.csv` — 10 sampled `dev` questions; fill the `correctness` column with `0` (wrong), `1` (partial), or `2` (correct).
5. **Caching & Resuming:** Every LLM response is cached per question in `evaluation/results/cache_<config>.json`. Re-running `run` skips completed questions and resumes only missing or errored items.
6. **Governance Rules:** `evaluation/benchmark.json` is **frozen** (changes require a new version and owner approval), and the `test` split must **not** be used for tuning.

---

## 📸 Application Features

* Upload multiple PDF documents
* Build a semantic knowledge base
* Ask questions in natural language
* View retrieved source chunks
* Persistent FAISS storage
* Chat history support

---

## 🎯 Future Improvements

* Hybrid Search (BM25 + Vector Search)
* Conversational Memory
* PDF Page References
* Cloud Storage Integration
* Advanced RAG Evaluation

---

## 👨‍💻 Author

Thiru Kumaran

B.Sc Statistics | M.Sc.Applied Data Science 

Built using Streamlit, Gemini, FAISS and Sentence Transformers.
