# Agentic RAG with Evaluation, Guardrails and Monitoring

A multi-document PDF question-answering system that combines retrieval-augmented generation (RAG), a LangGraph agentic workflow, systematic evaluation, lightweight guardrails and an interactive monitoring dashboard.

Built as an applied data science portfolio project with an emphasis on **measurable retrieval quality, answer evaluation, statistical comparison, reliability trade-offs and deployability**.

[![Live demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://thirukumaran-agentic-rag.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/Local%20tests-96%20passed-success)

**Live application:** https://thirukumaran-agentic-rag.streamlit.app/

**Author:** Thirukumaran T G | B.Sc. Statistics | M.Sc. Applied Data Science

## 1. Project overview

Standard RAG retrieves relevant passages and passes them to an LLM. This project also implements an agentic pipeline that routes questions, condenses conversational context, grades retrieved evidence, rewrites queries when evidence is insufficient, and abstains when it cannot establish adequate support.

The objective is to compare retrieval and generation strategies using a frozen benchmark rather than assuming additional agent complexity improves every answer.

### Features

- Multi-PDF upload and page-aware source metadata.
- Dense FAISS retrieval, BM25, reciprocal rank fusion (RRF) and cross-encoder reranking.
- Standard and agentic question-answering modes.
- Conversational follow-up handling, bounded retries and abstention.
- RAGAS answer-quality evaluation and paired statistical comparisons.
- Rule-based prompt-injection screening, citation checks and semantic support warnings.
- Monitoring of latency, LLM calls, token usage, reference cost estimates and safety signals.
- Public demo with original sample PDFs, session-specific documents and monitoring, and usage limits.

## 2. Try the live application

1. Open the [Streamlit demo](https://thirukumaran-agentic-rag.streamlit.app/).
2. Choose **Try Sample Documents** or upload your own text-based PDFs.
3. Process the documents, select Standard or Agentic RAG and ask a question.
4. Expand **Sources**, **Guardrail details** or **Agent Execution Trace** to inspect the response.
5. Open **Monitoring** to see observations for the current session.

Example question for the sample documents: *What is Reciprocal Rank Fusion?*

Public mode allows up to 3 PDFs, 5 MB per PDF, 50 pages in total and 10 submitted questions per session. A new session starts a fresh allowance. The allowance is not a global rate limit.

**Privacy:** Do not upload confidential documents. Relevant document excerpts and questions may be sent to Gemini. Public mode disables shared query-file logging and shared saved-index loading; monitoring uses session-specific metadata. These are demo safeguards, not an audited security guarantee.

## 3. Architecture

```mermaid
flowchart TD
    PDF[PDF documents] --> P[Page-aware extraction and chunking]
    P --> V[MiniLM embeddings and FAISS]
    P --> B[BM25 index]
    Q[User question] --> I[Input guardrails]
    I --> M{Pipeline mode}
    M -->|Standard| S[Dense retrieval]
    M -->|Agentic| A[Route and condense]
    A -->|Document query| H[Dense plus BM25 with RRF]
    V --> S
    V --> H
    B --> H
    H --> R[Cross-encoder rerank]
    S --> C[Chunk screening]
    R --> C
    C -->|Agentic| G{Evidence sufficient?}
    G -->|No and retries remain| W[Rewrite query]
    W --> H
    G -->|No and retries exhausted| X[Abstain]
    G -->|Yes| L[Gemini generation]
    C -->|Standard| L
    A -->|Direct response| D[Direct answer]
    L --> O[Output checks]
    X --> U[Response and sources]
    O --> U
    D --> U
    U --> T[Monitoring metadata]
```

The diagram summarizes the main flow; the implementation also contains duplicate-rewrite stopping logic, parse fallbacks and transient-error handling.

### Retrieval strategies

| Strategy | Description |
|---|---|
| Dense vector | MiniLM sentence embeddings and FAISS L2 search |
| BM25 | Lexical ranking using token frequencies |
| Hybrid RRF | Combine dense and lexical rankings through reciprocal rank fusion |
| Hybrid rerank | Rerank the fused candidates using a CPU cross-encoder |

Standard RAG uses vector retrieval by default. Agentic RAG uses hybrid reranking, a bounded rewrite budget of 2 and a history window of 4 turns. Fixed retrieval settings: candidate pool 20, RRF constant 60, top-k 5, chunk size 1000 and overlap 200.

## 4. Evaluation methodology

- Frozen benchmark: **35 questions across three PDFs**; 23 development questions and 12 held-out test questions.
- Evidence-scored and RAGAS-eligible subsets: 15 dev and 8 held-out answerable questions.
- Retrieval metrics include Hit@k, Recall@k and mean reciprocal rank (MRR).
- Generation metrics: RAGAS faithfulness, answer relevancy, context precision and context recall.
- Development-set error analysis informed the agentic v2 rewrite and abstention-evidence changes; dev results are exploratory.
- Paired comparisons use aligned question IDs, 10,000 bootstrap resamples, seed 42, exact paired tests and Holm-adjusted p-values within each metric.
- Guardrails and query-file logging were disabled during the controlled retrieval/generation evaluations. The held-out pipeline evaluation was run once; RAGAS scored its saved answers.
- Generation responses were cached to minimize repeated provider calls. RAGAS used a separate environment and the same Gemini model family as the generator.

### Development results — RAGAS (n = 15 per configuration)

| Configuration | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---:|---:|---:|---:|
| Frozen baseline | 1.000 | 0.654 | 0.583 | 0.967 |
| New vector | 0.844 | 0.549 | 0.663 | 0.967 |
| Agentic v2 | 0.927 | 0.703 | 0.684 | 0.900 |

All 45 config/question scoring rows were complete (15 distinct questions, not 45 independent observations). Flagged refusals were included; the separate sensitivity analysis excludes them descriptively. These development results do not establish a winner.

### Held-out results

All four pipeline runs completed 12 questions each without recorded row errors. Retrieval and RAGAS comparisons below use the 8 answerable/evidence-scored questions per applicable configuration.

| Configuration | Hit@1 | MRR | RAGAS faithfulness | RAGAS context recall |
|---|---:|---:|---:|---:|
| Frozen baseline | 0.625 | 0.7333 | 0.8636 | 0.8750 |
| New vector | 0.500 | 0.6917 | 0.8750 | 0.8750 |
| Hybrid rerank (retrieval-only) | 0.875 | 0.9062 | — | — |
| Agentic v2 | 0.875 | 0.9062 | 1.0000 | 0.8125 |

The three generation configurations each had 8 complete RAGAS rows with no missing metric values. The retrieval-only configuration was not generation-scored.

Compared with new vector, agentic v2 and hybrid rerank each had an observed Hit@1 increase of 37.5 percentage points (3 additional hits out of 8) and MRR difference of about +0.215. **No pre-declared comparison achieved Holm-adjusted significance at 0.05.** Small n, ties and the shared corpus limit inference. A nonsignificant result does not demonstrate equivalence; an improvement in retrieval rank does not guarantee better answers.

## 5. Guardrails and observability

### Offline guardrail checks (historical Phase 6)

| Check | Observed result |
|---|---:|
| Synthetic injection prompts blocked | 11/15 (73.3%) |
| Benchmark questions blocked by input screening | 0/35 |
| Synthetic poisoned chunks flagged | 2/3 |
| Saved dev chunk occurrences flagged | 0/115 (71 distinct texts) |
| Synthetic citation cases passed | 3/3 |
| Matched versus mismatched support-score AUROC | 0.949 (14 pairs after exclusion) |

These are small diagnostic checks, not claims of production security. The saved chunks were not independently labeled benign. The support score is an embedding-similarity heuristic, not a hallucination detector. Real citation validity was not evaluable from the saved text-only retrieval artifacts. The citation parser was subsequently corrected for multi-page and multi-document references; historical results were not rerun.

### Monitoring dashboard

- Latency and agent-node timing.
- Observed input/output token usage, including coverage and completeness.
- Reference API cost in USD and illustrative INR equivalent (not actual billing).
- Blocked requests, agentic abstention and low-support rates, with applicable denominators.

Local development can use ignored JSONL logs; the public demo reads only the current session's monitoring records. Observational dashboard latency is not a controlled benchmark.

## 6. Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| UI and deployment | Streamlit / Streamlit Community Cloud |
| Orchestration | LangChain, LangGraph |
| LLM | Google Gemini 2.5 Flash |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Lexical retrieval | rank-bm25 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| PDF extraction | PyPDF |
| Evaluation | RAGAS 0.4.4, SciPy, pandas, NumPy |
| Visualization and tests | Altair, pytest |

## 7. Repository structure

```text
Multi-Document-RAG-System/
├── app.py                  # Streamlit chat and document controls
├── ui_theme.py             # Shared UI theme
├── pages/1_Monitoring.py   # Monitoring dashboard
├── core/                   # Settings, schemas, telemetry and errors
├── ingestion/              # PDF loading and page-aware chunking
├── retrieval/              # Dense, BM25, fusion and reranking
├── generation/             # Standard RAG pipeline and prompts
├── agents/                 # LangGraph workflow and prompts
├── guardrails/             # Input, chunk and output checks
├── baseline/               # Frozen original control pipeline
├── evaluation/             # Benchmark, metrics, runners and reports
├── demo_docs/              # Original public demo PDFs
├── tests/                  # Offline mock-based regression tests
├── .streamlit/config.toml  # Deployment theme settings
├── requirements.txt
├── requirements-dev.txt
├── requirements-eval.txt
├── .env.example
├── README.md
└── handover.md
```

Local data, indexes, secrets, query logs and raw evaluation artifacts must not be published inadvertently. The public sample PDFs are distinct from the original benchmark corpus.

## 8. Run locally (Windows PowerShell)

```powershell
git clone https://github.com/thirukumaran-ml/Multi-Document-RAG-System.git
cd Multi-Document-RAG-System
git switch agentic-rag-upgrade
python -m venv testenv
.\testenv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GOOGLE_API_KEY` in the local ignored `.env` file. Do not commit it.

```powershell
$env:PUBLIC_DEMO_MODE = "false"
streamlit run app.py
```

For a local public-demo smoke test, stop the app, set `PUBLIC_DEMO_MODE=true`, `GUARDRAILS_ENABLED=true` and `QUERY_LOG_ENABLED=false` in the same terminal and restart it. The first model load may be slow.

### Tests

```powershell
python -m pip install -r requirements-dev.txt
$env:PUBLIC_DEMO_MODE = "false"
$env:GUARDRAILS_ENABLED = "false"
$env:QUERY_LOG_ENABLED = "false"
python -m pytest -q
```

At deployment checkpoint `e00c58a1`: **96 passed, one dependency deprecation warning, 108.53 seconds**. The suite passed but exceeded the original 40-second runtime target.

### Evaluation artifacts

See [technical handover](handover.md) and [evaluation report](evaluation/results/baseline_report.md). The private original corpus and saved raw results may be required for local reproduction. RAGAS uses `requirements-eval.txt` in a separate `evalenv`; do not mix it with the app environment. The held-out split is closed for this project version; do not rerun it to tune or select a winner.

## 9. Limitations

- Small benchmark of three documents; results do not establish general superiority.
- Same-model-family LLM judge, noisy scores, heuristic refusal detection and differing refusal subsets.
- Agentic execution incurs additional LLM calls, latency and potential JSON parse fallbacks.
- Rule-based security checks can miss attacks or flag benign text; similarity is only a support proxy.
- Text-based PDFs only; image-only scanned PDFs are not supported.
- Public-demo limits are session-based, not account-wide or provider-wide. Cloud resource limits and model cold starts can affect responsiveness.
- The app is a portfolio demo, not a production-grade secure document platform.

## Author

**Thirukumaran T G**
B.Sc. Statistics | M.Sc. Applied Data Science

[GitHub](https://github.com/thirukumaran-ml) · [Live demo](https://thirukumaran-agentic-rag.streamlit.app/)
