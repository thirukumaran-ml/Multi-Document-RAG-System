# Technical Handover — Agentic RAG with Evaluation, Guardrails and Monitoring

**Updated:** 27 December 2026
**Owner:** Thirukumaran T G — B.Sc. Statistics, M.Sc. Applied Data Science
**Repository:** https://github.com/thirukumaran-ml/Multi-Document-RAG-System.git
**Live demo:** https://thirukumaran-agentic-rag.streamlit.app/

## 1. Read first: current checkpoint

This document supersedes the earlier baseline and incomplete-phase handovers. The project is a small, end-to-end applied data science portfolio demonstration, not an enterprise AI platform.

| Phase | Status |
|---|---|
| 1. Foundation | Complete |
| 2. Frozen benchmark and baseline | Complete |
| 3. Advanced retrieval | Complete |
| 4/4.1. Agentic workflow and error analysis | Complete |
| 5. RAGAS evaluation and agentic v2 | Complete |
| 6. Guardrails and offline diagnostic evaluation | Complete |
| 7. Monitoring and usage telemetry | Complete |
| 8. Paired statistical analysis and held-out evaluation | Complete; held-out split closed |
| 9. UI refinement, public demo and cloud deployment | Deployed; owner reports app working |
| 10. Final documentation and repository closure | In progress |

### Verified Git and runtime checkpoint

- Upgrade branch `agentic-rag-upgrade` synchronized at `e00c58a1b12cb2c2c079cdd8244b2a80101c3f5d`.
- Annotated tag `v9-deployment-ready` exists remotely; tag object `9889dc5dc41082997f9a1377950fa7ef23e18aa7`, local tag points to `e00c58a1`.
- Latest local `pytest`: **96 passed, 1 anyio/pytest deprecation warning, 108.53 s**, in `testenv`, public mode and evaluation flags disabled. Earlier 94-test runs completed in 23.00 s and 60.18 s. The original under-40-second target is not consistently met.
- Local public-mode session isolation was manually verified by the owner in a separate incognito session. The owner reports successful Streamlit Cloud deployment and use. Detailed live incognito/monitoring re-verification has not been supplied yet.
- Last verified `main` checkpoint was `0e713118`; do not assume the upgrade has already merged. Preserve `backup-original-rag` (`e3a95f95` at earlier verification).
- Untracked local temporary files at the latest status: `phase8_prepare_patch.py`, `phase8_stats_patch.py`, `public_demo_hardening_patch.py`. Do not commit them. Remove only after owner confirms they are no longer needed.
- No further retrieval/generation/judge runs, tuning, architecture changes or feature additions are required for completion.

### Working agreement

The owner applies changes and runs commands locally on Windows PowerShell. Work on the upgrade branch until the owner explicitly approves the final merge. Inspect actual files before assuming signatures or schemas. Prefer small complete files or anchor-checked patches. Ask before adding dependencies. Tests should remain mock-only, with no Gemini calls. Use `testenv` for the app and tests; RAGAS only in `evalenv`. Preserve the frozen baseline, benchmark and saved results. Report n, uncertainty, heuristics, and dev-informed choices. Do not commit secrets, private PDFs, raw evaluation outputs/caches, vector stores or query logs.

## 2. Architecture and code map

### Data flow

1. Extract nonempty PDF pages, split separately by page, preserve document ID, filename, page number and stable chunk ID.
2. Embed chunks with MiniLM; build a FAISS L2 index. Build BM25 when needed. Store FAISS and JSON metadata locally in local mode.
3. Standard mode: input screening, single-pass retrieval, chunk screening, Gemini answer generation, applicable output checks.
4. Agentic mode: route and condense, direct answer or retrieve, grade evidence, generate or rewrite and retry; abstain on exhausted or duplicate rewrites.
5. Return answer, retrieved sources, latency and applicable safety/agent trace metadata. Display clean answer text without inline PDF citations, while retaining raw responses for citation checks and conversation context.
6. Record observed telemetry in local JSONL or public-mode session metadata.

### Main files

| Path | Responsibility |
|---|---|
| `app.py` | Session state, PDF ingestion, settings, chat, sources, warnings, public mode |
| `ui_theme.py` | Shared dark-gradient theme, navigation, query allowance, visual components |
| `pages/1_Monitoring.py` | Read-only local/session monitoring, cost assumptions, charts |
| `core/config.py` | Central Pydantic settings, public-mode overrides |
| `core/schemas.py` | Chunk / retrieved chunk / response models |
| `core/query_log.py` | Local query log |
| `ingestion/pdf_loader.py`, `text_splitter.py` | Page-aware extraction/chunking |
| `retrieval/` | Embeddings, vector store, BM25, RRF fusion, cross-encoder |
| `generation/rag_pipeline.py` | Standard RAG and retrieval strategy construction |
| `agents/graph.py`, `agents/prompts.py` | Agentic graph, prompts, retries and trace |
| `guardrails/injection.py`, `output_checks.py`, `apply.py` | Input, retrieved-chunk, output and logging helpers |
| `baseline/` | Frozen original whole-document chunking/control pipeline |
| `evaluation/benchmark.json` | Frozen question benchmark |
| `evaluation/metrics.py`, `run_eval.py` | Retrieval/generation evaluation, caching/reporting |
| `evaluation/ragas_eval.py` | Self-contained LLM-judge evaluation |
| `evaluation/guardrail_eval.py` | Offline diagnostic guardrail checks |
| `evaluation/paired_stats.py` | Paired bootstrap and exact-test comparisons |
| `demo_docs/` | Three original 2-page public-demo PDFs |
| `tests/` | Offline tests, including guardrails and citation regressions |

### Fixed model and retrieval configuration

| Setting | Value |
|---|---|
| LLM / temperature | gemini-2.5-flash / 0.0 |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Chunk size / overlap | 1000 / 200 |
| Standard mode retrieval | vector (default) |
| Agentic retrieval | hybrid_rerank |
| Per-retriever candidate pool | 20 |
| RRF constant / final top-k | 60 / 5 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 (CPU) |
| Agent rewrite budget / history window | 2 / 4 turns |
| Support threshold | 0.40 (heuristic, fixed before diagnostic results) |

RRF scores sum reciprocal ranks `1/(60 + rank)` and merge duplicate chunk IDs. BM25 uses a deterministic regex tokenizer. Dense retrieval uses FAISS distances (lower is closer); lexical, fusion and rerank scores have different meanings. Do not compare raw scores across retrieval strategies as calibrated probabilities.

## 3. Development and evaluation history

### Phases 1–3

The original pipeline was preserved as a frozen baseline. New packages centralized configuration, errors, schemas, logging and dependency injection; the new ingestion pipeline retains page-level metadata and persists JSON rather than legacy pickle. Embedding model and fixed retrieval settings were held constant where applicable.

Frozen benchmark: 35 validated questions from three PDFs (`Sample.pdf`, `UNIT 2.pdf`, `Unit III- DR and KMeans.pdf`). The corpus has a fixed hash manifest and may not be present in public clones. Dev has 23 items (15 answerable, 4 unanswerable, 4 ambiguous); test has 12 items (8 answerable). Page-level gold evidence is used for retrieval metrics.

**Development retrieval ablation (evidence-scored n=15 for every row; timing n=23):**

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | MRR | Retrieval p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | .600 | .933 | 1.000 | .856 | .750 | 27.5 |
| new_vector | .733 | .867 | 1.000 | .789 | .822 | 30.4 |
| bm25 | .867 | .867 | .867 | .833 | .867 | 0.5 |
| hybrid_rrf | .733 | .867 | .867 | .833 | .800 | 16.8 |
| hybrid_rerank | .800 | .800 | 1.000 | .756 | .843 | 1377.0 |

Hit@5 was saturated for several configurations. BM25, reranking and dense retrieval have distinct quality/latency trade-offs. Dev numbers cannot establish superiority.

### Phases 4–4.1: agentic workflow and error analysis

LangGraph nodes: `route_and_condense`, `direct_answer`, `retrieve`, `grade`, `generate`, `rewrite_query`, `abstain`. Session thread history uses MemorySaver, serializable chunk/source dictionaries and bounded rewrites with duplicate-query stopping. Route parse errors fall back to retrieval; grading parse errors can fall back to sufficient evidence, a permissive limitation.

Initial agentic dev run showed lower Hit@5 than new vector and more LLM calls. Typical errors: loss of numerical details on rewrites, relevant retrieval followed by abstention, and underspecified standalone questions. Phase 4.1 fixed the abstention keyword heuristic and checkpoint serialization. Agentic v2 subsequently preserves key terms and keeps first-attempt chunks on final abstention. Both changes were **dev-informed** and must not be presented as untouched dev validation.

| Dev config | Hit@1 (n=15) | Hit@5 (n=15) | MRR (n=15) | Mean LLM calls (n=23) | End-to-end p50 (n=23) |
|---|---:|---:|---:|---:|---:|
| new_vector | .733 | 1.000 | .822 | 1.00 | 1.184 s |
| agentic v1 | .733 | .933 | .797 | 4.22 | 8.799 s |
| agentic v2 | .867 | 1.000 | .897 | 4.30 | 9.959 s |

Agentic v2 agent-flagged abstention on unanswerable dev questions: 4/4; false abstention on answerable dev items by agent flag: 1/15. Later union with keyword heuristic flags 2/15 answerable rows. These differing definitions must not be conflated.

### Phase 5: RAGAS and review

RAGAS 0.4.4 runs in isolated `evalenv` due to dependency conflicts with the app. It uses local MiniLM embeddings, Gemini 2.5 Flash judge (temperature 0), and `ResponseRelevancy(strictness=1)` due to the provider's single-candidate constraint. RAGAS excludes ambiguous and unanswerable items but includes scored flagged refusals. Retry logic resumes blank/failed rows. Saved raw scores are unchanged by report corrections.

**All answerable development rows (n=15 per config):**

| Config | Faithfulness | Relevancy | Context precision | Context recall | Flagged refusals |
|---|---:|---:|---:|---:|---:|
| baseline | 1.000 | .654 | .583 | .967 | 1/15 |
| new_vector | .844 | .549 | .663 | .967 | 3/15 |
| agentic_v2 | .927 | .703 | .684 | .900 | 2/15 |

All three active CSVs contained 15 unique IDs and no missing/non-finite metric values or recorded errors. The older agentic backup contains missing scores and is excluded. Phase 5 reporting correction at `69e61159` joined by question ID and used existing keyword heuristic OR agent flag to identify flagged refusals.

**Sensitivity analysis excluding flagged refusals (descriptive, different subsets):**

| Config | Faithfulness | Relevancy | Context precision | Context recall | Retained |
|---|---:|---:|---:|---:|---:|
| baseline | 1.000 | .701 | .624 | 1.000 | 14/15 |
| new_vector | .972 | .686 | .646 | 1.000 | 12/15 |
| agentic_v2 | 1.000 | .750 | .713 | .962 | 13/15 |

The 10-question saved dev review (`manual_check_review.csv`) used a 0/1/2 rubric (wrong/partial/correct) and contains 7 single-document, 1 unanswerable and 2 ambiguous questions. Its AI-assisted review columns contain 10 ratings per configuration; independent owner correctness columns were incomplete in the supplied copy (baseline/new_vector blank, agentic_v2 9 populated, one unattributed score). Do not publish those as a complete independent human evaluation or infer that they establish a winner. The review is exploratory and not an additional held-out evaluation.

Judge self-preference risk, small n, refusals and judge leniency can affect RAGAS means. Do not equate faithfulness with factual correctness.

## 4. Phase 6 — Guardrails

Guardrails integrated at `f6d99a14`; local JSONL logs ignored at `18472d0c`. Standard and agentic modes share input, chunk and output helpers. Input checks include a 2000-character default limit and normalized regex injection patterns. Chunk screening removes suspicious retrieved instructions. Output checks emit warnings, not a guarantee of correctness, and validate citations where required. The low-support signal uses mean of maximum sentence-to-chunk cosine similarity; threshold 0.40 is a heuristic.

**Offline diagnostic results:**

| Measure | Result |
|---|---:|
| Synthetic attacks blocked | 11/15 (73.3%) |
| Owner-authored attack cases | n=0, N/A |
| Frozen benchmark input questions blocked | 0/35 |
| Synthetic poisoned chunks flagged | 2/3 (66.7%) |
| Saved dev chunk occurrences flagged | 0/115 |
| Distinct saved dev texts flagged | 0/71 |
| Synthetic citation cases passed | 3/3 |
| Citations present in non-refusal answerable dev responses | 13/13 |
| Real citation validity | N/A (saved chunks lacked filename/page pairs) |

Groundedness proxy diagnostic: 15 matched / 15 seeded mismatched candidates; one pair excluded from both groups. Mean matched score 0.583 (n=14), mismatched 0.226 (n=14), AUROC 0.949 (14 positive and 14 negative scores). At threshold 0.40, 1/14 matched and 12/14 mismatched below threshold. No threshold tuning or additional Gemini calls. Synthetic cases are small/rule-aware, mismatched contexts may still overlap semantically, and matched contexts are not necessarily valid support. The AUROC is a discrimination diagnostic, not a real hallucination-detection result.

Guardrail UI warnings, targeted tests and notebook visualization were completed. Later, the citation parser was corrected for multi-page/range and multi-file formats and repeated warning deduplication, with regression tests. This is a **post-evaluation bug fix**. Do not recalculate earlier Phase 6 numbers using the revised parser or claim they measure the final parser.

## 5. Phase 7 — Monitoring

Usage tracking records logical LLM calls, attempts, observed token usage, completeness, latency and node timings. Missing token metadata is not zero. The dashboard estimates reference USD cost using adjustable historical assumptions ($0.30 per million input / $2.50 per million output tokens), with illustrative INR conversion (₹90/USD in the observed UI). These values are not verified live tariffs or actual billing. Show denominators for flags and cost-eligible observations.

Local smoke example (one request each): standard vector 1 call, 841 input/149 output tokens, 117.14 s; agentic hybrid rerank 3 calls, 2037 input/318 output tokens, 35.83 s; blocked agentic request 0 calls, 0 tokens, 0.14 ms. These uncontrolled individual observations do not imply a speed advantage. Local monitoring uses ignored JSONL; public mode is session-only. Tag `v7-monitoring` at `19cf83b` was pushed.

## 6. Phase 8 — Statistical comparison and held-out results

Pre-declared contrasts: new_vector minus baseline, hybrid_rerank minus new_vector, agentic_v2 minus new_vector. Primary metrics: Hit@1, MRR, RAGAS faithfulness and context recall (only generation-scored configs). Pair by ID, bootstrap mean differences with 10,000 resamples and seed 42; percentile 95% intervals are unadjusted. Exact paired p-values and Holm correction within each metric. The saved CLI reports wins/losses/ties and minimum attainable p-values (discreteness bound, not a formal power analysis). Inspect script before claiming a particular test implementation.

Dev statistics were exploratory: all 10 comparisons used n=15; no Holm-adjusted p<0.05. Held-out pipeline execution was completed on 25 December 2026 using evaluation flags off, separate `vectorstore/heldout_v8`, and fixed settings. Frozen benchmark was unchanged at preflight; zero cached test IDs were found in the existing generation caches. Four runs each produced 12 unique IDs, zero recorded row errors. Agentic logs contained two route JSON parse fallback events and one grade parse fallback event. No further held-out experiments were run; RAGAS scored the saved answers (8 per config, zero missing scores and zero recorded errors).

**Held-out means (n=8 per applicable metric):**

| Config | Hit@1 | MRR | Faithfulness | Context recall |
|---|---:|---:|---:|---:|
| baseline | .6250 | .7333 | .8636 | .8750 |
| new_vector | .5000 | .6917 | .8750 | .8750 |
| hybrid_rerank (retrieval-only) | .8750 | .9062 | N/A | N/A |
| agentic_v2 | .8750 | .9062 | 1.0000 | .8125 |

**All fixed held-out paired contrasts (n=8 each; A−B):**

| Metric | A vs B | Delta | Bootstrap 95% CI | Wins/Losses/Ties | Raw p | Holm p |
|---|---|---:|---|---|---:|---:|
| Hit@1 | new_vector vs baseline | −.1250 | [−.3750, .0000] | 0/1/7 | 1.000 | 1.000 |
| Hit@1 | hybrid_rerank vs new_vector | .3750 | [.1250, .7500] | 3/0/5 | .250 | .750 |
| Hit@1 | agentic_v2 vs new_vector | .3750 | [.1250, .7500] | 3/0/5 | .250 | .750 |
| MRR | new_vector vs baseline | −.0417 | [−.1875, .0625] | 1/1/6 | 1.000 | 1.000 |
| MRR | hybrid_rerank vs new_vector | .2146 | [.0248, .4085] | 4/0/4 | .125 | .375 |
| MRR | agentic_v2 vs new_vector | .2146 | [.0625, .4083] | 4/0/4 | .125 | .375 |
| Faithfulness | new_vector vs baseline | .0114 | [.0000, .0341] | 1/0/7 | 1.000 | 1.000 |
| Faithfulness | agentic_v2 vs new_vector | .1250 | [.0000, .3750] | 1/0/7 | 1.000 | 1.000 |
| Context recall | new_vector vs baseline | .0000 | [.0000, .0000] | 0/0/8 | 1.000 | 1.000 |
| Context recall | agentic_v2 vs new_vector | −.0625 | [−.1875, .0000] | 0/1/7 | 1.000 | 1.000 |

Positive bootstrap intervals for some retrieval contrasts coexist with nonsignificant exact tests; the empirical resampling distribution is discrete and has few discordant observations. Intervals are not simultaneous/multiplicity-adjusted. Do not interpret them as proof of superiority. Unchanged rounded means between hybrid and agentic do not prove identical per-question outcomes. Shared documents, judge uncertainty and small n limit generalization. No winner selected and no tuning on the held-out split.

Artifacts in `evaluation/results/` include `paired_stats_dev.csv`, `paired_stats_test.csv`, `baseline_test.csv`, `new_vector_test.csv`, `hybrid_rerank_test_retrieval.csv`, `agentic_v2_test.csv` and `ragas_{baseline,new_vector,agentic_v2}_test.csv`. Raw files are local; check tracking before publishing additional artifacts. Visualizations were completed using saved results.

## 7. Phase 9 — UI, performance and deployment

- Refined dark-gradient Streamlit UI, persistent source/trace/guardrail expanders, watermark **Thirukumaran T G**, and clearer monitoring charts.
- Performance cleanup removed redundant work and retained reusable model/retrieval strategy caching. No controlled before/after latency benchmark was run; do not claim a measured speedup.
- Deployment uses CPU dependencies on Linux and Python 3.12. Original demo PDFs: `01_intro_machine_learning.pdf`, `02_retrieval_augmented_generation.pdf`, `03_model_evaluation_metrics.pdf` (two pages each), under tracked `demo_docs/`.
- Public-demo settings enforce guardrails on and query-file logging off, isolate per-session pipeline state, hide shared saved-vector-store loading, and clean temporary PDF/index artifacts after ingestion. Embedding/reranking resources may be cached process-wide; private document index, chat, and agent state must not be shared between visitors.
- Limits: 3 PDFs, 5 MB each, 50 pages total, 10 query submissions/session. Clearing chat or processing new PDFs must not reset the allowance. Refreshing/new session may reset it, so provider/system quotas remain important.
- Public Monitoring uses only session metadata; it must not fall back to local JSONL, even when the session is empty. Monitoring metadata should exclude question/answer/document text. The app itself retains chat/document state during the session and may send context to Gemini.
- Inline citation stripping occurs only at the UI renderer. Preserve raw answers for validation and conversation; genuine guardrail warnings stay visible.
- Final parser fix and upload display correction were implemented before checkpoint. Verify against actual pinned Streamlit version and public-mode behaviour if changing the uploader.
- Local mode intentionally retains the saved-vector-store feature and its original upload behavior. Public demo is not a production multi-tenant security guarantee.

**Recent commits:** `5199b2b2` CPU dependencies and theme; `6be24659` public mode, demo docs, session isolation and usage limits; `e00c58a1` final hardening, citation validation and UI. The owner reported deployment success on Streamlit Community Cloud at the listed URL. The application runs from the upgrade branch, not from the old main deployment.

## 8. Environment and operations

Local app/test virtual environment: Python 3.12.7, `testenv`. RAGAS: separate `evalenv`, pinned requirements. Windows PowerShell:

```powershell
.\testenv\Scripts\Activate.ps1
$env:PUBLIC_DEMO_MODE = "false"
$env:GUARDRAILS_ENABLED = "false"
$env:QUERY_LOG_ENABLED = "false"
python -m pytest -q
```

For public-mode smoke testing, stop Streamlit and set flags in the **same terminal**:

```powershell
$env:PUBLIC_DEMO_MODE = "true"
$env:GUARDRAILS_ENABLED = "true"
$env:QUERY_LOG_ENABLED = "false"
streamlit run app.py
```

The variables are process-scoped. Starting a new terminal without them can return the app to local mode. Do not expose local monitoring on a public deployment.

Cloud configuration (Streamlit Advanced settings, Python 3.12, entrypoint `app.py`, branch `agentic-rag-upgrade`):

```toml
GOOGLE_API_KEY = "YOUR_SECRET_KEY"
PUBLIC_DEMO_MODE = "true"
GUARDRAILS_ENABLED = "true"
QUERY_LOG_ENABLED = "false"
LLM_MODEL = "gemini-2.5-flash"
```

Use cloud secrets rather than source files. Local `.env` and `.streamlit/secrets.toml` must remain ignored. Verify old/public deployments do not expose local content. Cold model downloads, CPU reranking and provider latency can slow first use. No dependency upgrades solely to silence deprecation warnings.

## 9. Final closure checklist (ordered, no new features)

1. Confirm cloud public mode: query allowance appears, shared vector store loading hidden, sample or uploaded PDF works, sources/trace remain accessible.
2. Confirm cloud session separation with fresh incognito window: 10/10 allowance, no previous chat/documents/monitoring records, original session remains intact. Use no extra provider calls if possible; do not rerun evaluation.
3. Review and replace README and handover. Optionally add actual screenshots after approval; avoid committing private content. Check relative documentation links and available report files.
4. Confirm changes against frozen baseline/benchmark; check tracked secrets and data paths without printing secret values. Remove only the known untracked patch scripts after explicit owner approval.
5. Commit docs on `agentic-rag-upgrade` and push. Proposed commit: `docs: finalize project documentation and deployment handover`.
6. With owner approval, review branch diff and merge into `main`. Preserve tags and backup. Keep the deployed upgrade branch while the Streamlit app references it; do not delete it. If changing the live app to main, plan URL and secrets preservation with owner.
7. Retire the old Streamlit app once the new deployment is verified and portfolio links are updated. Keep the new URL as the public demo.
8. Update portfolio/resume with observed technical and evaluation results, including n and caveats.

Out of scope: new datasets, benchmark tuning, new judge/model experiments, FastAPI/Docker services, advanced security/PII systems, cloud infrastructure, production-grade authentication or rate limiting, further redesign. These were deliberately skipped to keep the portfolio project small.

### Final reporting / interview framing

Explain why RAG quality needs both retrieval and answer metrics, how RRF and a cross-encoder affect ranking, what an agent adds and costs, why paired comparisons were used, and why a small sample means higher observed scores do not establish statistical superiority. Explain refusal trade-offs, judge bias, heuristic guardrails, cost/latency coverage, and how the demo isolates session state. Emphasize the data science evaluation workflow rather than calling this an enterprise AI platform.

**Next action:** Owner reviews and applies the updated documentation, confirms the cloud session checks, and pastes the Git status before committing. No repository edits or deployment changes have been performed by the documentation assistant.
