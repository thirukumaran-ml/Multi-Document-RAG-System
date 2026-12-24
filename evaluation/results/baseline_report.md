# Baseline Evaluation Report (Dev Split)

## Overall Retrieval Metrics (Items with Gold Evidence Only)

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@1 | Recall@3 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.600 (n=15) | 0.933 (n=15) | 1.000 (n=15) | 0.522 (n=15) | 0.856 (n=15) | 0.967 (n=15) | 0.750 (n=15) |
| `new_vector` | 0.733 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.622 (n=15) | 0.789 (n=15) | 0.967 (n=15) | 0.822 (n=15) |

## Breakdown by Category (Dev Split)

| Category | Config | Hit@1 | Hit@5 | MRR | Abstention (heuristic) | Clarification (heuristic) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `single_doc` | `baseline` | 0.583 (n=12) | 1.000 (n=12) | 0.729 (n=12) | N/A (n=0) | N/A (n=0) |
| `single_doc` | `new_vector` | 0.667 (n=12) | 1.000 (n=12) | 0.778 (n=12) | N/A (n=0) | N/A (n=0) |
| `multi_doc` | `baseline` | 0.667 (n=3) | 1.000 (n=3) | 0.833 (n=3) | N/A (n=0) | N/A (n=0) |
| `multi_doc` | `new_vector` | 1.000 (n=3) | 1.000 (n=3) | 1.000 (n=3) | N/A (n=0) | N/A (n=0) |
| `unanswerable` | `baseline` | N/A (n=0) | N/A (n=0) | N/A (n=0) | 1.000 (n=4) | N/A (n=0) |
| `unanswerable` | `new_vector` | N/A (n=0) | N/A (n=0) | N/A (n=0) | 1.000 (n=4) | N/A (n=0) |
| `ambiguous` | `baseline` | N/A (n=0) | N/A (n=0) | N/A (n=0) | N/A (n=0) | 0.000 (n=4) |
| `ambiguous` | `new_vector` | N/A (n=0) | N/A (n=0) | N/A (n=0) | N/A (n=0) | 0.250 (n=4) |

## Latency Summary (ms, Dev Split)

| Config | Mean | p50 | p95 | Max | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 2902.6 (n=23) | 983.1 (n=23) | 1466.7 (n=23) | 45606.5 (n=23) | 0 (n=23) |
| `new_vector` | 3216.0 (n=23) | 1184.2 (n=23) | 10438.7 (n=23) | 29105.3 (n=23) | 0 (n=23) |

## Phase 3 Retrieval Ablation (Dev Split)

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | MRR | Ret Mean (ms) | Ret p50 | Ret p95 | Ret Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.600 (n=15) | 0.933 (n=15) | 1.000 (n=15) | 0.856 (n=15) | 0.750 (n=15) | 27.3 (n=23) | 27.5 | 36.3 | 36.6 |
| `new_vector` | 0.733 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.789 (n=15) | 0.822 (n=15) | 36.8 (n=23) | 30.4 | 42.9 | 161.2 |
| `bm25` | 0.867 (n=15) | 0.867 (n=15) | 0.867 (n=15) | 0.833 (n=15) | 0.867 (n=15) | 0.7 (n=23) | 0.5 | 1.6 | 1.8 |
| `hybrid_rrf` | 0.733 (n=15) | 0.867 (n=15) | 0.867 (n=15) | 0.833 (n=15) | 0.800 (n=15) | 17.4 (n=23) | 16.8 | 22.6 | 35.0 |
| `hybrid_rerank` | 0.800 (n=15) | 0.800 (n=15) | 1.000 (n=15) | 0.756 (n=15) | 0.843 (n=15) | 1334.8 (n=23) | 1377.0 | 1717.5 | 1812.8 |

### Notes for Error Analysis (Failed Hit@1 IDs)
- `baseline`: q009, q011, q012, q013, q021, q026
- `new_vector`: q008, q009, q011, q013
- `bm25`: q011, q021
- `hybrid_rrf`: q009, q011, q013, q021
- `hybrid_rerank`: q011, q021, q026

## Abstention & False-Abstention Summary (Dev Split)

*Heuristic abstention (`is_abstention` keyword match) and the agent's own `abstained` flag are separate measures.*

| Config | Abstention on Unanswerable (heuristic) | Abstention on Unanswerable (agent flag) | False Abstention on Answerable (heuristic) | False Abstention on Answerable (agent flag) |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` | 1.000 (n=4) | N/A (n=0) | 0.067 (n=15) | N/A (n=0) |
| `new_vector` | 1.000 (n=4) | N/A (n=0) | 0.200 (n=15) | N/A (n=0) |
| `agentic` | 1.000 (n=4) | 1.000 (n=4) | 0.067 (n=15) | 0.067 (n=15) |
| `agentic_v2` | 1.000 (n=4) | 1.000 (n=4) | 0.133 (n=15) | 0.067 (n=15) |

## Phase 4 / 5 Agentic (Dev Split)

*Note: `agentic_v2` changes (key-term rewrite prompt, keeping first-attempt sources on abstain) were dev-informed and are not a clean held-out comparison on `dev`.*

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@3 | MRR | Abstain (unans, heuristic) | Abstain (unans, agent) | False Abstain (ans, agent) | Clarify (ambig, heuristic) | Mean Attempts | Mean LLM Calls | Total Mean / p50 / p95 / Max (ms) | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `new_vector` | 0.733 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.789 (n=15) | 0.822 (n=15) | 1.000 (n=4) | N/A (n=0) | N/A (n=0) | 0.250 (n=4) | 0.00 | 1.00 | 3216.0 / 1184.2 / 10438.7 / 29105.3 (n=23) | 0 (n=23) |
| `agentic` | 0.733 (n=15) | 0.800 (n=15) | 0.933 (n=15) | 0.744 (n=15) | 0.797 (n=15) | 1.000 (n=4) | 1.000 (n=4) | 0.067 (n=15) | 0.000 (n=4) | 0.74 | 4.22 | 15570.3 / 8798.8 / 49902.9 / 56348.2 (n=23) | 0 (n=23) |
| `agentic_v2` | 0.867 (n=15) | 0.867 (n=15) | 1.000 (n=15) | 0.789 (n=15) | 0.897 (n=15) | 1.000 (n=4) | 1.000 (n=4) | 0.067 (n=15) | 0.000 (n=4) | 0.78 | 4.30 | 14543.5 / 9959.2 / 41216.4 / 49907.9 (n=23) | 0 (n=23) |

## Phase 5 RAGAS (dev, answerable questions)

*Excludes `unanswerable` and `ambiguous` items. Scored with `ResponseRelevancy(strictness=1)` due to Gemini's single-candidate constraint.*

| Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | NaN/Failed | Abstained |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 1.000 (n=15) | 0.654 (n=15) | 0.583 (n=15) | 0.967 (n=15) | 0 err / 0 NaN (n=15) | 1 (n=15) |
| `new_vector` | 0.844 (n=15) | 0.549 (n=15) | 0.663 (n=15) | 0.967 (n=15) | 0 err / 0 NaN (n=15) | 3 (n=15) |
| `agentic_v2` | 0.927 (n=15) | 0.703 (n=15) | 0.684 (n=15) | 0.900 (n=15) | 0 err / 0 NaN (n=15) | 2 (n=15) |

*Abstained = saved agent flag OR existing keyword heuristic, matched by question ID. NaN counts missing/non-finite metric cells, not rows.*

### RAGAS Sensitivity Analysis (Excluding Flagged Abstentions)

The original table includes all scored answerable questions. This secondary analysis excludes flagged refusals; the heuristic can misclassify answers and subsets can differ by configuration.

| Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Rows retained |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 1.000 (n=14) | 0.701 (n=14) | 0.624 (n=14) | 1.000 (n=14) | 14/15 |
| `new_vector` | 0.972 (n=12) | 0.686 (n=12) | 0.646 (n=12) | 1.000 (n=12) | 12/15 |
| `agentic_v2` | 1.000 (n=13) | 0.750 (n=13) | 0.713 (n=13) | 0.962 (n=13) | 13/15 |

## Manual Check
- Manual check not completed yet.

## How to Read This Report
- **(a) Ceiling effect at k=5:** `Hit@5` is saturated on this benchmark; judge differences on `Hit@1`, `MRR`, and `Recall@3` rather than `Hit@5`.
- **(b) Small-sample noise:** With `n=15` evidence-scored dev items, differences of 1 or 2 questions are within noise.
- **(c) Exploratory multi-doc slice:** `multi_doc` has only 3 dev items (5 total across dev + test) and is exploratory only.
- **(d) Heuristic behavioral rates:** Abstention (`unanswerable`, `n=4`) and clarification (`ambiguous`, `n=4`) rates are keyword heuristics on very small samples.
- **(e) Fixed settings & split scope:** Retrieval settings (`pool_size=20`, `rrf_k=60`, `top_k=5`) were fixed in advance without tuning on dev. Only the `dev` split (`n=23`) was evaluated here; the held-out `test` split has not been run.
- **(f) No winner claimed:** Results are dev-only (`n` is small); no conclusion about which configuration is better should be drawn from dev alone.
- **(g) Abstention trade-off:** Abstention on `unanswerable` questions is only meaningful together with false abstention on answerable ones (`single_doc` + `multi_doc`).
- **(h) RAGAS judge caveats:** LLM-judge scores are noisy; target `n = 15` per config (check actual `n` in table); the judge is the same model family as the generator (`gemini-2.5-flash` judging `gemini-2.5-flash`, self-preference risk). Dev split only; held-out test split not run; no conclusion about a best config.
- **(i) RAGAS sensitivity caveat:** Refusals are not ordinary answers. Score means can reflect different refusal rates; the exclusion analysis is descriptive, not a paired comparison. Near-perfect faithfulness may reflect judge leniency or easy questions.