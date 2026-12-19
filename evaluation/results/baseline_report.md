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

## Manual Check
- Manual check not completed yet.

## How to Read This Report
- **(a) Ceiling effect at k=5:** `Hit@5` (1.000) and `Recall@5` (0.967) are saturated for both configs on this benchmark, so differences at `k=5` are uninformative.
- **(b) Small-sample noise:** Differences of 1 or 2 questions out of `n=15` retrieval-scored dev items are within noise.
- **(c) Exploratory multi-doc slice:** `multi_doc` has only 3 dev items (5 total across dev + test) and is exploratory only.
- **(d) Heuristic behavioral rates:** Abstention (`unanswerable`, `n=4`) and clarification (`ambiguous`, `n=4`) rates are keyword heuristics on very small samples.
- **(e) Split scope:** Only the `dev` split (`n=23`) was evaluated here; the held-out `test` split has not been run.
- **(f) No winner claimed:** No conclusion about which configuration is better should be drawn from this report.