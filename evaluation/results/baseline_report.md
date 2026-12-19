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

| Config | Mean | p50 | p95 | Errors |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` | 2902.6 | 983.1 | 1466.7 | 0 (n=23) |
| `new_vector` | 3216.0 | 1184.2 | 10438.7 | 0 (n=23) |

## Methodological Notes
- **Heuristics:** Both *Abstention rate* (`unanswerable`) and *Clarification rate* (`ambiguous`) are measured via keyword heuristics in `evaluation/metrics.py` and should be interpreted alongside manual review.
- **Sample Size & Noise:** `multi_doc` has only 5 items across the entire benchmark (3 dev, 2 test), so its results are exploratory. The held-out `test` split has only 8 retrieval-scored items (`single_doc` + `multi_doc`) and must **not** be used for tuning.
- **Scope:** Numbers are reported as observed without claiming superiority of either configuration.