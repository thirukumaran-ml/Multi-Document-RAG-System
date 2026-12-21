"""Mock-only unit tests for self-contained pure helpers in evaluation/ragas_eval.py."""

import json
import math

import pandas as pd

from evaluation.ragas_eval import (
    aggregate_ragas_csv,
    append_results,
    build_samples,
    estimate_llm_calls,
    filter_pending_samples,
    load_completed_ids,
)


def test_build_samples_excludes_unanswerable_and_ambiguous(tmp_path):
    bench = {
        "items": [
            {"id": "q1", "split": "dev", "category": "single_doc", "question": "Q1?", "reference_answer": "A1"},
            {"id": "q2", "split": "dev", "category": "multi_doc", "question": "Q2?", "reference_answer": "A2"},
            {"id": "q3", "split": "dev", "category": "unanswerable", "question": "Q3?", "reference_answer": "N/A"},
            {"id": "q4", "split": "dev", "category": "ambiguous", "question": "Q4?", "reference_answer": "N/A"},
            {"id": "q5", "split": "test", "category": "single_doc", "question": "Q5?", "reference_answer": "A5"},
        ]
    }
    bench_path = tmp_path / "benchmark.json"
    bench_path.write_text(json.dumps(bench), encoding="utf-8")

    rows = [
        {"id": "q1", "answer": "Ans 1", "retrieved_chunks_json": json.dumps(["ctx 1"]), "abstained": False, "agent_abstained": None},
        {"id": "q2", "answer": "Ans 2", "retrieved_chunks_json": json.dumps(["ctx 2"]), "abstained": False, "agent_abstained": True},
        {"id": "q3", "answer": "No info", "retrieved_chunks_json": "[]", "abstained": True, "agent_abstained": True},
        {"id": "q4", "answer": "Unclear", "retrieved_chunks_json": "[]", "abstained": False, "agent_abstained": False},
        {"id": "q5", "answer": "Test ans", "retrieved_chunks_json": "[]", "abstained": False, "agent_abstained": None},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "agentic_v2_dev.csv", index=False)

    samples = build_samples("agentic_v2", results_dir=tmp_path, benchmark_path=bench_path)
    assert [s["id"] for s in samples] == ["q1", "q2"]
    assert samples[0]["retrieved_contexts"] == ["ctx 1"]
    assert samples[0]["abstained"] is False
    assert samples[1]["abstained"] is True


def test_resume_skips_completed_and_retries_errored(tmp_path):
    csv_path = tmp_path / "ragas_baseline.csv"
    append_results(csv_path, [
        {"config": "baseline", "id": "q1", "faithfulness": 0.9, "answer_relevancy": 0.8, "context_precision": 1.0, "context_recall": 1.0, "abstained": False, "error": ""},
        {"config": "baseline", "id": "q2", "faithfulness": float("nan"), "answer_relevancy": float("nan"), "context_precision": float("nan"), "context_recall": float("nan"), "abstained": False, "error": "429 RESOURCE_EXHAUSTED"},
    ])
    done = load_completed_ids(csv_path)
    assert done == {"q1"}

    pending = filter_pending_samples([{"id": "q1"}, {"id": "q2"}, {"id": "q3"}], done)
    assert [s["id"] for s in pending] == ["q2", "q3"]


def test_aggregate_handles_nan_errors_and_counts(tmp_path):
    csv_path = tmp_path / "ragas_new_vector.csv"
    append_results(csv_path, [
        {"config": "new_vector", "id": "q1", "faithfulness": 1.0, "answer_relevancy": 0.5, "context_precision": 1.0, "context_recall": 0.8, "abstained": False, "error": ""},
        {"config": "new_vector", "id": "q2", "faithfulness": 0.5, "answer_relevancy": float("nan"), "context_precision": 0.5, "context_recall": 0.6, "abstained": True, "error": "parse error"},
    ])
    agg = aggregate_ragas_csv(csv_path)
    assert agg["faithfulness"]["mean"] == 0.75
    assert agg["faithfulness"]["n"] == 2
    assert agg["answer_relevancy"]["mean"] == 0.5
    assert agg["answer_relevancy"]["n"] == 1
    assert agg["_meta"] == {"rows": 2, "errors": 1, "abstained": 1}


def test_estimate_llm_calls():
    assert estimate_llm_calls(45) == 270
    assert estimate_llm_calls(0) == 0
    assert not math.isnan(estimate_llm_calls(5))
