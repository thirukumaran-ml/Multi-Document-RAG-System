"""Unit tests for evaluation.metrics pure functions."""

import pytest

from evaluation.metrics import (
    evaluate_question,
    hit_at_k,
    is_abstention,
    is_clarification,
    is_snippet_hit,
    recall_at_k,
    reciprocal_rank,
)


def test_no_hits():
    gold = ["supervised learning uses labeled data"]
    retrieved = ["unrelated chunk one", "unrelated chunk two"]
    assert hit_at_k(gold, retrieved, 1) == 0.0
    assert hit_at_k(gold, retrieved, 5) == 0.0
    assert recall_at_k(gold, retrieved, 5) == 0.0
    assert reciprocal_rank(gold, retrieved) == 0.0


def test_one_hit_at_rank_2():
    gold = ["reinforcement learning maximizes cumulative reward"]
    retrieved = [
        "unsupervised clustering finds hidden structure",
        "In practice, Reinforcement Learning maximizes cumulative reward over episodes.",
    ]
    assert hit_at_k(gold, retrieved, 1) == 0.0
    assert hit_at_k(gold, retrieved, 3) == 1.0
    assert recall_at_k(gold, retrieved, 3) == 1.0
    assert reciprocal_rank(gold, retrieved) == pytest.approx(0.5)


def test_multiple_snippets_partial_and_full_recall():
    gold = [
        "alpha beta gamma delta epsilon",
        "zeta eta theta iota kappa",
    ]
    retrieved = [
        "context containing alpha beta gamma delta epsilon here",
        "irrelevant chunk",
        "context containing zeta eta theta iota kappa here",
    ]
    assert recall_at_k(gold, retrieved, 1) == pytest.approx(0.5)
    assert recall_at_k(gold, retrieved, 3) == pytest.approx(1.0)
    assert hit_at_k(gold, retrieved, 1) == 1.0
    assert reciprocal_rank(gold, retrieved) == pytest.approx(1.0)


def test_k_larger_than_retrieved_list():
    gold = ["neural networks learn representations"]
    retrieved = ["neural networks learn representations from data"]
    assert hit_at_k(gold, retrieved, 5) == 1.0
    assert recall_at_k(gold, retrieved, 10) == 1.0


def test_token_overlap_threshold():
    snippet = "one two three four five"
    # 4 of 5 tokens present -> 0.8 overlap
    chunk_4_of_5 = "one two three four"
    # 3 of 5 tokens present -> 0.6 overlap
    chunk_3_of_5 = "one two three"

    assert is_snippet_hit(snippet, chunk_4_of_5, overlap_threshold=0.8) is True
    assert is_snippet_hit(snippet, chunk_3_of_5, overlap_threshold=0.8) is False
    assert is_snippet_hit(snippet, chunk_3_of_5, overlap_threshold=0.6) is True


def test_unanswerable_skips_retrieval_and_checks_abstention():
    assert is_abstention("I could not find the answer in the provided document.") is True
    assert is_abstention("I could not find enough information in the uploaded documents to answer this question.") is True
    assert is_abstention("The answer is 42.") is False
    assert is_abstention("Supervised learning uses labeled input-output pairs.") is False

    res_abstain = evaluate_question(
        category="unanswerable",
        gold_snippets=[],
        retrieved_chunks=["some chunk"],
        answer="I could not find the answer in the provided document.",
    )
    assert res_abstain["hit_1"] is None
    assert res_abstain["mrr"] is None
    assert res_abstain["abstained"] is True

    res_hallucinate = evaluate_question(
        category="unanswerable",
        gold_snippets=[],
        retrieved_chunks=["some chunk"],
        answer="The capital of Mars is New Ares.",
    )
    assert res_hallucinate["abstained"] is False
    assert res_hallucinate["clarification_requested"] is None


def test_ambiguous_skips_empty_evidence_and_checks_clarification():
    assert is_clarification("Could you clarify which learning model you are referring to?") is True
    assert is_clarification("Supervised learning uses labeled training data.") is False

    res_clarify = evaluate_question(
        category="ambiguous",
        gold_snippets=[],
        retrieved_chunks=["some chunk"],
        answer="Could you please specify which algorithm you mean?",
    )
    assert res_clarify["hit_1"] is None
    assert res_clarify["recall_5"] is None
    assert res_clarify["mrr"] is None
    assert res_clarify["abstained"] is None
    assert res_clarify["clarification_requested"] is True

    res_with_evidence = evaluate_question(
        category="ambiguous",
        gold_snippets=["supervised learning uses labeled data"],
        retrieved_chunks=["supervised learning uses labeled data"],
        answer="Supervised learning uses labeled data.",
    )
    assert res_with_evidence["hit_1"] == 1.0
    assert res_with_evidence["mrr"] == 1.0
    assert res_with_evidence["clarification_requested"] is False
