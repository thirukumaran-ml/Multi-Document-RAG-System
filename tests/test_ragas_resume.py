from evaluation.ragas_eval import load_completed_ids


def test_all_blank_row_is_retried(tmp_path):
    path = tmp_path / "ragas.csv"
    path.write_text(
        "id,faithfulness,answer_relevancy,context_precision,context_recall,error\n"
        "q1,1.0,0.5,0.5,1.0,\n"
        "q2,,,,,\n",
        encoding="utf-8",
    )
    assert load_completed_ids(path) == {"q1"}
