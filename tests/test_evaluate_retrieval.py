import json
from pathlib import Path

import pytest

from evaluate_retrieval import (
    calculate_metrics,
    find_unknown_chunk_ids,
    load_questions,
    reciprocal_rank_fusion,
)


QUESTIONS_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "retrieval_questions.json"
)


def test_metrics_for_relevant_chunk_at_rank_two():
    metrics = calculate_metrics(["x", "a", "y"], {"a", "b"})

    assert metrics["hit"] == 1.0
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["reciprocal_rank"] == pytest.approx(0.5)


def test_metrics_when_nothing_relevant_is_retrieved():
    metrics = calculate_metrics(["x", "y"], {"a"})

    assert metrics == {"hit": 0.0, "recall": 0.0, "reciprocal_rank": 0.0}


def test_rrf_prefers_items_ranked_by_both_methods():
    assert reciprocal_rank_fusion([1, 2, 3], [4, 2, 5])[0] == 2


def test_load_questions_keeps_only_verified_answerable_labelled(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps(
            [
                {"question": "kept", "status": "verified",
                 "relevant_chunk_ids": ["a"]},
                {"question": "draft", "status": "draft",
                 "relevant_chunk_ids": ["a"]},
                {"question": "unanswerable", "status": "verified",
                 "answerable": False, "relevant_chunk_ids": []},
                {"question": "unlabelled", "status": "verified",
                 "relevant_chunk_ids": []},
            ]
        ),
        encoding="utf-8",
    )

    assert [q["question"] for q in load_questions(path)] == ["kept"]


def test_find_unknown_chunk_ids_reports_placeholders():
    questions = [
        {"id": "q1", "question": "?", "relevant_chunk_ids": ["a", "todo"]},
        {"id": "q2", "question": "?", "relevant_chunk_ids": ["b"]},
    ]
    metadata = [{"chunk_id": "a"}, {"chunk_id": "b"}]

    assert find_unknown_chunk_ids(questions, metadata) == {"q1": ["todo"]}


def test_evaluation_set_is_well_formed():
    """Guard against placeholder or malformed labels in the committed set."""

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    ids = [question["id"] for question in questions]

    assert len(ids) == len(set(ids)), "Question IDs must be unique."

    for question in questions:
        chunk_ids = question["relevant_chunk_ids"]

        if question.get("answerable", True):
            assert chunk_ids, f"{question['id']} has no relevance labels."
        else:
            assert not chunk_ids, f"{question['id']} is unanswerable."

        for chunk_id in chunk_ids:
            assert chunk_id.startswith("alphabet_2025_annual_report-chunk-"), (
                f"{question['id']} has a placeholder label: {chunk_id}"
            )
