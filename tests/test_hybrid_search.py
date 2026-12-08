import json

import pytest

from hybrid_search import (
    RRF_K,
    load_metadata,
    reciprocal_rank_fusion,
    retrieve_sparse,
    tokenize,
)


def make_metadata(texts: list[str]) -> list[dict]:
    return [
        {
            "chunk_id": f"doc-chunk-{index:04d}",
            "embedding_text": text,
            "text": text,
        }
        for index, text in enumerate(texts)
    ]


def test_tokenize_keeps_financial_numbers_and_hyphenated_words():
    tokens = tokenize("Revenue was $402,836 million, up 15% year-over-year.")

    assert "$402,836" in tokens
    assert "15%" in tokens
    assert "year-over-year" in tokens
    assert "revenue" in tokens


def test_tokenize_lowercases_and_ignores_punctuation():
    assert tokenize("Cash, Cash Equivalents!") == [
        "cash",
        "cash",
        "equivalents",
    ]


def test_retrieve_sparse_ranks_exact_term_match_first():
    metadata = make_metadata(
        [
            "Google Cloud revenues increased.",
            "Total operating expenses were $111,262 million.",
            "Risks related to artificial intelligence.",
        ]
    )

    results = retrieve_sparse(
        query="operating expenses",
        metadata=metadata,
        candidate_count=2,
    )

    assert len(results) == 2
    assert results[0][0] == 1


def test_retrieve_sparse_rejects_query_without_tokens():
    with pytest.raises(ValueError):
        retrieve_sparse("?!", make_metadata(["text"]), 1)


def test_rrf_rewards_documents_found_by_both_methods():
    metadata = make_metadata(["a", "b", "c", "d"])

    dense = [(0, 0.9), (1, 0.8), (2, 0.7)]
    sparse = [(3, 12.0), (1, 10.0), (2, 4.0)]

    results = reciprocal_rank_fusion(dense, sparse, metadata, top_k=4)

    assert results[0]["position"] == 1
    assert results[0]["dense_rank"] == 2
    assert results[0]["sparse_rank"] == 2
    assert results[0]["rrf_score"] == pytest.approx(2 / (RRF_K + 2))


def test_rrf_records_missing_ranks_and_truncates():
    metadata = make_metadata(["a", "b", "c"])

    results = reciprocal_rank_fusion(
        [(0, 0.9)],
        [(2, 5.0)],
        metadata,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["chunk"] is metadata[results[0]["position"]]

    only_dense_or_sparse = (
        results[0]["dense_rank"] is None
        or results[0]["sparse_rank"] is None
    )
    assert only_dense_or_sparse


def test_load_metadata_preserves_order_and_skips_blank_lines(tmp_path):
    path = tmp_path / "metadata.jsonl"
    path.write_text(
        json.dumps({"chunk_id": "a"}) + "\n\n" + json.dumps({"chunk_id": "b"}),
        encoding="utf-8",
    )

    assert [record["chunk_id"] for record in load_metadata(path)] == [
        "a",
        "b",
    ]


def test_load_metadata_reports_bad_line(tmp_path):
    path = tmp_path / "metadata.jsonl"
    path.write_text('{"chunk_id": "a"}\nnot json\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        load_metadata(path)
