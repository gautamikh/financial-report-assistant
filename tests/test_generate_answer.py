import pytest

from generate_answer import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    format_context,
    validate_answer,
)


RESULTS = [
    {
        "chunk": {
            "chunk_id": "report-chunk-0001",
            "page_numbers": [38, 39],
            "headings": ["Executive Overview"],
            "text": "  Operating expenses were $111.3 billion.  ",
        }
    },
    {
        "chunk": {
            "chunk_id": "report-chunk-0002",
            "page_numbers": [],
            "headings": [],
            "text": "Revenues were $402.8 billion.",
        }
    },
]


def test_format_context_labels_sources_in_order():
    context, citations = format_context(RESULTS)

    assert [citation["label"] for citation in citations] == ["S1", "S2"]
    assert citations[0] == {
        "label": "S1",
        "chunk_id": "report-chunk-0001",
        "pages": "38, 39",
        "section": "Executive Overview",
    }
    assert "[S1]\nChunk ID: report-chunk-0001" in context
    assert "Passage:\nOperating expenses were $111.3 billion." in context


def test_format_context_uses_fallbacks_for_missing_metadata():
    _, citations = format_context(RESULTS)

    assert citations[1]["pages"] == "unknown"
    assert citations[1]["section"] == "Unlabelled section"


def test_validate_answer_accepts_valid_citations():
    _, citations = format_context(RESULTS)

    validate_answer(
        "Operating expenses were $111.3 billion [S1].",
        citations,
    )


def test_validate_answer_rejects_unknown_citation():
    _, citations = format_context(RESULTS)

    with pytest.raises(ValueError, match="S3"):
        validate_answer("Revenue grew [S1][S3].", citations)


def test_validate_answer_rejects_uncited_claim():
    _, citations = format_context(RESULTS)

    with pytest.raises(ValueError, match="no source citations"):
        validate_answer("Revenue was $402.8 billion.", citations)


def test_validate_answer_allows_refusal_without_citations():
    _, citations = format_context(RESULTS)

    validate_answer(INSUFFICIENT_EVIDENCE_MESSAGE, citations)
