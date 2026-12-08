from types import SimpleNamespace

from chunk_document import extract_document_references, extract_page_numbers


def make_chunk(*items: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(meta=SimpleNamespace(doc_items=list(items)))


def page(number: int) -> SimpleNamespace:
    return SimpleNamespace(page_no=number)


def test_extract_page_numbers_is_sorted_and_unique():
    chunk = make_chunk(
        SimpleNamespace(prov=[page(39), page(38)]),
        SimpleNamespace(prov=[page(38)]),
        SimpleNamespace(prov=None),
    )

    assert extract_page_numbers(chunk) == [38, 39]


def test_extract_document_references_skips_items_without_ref():
    chunk = make_chunk(
        SimpleNamespace(self_ref="#/texts/1"),
        SimpleNamespace(),
        SimpleNamespace(self_ref="#/tables/0"),
    )

    assert extract_document_references(chunk) == ["#/texts/1", "#/tables/0"]
