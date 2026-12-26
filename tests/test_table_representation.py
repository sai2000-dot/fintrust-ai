import pytest

from fintrust_ai.retrieval.extractor import (
    extract_record_evidence,
)
from fintrust_ai.retrieval.table_representation import (
    is_numeric_cell,
    is_year,
    has_header_context,
    linearize_table_row_v2,
    extract_record_evidence_v2,
)


@pytest.mark.parametrize(
    "value",
    [
        "100",
        "$ 3711",
        "-17.1",
        "23.6%",
        "1,250",
        "( 134 )",
        "-134 ( 134 )",
        "23.6% ( 23.6 % )",
    ],
)
def test_numeric_cells(value):
    assert is_numeric_cell(value)


@pytest.mark.parametrize(
    "value",
    [
        "revenue",
        "december 31 2010",
        "in millions",
        "average price per gallon",
    ],
)
def test_non_numeric_cells(value):
    assert not is_numeric_cell(value)


@pytest.mark.parametrize(
    "value",
    ["1999", "2024", "2100"],
)
def test_valid_years(value):
    assert is_year(value)


@pytest.mark.parametrize(
    "value",
    ["100", "1800", "2200", "revenue"],
)
def test_invalid_years(value):
    assert not is_year(value)


def test_unlabeled_header():
    assert has_header_context(
        ["", "2024", "2023"]
    )


def test_labeled_header():
    assert has_header_context(
        ["year", "revenue", "expenses"]
    )


def test_year_headers():
    assert has_header_context(
        ["metric", "2024", "2023"]
    )


def test_numeric_data_row():
    assert not has_header_context(
        ["cash", "$ 3711"]
    )


def test_empty_header():
    assert not has_header_context([])


def test_single_cell_header():
    assert not has_header_context(["revenue"])


def test_preserve_reporting_units():
    table = [
        ["in millions", "2024", "2023"],
        ["revenue", "150", "120"],
    ]

    content = linearize_table_row_v2(table, 1)

    assert "Context: in millions." in content
    assert "revenue; 2024: 150." in content
    assert "revenue; 2023: 120." in content


def test_avoid_numeric_header():
    table = [
        ["opening balance", "$ 3711"],
        ["increase", "412"],
    ]

    content = linearize_table_row_v2(table, 1)

    assert "column 1: 412." in content
    assert "3711" not in content


def test_first_row_preservation():
    table = [
        ["cash", "$ 6406"],
        ["revenue", "150"],
    ]

    content = linearize_table_row_v2(table, 0)

    assert "cash" in content
    assert "$ 6406" in content


def test_missing_column_header():
    table = [
        ["metric", ""],
        ["revenue", "150"],
    ]

    content = linearize_table_row_v2(table, 1)

    assert "column 1: 150." in content


def test_metadata_preservation():
    record = {
        "filename": "demo.pdf",
        "pre_text": ["Revenue increased."],
        "post_text": [],
        "table": [
            ["metric", "2024", "2023"],
            ["revenue", "150", "120"],
        ],
    }

    original = extract_record_evidence(record)
    improved = extract_record_evidence_v2(record)

    assert len(original) == len(improved)

    for old, new in zip(original, improved):
        assert old.evidence_id == new.evidence_id
        assert old.document_id == new.document_id
        assert old.source_index == new.source_index
        assert old.source_type == new.source_type
        assert old.row_label == new.row_label
        assert old.raw_cells == new.raw_cells

        if old.source_type == "text":
            assert old == new


def test_empty_table():
    record = {
        "filename": "demo.pdf",
        "pre_text": ["Revenue increased."],
        "post_text": [],
        "table": [],
    }

    assert (
        extract_record_evidence(record)
        == extract_record_evidence_v2(record)
    )


def test_original_representation_unchanged():
    record = {
        "filename": "demo.pdf",
        "pre_text": [],
        "post_text": [],
        "table": [
            ["metric", "2024"],
            ["revenue", "150"],
        ],
    }

    original = extract_record_evidence(record)

    improved = extract_record_evidence_v2(record)

    assert original == extract_record_evidence(record)
    assert original[-1].content != improved[-1].content
