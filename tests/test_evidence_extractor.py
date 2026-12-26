import pytest

from fintrust_ai.retrieval.extractor import (
    is_meaningful_text,
    extract_text_evidence,
    linearize_table_row,
    extract_table_evidence,
    extract_record_evidence,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Revenue increased.", True),
        ("$150", True),
        ("2024", True),
        ("N/A", True),
        (".", False),
        ("...", False),
        ("", False),
        ("   ", False),
        ("$%", False),
    ],
)
def test_meaningful_text(text, expected):
    assert is_meaningful_text(text) is expected


def test_extract_text_evidence():
    evidence = extract_text_evidence(
        document_id="report",
        pre_text=["Revenue increased.", "Expenses decreased."],
        post_text=["Profit improved."],
    )

    assert len(evidence) == 3

    assert evidence[0].evidence_id == "report:text_0"
    assert evidence[1].evidence_id == "report:text_1"
    assert evidence[2].evidence_id == "report:text_2"

    assert evidence[2].content == "Profit improved."


def test_text_filtering_preserves_indices():
    evidence = extract_text_evidence(
        document_id="report",
        pre_text=["Revenue increased.", "."],
        post_text=["...", "Profit improved."],
    )

    assert len(evidence) == 2

    assert evidence[0].source_index == 0
    assert evidence[1].source_index == 3

    assert evidence[1].evidence_id == "report:text_3"


def test_empty_text_sources():
    evidence = extract_text_evidence(
        document_id="report",
        pre_text=[],
        post_text=[],
    )

    assert evidence == []


def test_text_content_is_stripped():
    evidence = extract_text_evidence(
        document_id="report",
        pre_text=["  Revenue increased.  "],
        post_text=[],
    )

    assert evidence[0].content == "Revenue increased."


def test_linearize_table_row():
    result = linearize_table_row(
        headers=["metric", "2023", "2024"],
        row=["revenue", "$100", "$150"],
    )

    assert result == "revenue; 2023: $100; 2024: $150"


def test_linearize_missing_header():
    result = linearize_table_row(
        headers=["metric", ""],
        row=["revenue", "$150"],
    )

    assert result == "revenue; column 1: $150"


def test_linearize_extra_column():
    result = linearize_table_row(
        headers=["metric", "2023"],
        row=["revenue", "$100", "$150"],
    )

    assert result == (
        "revenue; 2023: $100; column 2: $150"
    )


def test_extract_table_evidence():
    table = [
        ["metric", "2023", "2024"],
        ["revenue", "100", "150"],
        ["expenses", "60", "90"],
    ]

    evidence = extract_table_evidence("report", table)

    assert len(evidence) == 3

    assert evidence[0].evidence_id == "report:table_0"
    assert evidence[1].evidence_id == "report:table_1"
    assert evidence[2].evidence_id == "report:table_2"

    assert evidence[1].row_label == "revenue"
    assert evidence[1].source_type == "table"


def test_table_preserves_raw_cells():
    table = [
        ["metric", "2023", "2024"],
        ["revenue", "$ 100", "$ -150 ( 150 )"],
    ]

    evidence = extract_table_evidence("report", table)

    assert evidence[1].raw_cells == (
        "revenue",
        "$ 100",
        "$ -150 ( 150 )",
    )


def test_table_skips_invalid_rows():
    table = [
        ["metric", "2024"],
        [],
        ["revenue"],
        ["", "150"],
        [".", "100"],
        ["expenses", "90"],
    ]

    evidence = extract_table_evidence("report", table)

    assert len(evidence) == 2

    assert evidence[0].source_index == 0
    assert evidence[1].source_index == 5

    assert evidence[1].evidence_id == "report:table_5"


def test_empty_table():
    assert extract_table_evidence("report", []) == []


def test_header_only_table():
    table = [["metric", "2024"]]

    evidence = extract_table_evidence("report", table)

    assert len(evidence) == 1
    assert evidence[0].evidence_id == "report:table_0"
    assert evidence[0].content == "metric; 2024"


def test_duplicate_row_labels_preserve_identity():
    table = [
        ["metric", "2024"],
        ["revenue", "100"],
        ["revenue", "150"],
    ]

    evidence = extract_table_evidence("report", table)

    assert len(evidence) == 3

    assert evidence[1].row_label == evidence[2].row_label
    assert evidence[1].evidence_id != evidence[2].evidence_id


def test_extract_complete_record():
    record = {
        "filename": "report",
        "pre_text": ["Revenue increased."],
        "post_text": ["Profit improved."],
        "table": [
            ["metric", "2024"],
            ["revenue", "150"],
        ],
    }

    evidence = extract_record_evidence(record)

    assert len(evidence) == 4

    assert [item.source_type for item in evidence] == [
        "text",
        "text",
        "table",
        "table",
    ]


def test_extractor_does_not_use_reference_annotations():
    record = {
        "filename": "report",
        "pre_text": ["Revenue increased."],
        "post_text": [],
        "table": [
            ["metric", "2024"],
            ["revenue", "150"],
        ],
    }

    original_evidence = extract_record_evidence(record)

    record["qa"] = {
        "answer": "SECRET_ANSWER",
        "exe_ans": 999999,
        "program": "SECRET_PROGRAM",
        "gold_inds": {
            "text_0": "SECRET_REFERENCE"
        },
        "model_input": "SECRET_MODEL_INPUT",
    }

    updated_evidence = extract_record_evidence(record)

    assert original_evidence == updated_evidence


# Regression tests for first-row evidence preservation


def test_first_row_financial_data_is_preserved():
    table = [
        ["cash", "$ 6406"],
        ["stock", "$ 2000"],
    ]

    evidence = extract_table_evidence("report", table)

    assert evidence[0].evidence_id == "report:table_0"
    assert evidence[0].content == "cash; $ 6406"
    assert evidence[0].raw_cells == ("cash", "$ 6406")


def test_first_row_complex_financial_data():
    table = [
        [
            "( millions ) performance coatings",
            "net sales 2008 $ 4716",
            "2007 $ 3811",
            "segment income 2008 $ 582",
            "2007 $ 563",
        ],
    ]

    evidence = extract_table_evidence("report", table)

    assert len(evidence) == 1
    assert evidence[0].source_index == 0
    assert "4716" in evidence[0].content
    assert "3811" in evidence[0].content
    assert "582" in evidence[0].content
    assert "563" in evidence[0].content


def test_unlabeled_first_row_is_not_standalone_evidence():
    table = [
        ["", "2023", "2024"],
        ["revenue", "100", "150"],
    ]

    evidence = extract_table_evidence("report", table)

    assert len(evidence) == 1
    assert evidence[0].source_index == 1
    assert evidence[0].content == (
        "revenue; 2023: 100; 2024: 150"
    )


def test_first_row_balance_is_preserved():
    table = [
        ["balance at december 31 2010", "$ 3711"],
    ]

    evidence = extract_table_evidence("report", table)

    assert len(evidence) == 1
    assert evidence[0].evidence_id == "report:table_0"
    assert evidence[0].content == (
        "balance at december 31 2010; $ 3711"
    )
