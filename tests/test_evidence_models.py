
from dataclasses import FrozenInstanceError

import pytest

from fintrust_ai.retrieval.models import Evidence


def make_text_evidence(**overrides):

    data = {
        "evidence_id": "report:text_0",
        "document_id": "report",
        "source_type": "text",
        "content": "Revenue increased to $150 million.",
        "source_index": 0,
    }

    data.update(overrides)

    return Evidence(**data)


def make_table_evidence(**overrides):

    data = {
        "evidence_id": "report:table_1",
        "document_id": "report",
        "source_type": "table",
        "content": "Revenue was 100 in 2023 and 150 in 2024.",
        "source_index": 1,
        "row_label": "revenue",
        "raw_cells": ("revenue", "100", "150"),
    }

    data.update(overrides)

    return Evidence(**data)


def test_valid_text_evidence():

    evidence = make_text_evidence()

    assert evidence.source_type == "text"
    assert evidence.source_index == 0
    assert evidence.row_label is None
    assert evidence.raw_cells == ()


def test_valid_table_evidence():

    evidence = make_table_evidence()

    assert evidence.source_type == "table"
    assert evidence.row_label == "revenue"
    assert evidence.raw_cells == ("revenue", "100", "150")


@pytest.mark.parametrize(
    "field, value, error_message",
    [
        ("evidence_id", "", "Evidence ID cannot be empty"),
        ("evidence_id", "   ", "Evidence ID cannot be empty"),
        ("document_id", "", "Document ID cannot be empty"),
        ("content", "", "Evidence content cannot be empty"),
        ("content", "   ", "Evidence content cannot be empty"),
        ("source_type", "image", "Invalid evidence source type"),
        ("source_index", -1, "Source index must be"),
        ("source_index", True, "Source index must be"),
        ("source_index", 1.5, "Source index must be"),
    ],
)
def test_invalid_common_fields(field, value, error_message):

    with pytest.raises(ValueError, match=error_message):

        make_text_evidence(**{field: value})


@pytest.mark.parametrize(
    "overrides, error_message",
    [
        (
            {"row_label": None},
            "Table evidence requires a row label",
        ),
        (
            {"row_label": ""},
            "Table evidence requires a row label",
        ),
        (
            {"raw_cells": ()},
            "Table evidence requires a row label and at least one value",
        ),
        (
            {"raw_cells": ("revenue",)},
            "Table evidence requires a row label and at least one value",
        ),
        (
            {"row_label": "expenses"},
            "Row label must match the first raw cell",
        ),
    ],
)
def test_invalid_table_evidence(overrides, error_message):

    with pytest.raises(ValueError, match=error_message):

        make_table_evidence(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"row_label": "revenue"},
        {"raw_cells": ("revenue", "150")},
    ],
)
def test_text_evidence_rejects_table_metadata(overrides):

    with pytest.raises(
        ValueError,
        match="Text evidence cannot contain table metadata",
    ):

        make_text_evidence(**overrides)


def test_evidence_is_frozen():

    evidence = make_text_evidence()

    with pytest.raises(FrozenInstanceError):

        evidence.content = "Modified financial information"
