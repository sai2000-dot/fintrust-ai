import re
from dataclasses import replace
from typing import Any

from fintrust_ai.retrieval.extractor import (
    extract_record_evidence,
)
from fintrust_ai.retrieval.models import Evidence


NUMERIC_CELL = re.compile(
    r"[+-]?\d+(?:\.\d+)?%?"
)


def is_numeric_cell(value: str) -> bool:
    """Detect cells containing primarily numeric data."""

    cleaned = value.strip()

    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.replace(",", "")
    cleaned = re.sub(r"\s+", "", cleaned)

    if NUMERIC_CELL.fullmatch(cleaned):
        return True

    if re.fullmatch(
        r"[+-]?\d+(?:\.\d+)?%?"
        r"\(\d+(?:\.\d+)?%?\)",
        cleaned,
    ):
        return True

    if re.fullmatch(
        r"\(\d+(?:\.\d+)?%?\)",
        cleaned,
    ):
        return True

    return False


def is_year(value: str) -> bool:
    """Detect a standalone four-digit year."""

    value = value.strip()

    return (
        len(value) == 4
        and value.isascii()
        and value.isdigit()
        and 1900 <= int(value) <= 2100
    )


def has_header_context(first_row: list[str]) -> bool:
    """Identify likely column headers conservatively."""

    if len(first_row) < 2:
        return False

    if not first_row[0].strip():
        return True

    values = [
        cell.strip()
        for cell in first_row[1:]
        if cell.strip()
    ]

    if not values:
        return False

    if all(is_year(value) for value in values):
        return True

    if any(is_numeric_cell(value) for value in values):
        return False

    return True


def linearize_table_row_v2(
    table: list[list[str]],
    row_index: int,
) -> str:
    """Represent a table row with explicit cell context."""

    row = table[row_index]

    if not row:
        return ""

    label = row[0].strip()

    first_row = table[0]

    has_headers = has_header_context(first_row)

    parts = ["Financial table."]

    # Preserve the first row without assigning
    # potentially incorrect column relationships.

    if row_index == 0:
        content = "; ".join(
            cell.strip()
            for cell in row
            if cell.strip()
        )

        return f"Financial table. {content}"

    # Preserve available table-level context.

    if has_headers and first_row[0].strip():
        context = first_row[0].strip()

        parts.append(f"Context: {context}.")

    # Explicitly associate each cell with its row.

    for column_index, value in enumerate(
        row[1:],
        start=1,
    ):

        value = value.strip()

        if not value:
            continue

        header = ""

        if has_headers and column_index < len(first_row):
            header = first_row[column_index].strip()

        if not header:
            header = f"column {column_index}"

        parts.append(
            f"{label}; {header}: {value}."
        )

    if len(parts) == 1:
        parts.append(label)

    return " ".join(parts)


def extract_record_evidence_v2(
    record: dict[str, Any],
) -> list[Evidence]:
    """Improve table content while preserving evidence IDs."""

    original_evidence = extract_record_evidence(record)

    table = record["table"]

    improved_evidence = []

    for evidence in original_evidence:

        if evidence.source_type == "text":
            improved_evidence.append(evidence)
            continue

        content = linearize_table_row_v2(
            table=table,
            row_index=evidence.source_index,
        )

        improved_evidence.append(
            replace(
                evidence,
                content=content,
            )
        )

    return improved_evidence
