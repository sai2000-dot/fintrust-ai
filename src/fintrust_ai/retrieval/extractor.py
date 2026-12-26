from typing import Any

from fintrust_ai.retrieval.models import Evidence


def is_meaningful_text(text: str) -> bool:
    return any(character.isalnum() for character in text)


def extract_text_evidence(
    document_id: str,
    pre_text: list[str],
    post_text: list[str],
) -> list[Evidence]:

    evidence_items = []

    for index, paragraph in enumerate(pre_text + post_text):

        if not is_meaningful_text(paragraph):
            continue

        evidence_items.append(
            Evidence(
                evidence_id=f"{document_id}:text_{index}",
                document_id=document_id,
                source_type="text",
                content=paragraph.strip(),
                source_index=index,
            )
        )

    return evidence_items


def linearize_table_row(
    headers: list[str],
    row: list[str],
) -> str:

    parts = [row[0].strip()]

    for column_index, value in enumerate(row[1:], start=1):

        if column_index < len(headers):
            header = headers[column_index].strip()
        else:
            header = ""

        if not header:
            header = f"column {column_index}"

        parts.append(f"{header}: {value.strip()}")

    return "; ".join(parts)


def extract_table_evidence(
    document_id: str,
    table: list[list[str]],
) -> list[Evidence]:

    if not table:
        return []

    headers = table[0]
    evidence_items = []

    for index, row in enumerate(table):

        if len(row) < 2:
            continue

        row_label = row[0]

        if not is_meaningful_text(row_label):
            continue

        if index == 0:
            content = "; ".join(
                cell.strip()
                for cell in row
                if cell.strip()
            )
        else:
            content = linearize_table_row(headers, row)

        evidence_items.append(
            Evidence(
                evidence_id=f"{document_id}:table_{index}",
                document_id=document_id,
                source_type="table",
                content=content,
                source_index=index,
                row_label=row_label,
                raw_cells=tuple(row),
            )
        )

    return evidence_items


def extract_record_evidence(
    record: dict[str, Any],
) -> list[Evidence]:

    document_id = record["filename"]

    text_evidence = extract_text_evidence(
        document_id=document_id,
        pre_text=record["pre_text"],
        post_text=record["post_text"],
    )

    table_evidence = extract_table_evidence(
        document_id=document_id,
        table=record["table"],
    )

    return text_evidence + table_evidence
