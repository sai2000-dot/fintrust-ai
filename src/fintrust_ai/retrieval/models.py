
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Evidence:

    """A piece of financial evidence from a source document."""

    evidence_id: str
    document_id: str
    source_type: Literal["text", "table"]
    content: str
    source_index: int
    row_label: str | None = None
    raw_cells: tuple[str, ...] = ()

    def __post_init__(self) -> None:

        if not self.evidence_id.strip():
            raise ValueError("Evidence ID cannot be empty.")

        if not self.document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        if self.source_type not in {"text", "table"}:
            raise ValueError("Invalid evidence source type.")

        if not self.content.strip():
            raise ValueError("Evidence content cannot be empty.")

        if (
            isinstance(self.source_index, bool)
            or not isinstance(self.source_index, int)
            or self.source_index < 0
        ):
            raise ValueError(
                "Source index must be a non-negative integer."
            )

        if self.source_type == "table":

            if not self.row_label or not self.row_label.strip():
                raise ValueError(
                    "Table evidence requires a row label."
                )

            if len(self.raw_cells) < 2:
                raise ValueError(
                    "Table evidence requires a row label "
                    "and at least one value."
                )

            if self.raw_cells[0] != self.row_label:
                raise ValueError(
                    "Row label must match the first raw cell."
                )

        if self.source_type == "text":

            if self.row_label is not None or self.raw_cells:
                raise ValueError(
                    "Text evidence cannot contain table metadata."
                )
