
import re
from decimal import Decimal, localcontext

from fintrust_ai.reasoning.normalizer import normalize_number


TABLE_OPERATIONS = {
    "table_sum",
    "table_average",
    "table_max",
    "table_min",
}


def normalize_table_cell(value: str) -> Decimal:
    """Normalize a formatted financial table cell."""

    if not isinstance(value, str):
        raise ValueError("Table cell must be a string.")

    text = value.strip()

    # Remove dollar currency symbols.
    text = text.replace("$", "").strip()

    # Remove spaces before percentage symbols.
    text = re.sub(r"\s+%", "%", text)

    # Handle repeated accounting or percentage notation.
    # Example: -2128 (2128)
    # Example: 22% (22%)
    repeated = re.fullmatch(
        r"(.+?)\s+\(\s*(.+?)\s*\)",
        text,
    )

    if repeated:
        primary, secondary = repeated.groups()

        primary_number = normalize_number(primary)
        secondary_number = normalize_number(secondary)

        if abs(primary_number) != abs(secondary_number):
            raise ValueError(
                f"Conflicting table cell values: {value}"
            )

        return primary_number

    return normalize_number(text)


def extract_row_values(
    table: list[list[str]],
    row_name: str,
) -> list[Decimal]:
    """Find a financial row and normalize its values."""

    if not table:
        raise ValueError("Financial table is empty.")

    matching_rows = [
        row
        for row in table
        if row and row[0] == row_name
    ]

    if not matching_rows:
        raise ValueError(
            f"Table row not found: {row_name}"
        )

    if len(matching_rows) > 1:
        raise ValueError(
            f"Ambiguous table row: {row_name}"
        )

    row = matching_rows[0]

    if len(row) < 2:
        raise ValueError(
            f"Table row has no values: {row_name}"
        )

    values = []

    for cell in row[1:]:
        values.append(normalize_table_cell(cell))

    return values


def execute_table_operation(
    operation: str,
    row_name: str,
    table: list[list[str]],
) -> Decimal:
    """Execute a supported financial table operation."""

    if operation not in TABLE_OPERATIONS:
        raise ValueError(
            f"Unsupported table operation: {operation}"
        )

    values = extract_row_values(table, row_name)

    with localcontext() as context:
        context.prec = 28

        if operation == "table_sum":
            return sum(values, Decimal("0"))

        if operation == "table_average":
            return sum(
                values, Decimal("0")
            ) / Decimal(len(values))

        if operation == "table_max":
            return max(values)

        if operation == "table_min":
            return min(values)

    raise ValueError(
        f"Unsupported table operation: {operation}"
    )
