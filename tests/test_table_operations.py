
from decimal import Decimal

import pytest

from fintrust_ai.reasoning.table_operations import (
    normalize_table_cell,
    extract_row_values,
    execute_table_operation,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("13", "13"),
        ("$ 96838", "96838"),
        ("-2128 ( 2128 )", "-2128"),
        ("$ -70 ( 70 )", "-70"),
        ("22% ( 22 % )", "0.22"),
        ("67.2% ( 67.2 % )", "0.672"),
        ("(250)", "-250"),
        ("$ 1,250,000", "1250000"),
        ("0%", "0"),
        ("-3.2%", "-0.032"),
    ],
)
def test_valid_table_cells(raw, expected):

    result = normalize_table_cell(raw)

    assert isinstance(result, Decimal)
    assert result == Decimal(expected)


@pytest.mark.parametrize(
    "raw",
    [
        "100 (200)",
        "N/A",
        "",
        "NaN",
        "Infinity",
        "22% (26%)",
        "abc",
        None,
    ],
)
def test_invalid_table_cells(raw):

    with pytest.raises(ValueError):
        normalize_table_cell(raw)


@pytest.fixture
def financial_table():

    return [
        ["", "2023", "2022", "2021"],
        ["revenue", "$ 500", "$ 400", "$ 300"],
        ["expenses", "300", "250", "200"],
        ["losses", "-10", "-20", "-30"],
        ["margin", "40%", "37.5%", "33%"],
    ]


def test_extract_row_values(financial_table):

    result = extract_row_values(
        financial_table,
        "revenue",
    )

    assert result == [
        Decimal("500"),
        Decimal("400"),
        Decimal("300"),
    ]


@pytest.mark.parametrize(
    "operation, row_name, expected",
    [
        ("table_sum", "revenue", "1200"),
        ("table_average", "revenue", "400"),
        ("table_max", "revenue", "500"),
        ("table_min", "revenue", "300"),
        ("table_sum", "losses", "-60"),
        ("table_average", "losses", "-20"),
        ("table_max", "losses", "-10"),
        ("table_min", "losses", "-30"),
        ("table_max", "margin", "0.4"),
        ("table_min", "margin", "0.33"),
    ],
)
def test_table_operations(
    operation,
    row_name,
    expected,
    financial_table,
):

    result = execute_table_operation(
        operation,
        row_name,
        financial_table,
    )

    assert result == Decimal(expected)


@pytest.mark.parametrize(
    "table, row_name, message",
    [
        (
            [],
            "revenue",
            "Financial table is empty",
        ),
        (
            [["revenue", "100"]],
            "expenses",
            "Table row not found",
        ),
        (
            [["revenue", "100"], ["revenue", "200"]],
            "revenue",
            "Ambiguous table row",
        ),
        (
            [["revenue"]],
            "revenue",
            "Table row has no values",
        ),
        (
            [["revenue", "100", "N/A"]],
            "revenue",
            "Invalid numerical input",
        ),
    ],
)
def test_invalid_table_rows(table, row_name, message):

    with pytest.raises(ValueError, match=message):

        extract_row_values(table, row_name)


def test_unsupported_table_operation(financial_table):

    with pytest.raises(
        ValueError,
        match="Unsupported table operation",
    ):

        execute_table_operation(
            "table_median",
            "revenue",
            financial_table,
        )
