
from decimal import Decimal

import pytest

from fintrust_ai.reasoning.parser import parse_program
from fintrust_ai.reasoning.executor import execute_program


@pytest.fixture
def volatility_table():

    return [
        ["", "2009", "2008", "2007"],
        [
            "expected volatility",
            "67.2% ( 67.2 % )",
            "45.2% ( 45.2 % )",
            "39.8% ( 39.8 % )",
        ],
    ]


@pytest.mark.parametrize(
    "operation",
    [
        "table_sum",
        "table_average",
        "table_max",
        "table_min",
    ],
)
def test_parse_table_operation(operation):

    instructions = parse_program(
        f"{operation}(expected volatility, none)"
    )

    assert len(instructions) == 1
    assert instructions[0].operation == operation
    assert instructions[0].arg1 == "expected volatility"
    assert instructions[0].arg2 == "none"


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "table_min(expected volatility, none)",
            "0.398",
        ),
        (
            "table_max(expected volatility, none)",
            "0.672",
        ),
        (
            "table_sum(expected volatility, none)",
            "1.522",
        ),
        (
            "table_average(expected volatility, none)",
            "0.5073333333333333333333333333",
        ),
        (
            "table_min(expected volatility, none), "
            "table_max(expected volatility, none), "
            "subtract(#1, #0)",
            "0.274",
        ),
    ],
)
def test_table_programs(
    program,
    expected,
    volatility_table,
):

    execution = execute_program(
        program,
        table=volatility_table,
    )

    assert execution.answer == Decimal(expected)


def test_table_execution_trace(volatility_table):

    execution = execute_program(
        "table_min(expected volatility, none), "
        "table_max(expected volatility, none), "
        "subtract(#1, #0)",
        table=volatility_table,
    )

    assert len(execution.steps) == 3

    assert execution.steps[0].result == Decimal("0.398")
    assert execution.steps[1].result == Decimal("0.672")

    final_step = execution.steps[2]

    assert final_step.resolved_arg1 == Decimal("0.672")
    assert final_step.resolved_arg2 == Decimal("0.398")
    assert final_step.result == Decimal("0.274")


def test_missing_table():

    with pytest.raises(
        ValueError,
        match="Financial table is required",
    ):

        execute_program(
            "table_min(expected volatility, none)"
        )


def test_invalid_second_argument(volatility_table):

    with pytest.raises(
        ValueError,
        match="Table operation requires none",
    ):

        execute_program(
            "table_min(expected volatility, 100)",
            table=volatility_table,
        )


def test_missing_row(volatility_table):

    with pytest.raises(
        ValueError,
        match="Table row not found",
    ):

        execute_program(
            "table_sum(revenue, none)",
            table=volatility_table,
        )


def test_arithmetic_with_table(volatility_table):

    execution = execute_program(
        "add(100, 50)",
        table=volatility_table,
    )

    assert execution.answer == Decimal("150")


def test_arithmetic_without_table():

    execution = execute_program("add(100, 50)")

    assert execution.answer == Decimal("150")
