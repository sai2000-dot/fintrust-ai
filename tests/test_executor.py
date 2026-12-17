
from decimal import Decimal

import pytest

from fintrust_ai.reasoning.executor import (
    ExecutionResult,
    ExecutionStep,
    execute_program,
)


@pytest.mark.parametrize(
    "program, expected",
    [
        ("add(100, 50)", "150"),
        ("subtract(150, 100)", "50"),
        ("multiply(50, 100)", "5000"),
        ("divide(50, 100)", "0.5"),
        ("exp(2, 3)", "8"),
        ("multiply(200, 25%)", "50"),
        ("multiply(42.61, const_1000000)", "42610000"),
        (
            "subtract(150, 100), "
            "divide(#0, 100), "
            "multiply(#1, 100)",
            "50",
        ),
        (
            "divide(100, 100), divide(3.8, #0)",
            "3.8",
        ),
        (
            "add(100, 50), "
            "multiply(#0, 2), "
            "subtract(#1, #0)",
            "150",
        ),
        (
            "add(10, 20), add(#0, #0)",
            "60",
        ),
        ("add(0.1, 0.2)", "0.3"),
    ],
)
def test_numerical_programs(program, expected):

    execution = execute_program(program)

    assert isinstance(execution, ExecutionResult)
    assert isinstance(execution.answer, Decimal)
    assert execution.answer == Decimal(expected)


@pytest.mark.parametrize(
    "program, expected",
    [
        ("greater(150, 100)", True),
        ("greater(100, 150)", False),
        ("greater(100, 100)", False),
        (
            "add(100, 50), greater(#0, 120)",
            True,
        ),
    ],
)
def test_boolean_programs(program, expected):

    execution = execute_program(program)

    assert execution.answer is expected


def test_execution_trace():

    program = (
        "subtract(150, 100), "
        "divide(#0, 100), "
        "multiply(#1, 100)"
    )

    execution = execute_program(program)

    expected_steps = (
        ExecutionStep(
            step_index=0,
            operation="subtract",
            original_arg1="150",
            original_arg2="100",
            resolved_arg1=Decimal("150"),
            resolved_arg2=Decimal("100"),
            result=Decimal("50"),
        ),
        ExecutionStep(
            step_index=1,
            operation="divide",
            original_arg1="#0",
            original_arg2="100",
            resolved_arg1=Decimal("50"),
            resolved_arg2=Decimal("100"),
            result=Decimal("0.5"),
        ),
        ExecutionStep(
            step_index=2,
            operation="multiply",
            original_arg1="#1",
            original_arg2="100",
            resolved_arg1=Decimal("0.5"),
            resolved_arg2=Decimal("100"),
            result=Decimal("50"),
        ),
    )

    assert isinstance(execution.steps, tuple)
    assert execution.steps == expected_steps
    assert execution.answer == execution.steps[-1].result


@pytest.mark.parametrize(
    "program, message",
    [
        (
            "divide(100, 0)",
            "Step 0 failed: Division by zero",
        ),
        (
            "add(100, 50), divide(#5, 10)",
            "Reference not available: #5",
        ),
        (
            "add(#0, 100)",
            "Reference not available: #0",
        ),
        (
            "add(100, 50), divide(#-1, 10)",
            "Invalid reference: #-1",
        ),
        (
            "add(100, 50), divide(#abc, 10)",
            "Invalid reference: #abc",
        ),
        (
            "greater(150, 100), add(#0, 10)",
            "Boolean reference cannot be used",
        ),
        (
            "unknown(100, 50)",
            "Unsupported operation",
        ),
        (
            "add(abc, 50)",
            "Invalid numerical input",
        ),
        (
            "add(100, )",
            "Invalid instruction",
        ),
        (
            "",
            "Program cannot be empty",
        ),
        (
            "add(100, 50), divide(#0, 0)",
            "Step 1 failed: Division by zero",
        ),
        (
            "exp(2, 101)",
            "Exponent exceeds supported limit",
        ),
    ],
)
def test_invalid_programs(program, message):

    with pytest.raises(ValueError, match=message):

        execute_program(program)


def test_maximum_allowed_instructions():

    program = ", ".join(["add(1, 1)"] * 100)

    execution = execute_program(program)

    assert len(execution.steps) == 100
    assert execution.answer == Decimal("2")


def test_instruction_limit_exceeded():

    program = ", ".join(["add(1, 1)"] * 101)

    with pytest.raises(
        ValueError,
        match="Program exceeds 100 instructions",
    ):
        execute_program(program)



def test_negative_constant_multiplication():
    execution = execute_program(
        "multiply(93, const_m1), subtract(#0, -121)"
    )

    assert execution.answer == Decimal("28")


def test_negative_constant_subtraction():
    execution = execute_program(
        "subtract(const_m1, -3)"
    )

    assert execution.answer == Decimal("2")


def test_negative_constant_comparison():
    execution = execute_program(
        "multiply(23, const_m1), greater(#0, -25)"
    )

    assert execution.answer is True


def test_negative_constant_multi_step():
    execution = execute_program(
        "multiply(24, const_m1), add(#0, 47)"
    )

    assert execution.answer == Decimal("23")
