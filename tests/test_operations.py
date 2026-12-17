
from decimal import Decimal

import pytest

from fintrust_ai.reasoning.operations import execute_operation


@pytest.mark.parametrize(
    "operation, arg1, arg2, expected",
    [
        ("add", "100", "50", "150"),
        ("subtract", "150", "100", "50"),
        ("multiply", "50", "100", "5000"),
        ("divide", "50", "100", "0.5"),
        ("exp", "2", "3", "8"),

        # Financial calculations
        ("add", "1,000", "(250)", "750"),
        ("multiply", "200", "25%", "50"),
        ("divide", "147.7", "20", "7.385"),
        ("multiply", "42.61", "const_1000000", "42610000"),

        # Decimal precision
        ("add", "0.1", "0.2", "0.3"),
        ("divide", "1", "3", "0.3333333333333333333333333333"),

        # Boundary cases
        ("multiply", "100", "0", "0"),
        ("subtract", "50", "100", "-50"),
        ("exp", "5", "0", "1"),
        ("exp", "2", "-3", "0.125"),
    ],
)
def test_arithmetic_operations(
    operation, arg1, arg2, expected
):
    result = execute_operation(operation, arg1, arg2)

    assert isinstance(result, Decimal)
    assert result == Decimal(expected)


@pytest.mark.parametrize(
    "arg1, arg2, expected",
    [
        ("150", "100", True),
        ("100", "150", False),
        ("100", "100", False),
        ("-10", "-20", True),
        ("25%", "0.25", False),
    ],
)
def test_comparison_operations(arg1, arg2, expected):

    result = execute_operation("greater", arg1, arg2)

    assert result is expected


@pytest.mark.parametrize(
    "operation, arg1, arg2, message",
    [
        ("divide", "100", "0", "Division by zero"),
        ("divide", "100", "0%", "Division by zero"),
        ("add", "abc", "50", "Invalid numerical input"),
        ("add", True, "50", "Boolean values"),
        ("unknown", "10", "20", "Unsupported operation"),
        ("exp", "2", "101", "Exponent exceeds"),
        ("exp", "2", "-101", "Exponent exceeds"),
        ("exp", "-2", "0.5", "Calculation failed"),
        ("multiply", "NaN", "10", "Non-finite"),
        ("add", "", "50", "Empty numerical input"),
    ],
)
def test_invalid_operations(
    operation, arg1, arg2, message
):
    with pytest.raises(ValueError, match=message):

        execute_operation(operation, arg1, arg2)
