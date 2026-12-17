
from decimal import Decimal

import pytest

from fintrust_ai.reasoning.normalizer import normalize_number


@pytest.mark.parametrize(
    "value, expected",
    [
        ("100", "100"),
        ("23.6%", "0.236"),
        ("1,250,000", "1250000"),
        ("-3.2%", "-0.032"),
        ("const_1000000", "1000000"),
        ("const_3", "3"),
        ("(250)", "-250"),
        ("  100  ", "100"),
        ("0%", "0"),
        ("100%", "1"),
        ("-100", "-100"),
        ("1,234.56", "1234.56"),
        (100, "100"),
        (0.1, "0.1"),
        (Decimal("42.61"), "42.61"),
    ],
)
def test_valid_numbers(value, expected):

    result = normalize_number(value)

    assert isinstance(result, Decimal)
    assert result == Decimal(expected)


@pytest.mark.parametrize(
    "value",
    [
        "abc",
        "",
        "   ",
        "NaN",
        "Infinity",
        "-Infinity",
        "12,34",
        "1,00,000",
        True,
        False,
        None,
        [],
        {},
        "const_",
        "%",
    ],
)
def test_invalid_numbers(value):

    with pytest.raises(ValueError):

        normalize_number(value)


def test_negative_one_constant():
    assert normalize_number("const_m1") == Decimal("-1")


def test_negative_one_constant_with_whitespace():
    assert normalize_number("  const_m1  ") == Decimal("-1")


def test_unsupported_negative_constant():
    with pytest.raises(ValueError):
        normalize_number("const_m2")