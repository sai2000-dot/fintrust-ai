
import pytest

from fintrust_ai.reasoning.parser import (
    Instruction,
    parse_program,
)


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "add(100, 50)",
            Instruction("add", "100", "50"),
        ),
        (
            "subtract(150, 100)",
            Instruction("subtract", "150", "100"),
        ),
        (
            "multiply(42.61, const_1000000)",
            Instruction("multiply", "42.61", "const_1000000"),
        ),
        (
            "divide(9896, 23.6%)",
            Instruction("divide", "9896", "23.6%"),
        ),
        (
            "exp(2, 3)",
            Instruction("exp", "2", "3"),
        ),
        (
            "greater(150, 100)",
            Instruction("greater", "150", "100"),
        ),
        (
            "  add(100, 50)  ",
            Instruction("add", "100", "50"),
        ),
        (
            "add ( 100 , 50 )",
            Instruction("add", "100", "50"),
        ),
        (
            "subtract(-100, -50)",
            Instruction("subtract", "-100", "-50"),
        ),
        (
            "divide(#0, #1)",
            Instruction("divide", "#0", "#1"),
        ),
    ],
)
def test_single_instruction(program, expected):

    result = parse_program(program)

    assert len(result) == 1
    assert result[0] == expected


def test_multi_step_program():

    program = (
        "subtract(150, 100), "
        "divide(#0, 100), "
        "multiply(#1, 100)"
    )

    expected = [
        Instruction("subtract", "150", "100"),
        Instruction("divide", "#0", "100"),
        Instruction("multiply", "#1", "100"),
    ]

    assert parse_program(program) == expected


def test_multiline_program():

    program = """
        add(100, 50),
        multiply(#0, 2),
        subtract(#1, #0)
    """

    expected = [
        Instruction("add", "100", "50"),
        Instruction("multiply", "#0", "2"),
        Instruction("subtract", "#1", "#0"),
    ]

    assert parse_program(program) == expected


@pytest.mark.parametrize(
    "program, message",
    [
        ("", "Program cannot be empty"),
        ("   ", "Program cannot be empty"),
        (None, "Program must be a string"),
        (100, "Program must be a string"),
        ("unknown(10, 20)", "Unsupported operation"),
        ("add(100)", "Invalid instruction"),
        ("add(100, 50", "Invalid instruction"),
        ("add(100, 50),", "Unexpected trailing comma"),
        (
            "add(100, 50) divide(50, 10)",
            "Expected comma",
        ),
        ("add()", "Invalid instruction"),
        ("add(100, 50, 20)", "Invalid instruction"),
        ("add(, 50)", "Invalid instruction"),
        ("add(100, )", "Invalid instruction"),
        ("add(100, 50);", "Expected comma"),
        ("add(100, 50), invalid", "Invalid instruction"),
    ],
)
def test_invalid_programs(program, message):

    with pytest.raises(ValueError, match=message):

        parse_program(program)
