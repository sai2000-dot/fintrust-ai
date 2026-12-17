
import re
from dataclasses import dataclass

SUPPORTED_OPERATIONS = {
    "add",
    "subtract",
    "multiply",
    "divide",
    "exp",
    "greater",
    "table_sum",
    "table_average",
    "table_max",
    "table_min",
}


@dataclass(frozen=True)
class Instruction:
    operation: str
    arg1: str
    arg2: str


def parse_program(program: str) -> list[Instruction]:
    """Convert a financial program into structured instructions."""

    if not isinstance(program, str):
        raise ValueError("Program must be a string.")

    program = program.strip()

    if not program:
        raise ValueError("Program cannot be empty.")

    instructions = []

    pattern = re.compile(
        r"([a-z_]+)\s*\(\s*([^,()]+?)\s*,"
        r"\s*([^,()]+?)\s*\)"
    )

    position = 0

    while position < len(program):

        match = pattern.match(program, position)

        if match is None:
            raise ValueError(
                f"Invalid instruction at position {position}."
            )

        operation, arg1, arg2 = match.groups()

        arg1 = arg1.strip()
        arg2 = arg2.strip()

        if not arg1 or not arg2:
            raise ValueError(
                f"Invalid instruction at position {position}: "
                "Arguments cannot be empty."
            )

        if operation not in SUPPORTED_OPERATIONS:
            raise ValueError(
                f"Unsupported operation: {operation}"
            )

        instruction = Instruction(
            operation=operation,
            arg1=arg1,
            arg2=arg2,
        )

        instructions.append(instruction)

        position = match.end()

        while position < len(program) and program[position].isspace():
            position += 1

        if position == len(program):
            break

        if program[position] != ",":
            raise ValueError(
                f"Expected comma at position {position}."
            )

        position += 1

        while position < len(program) and program[position].isspace():
            position += 1

        if position == len(program):
            raise ValueError("Unexpected trailing comma.")

    return instructions
