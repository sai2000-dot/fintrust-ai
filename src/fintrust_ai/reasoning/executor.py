
import re
from dataclasses import dataclass
from decimal import Decimal

from fintrust_ai.reasoning.normalizer import normalize_number
from fintrust_ai.reasoning.operations import execute_operation
from fintrust_ai.reasoning.parser import parse_program
from fintrust_ai.reasoning.table_operations import (
    TABLE_OPERATIONS,
    execute_table_operation,
)


@dataclass(frozen=True)
class ExecutionStep:
    step_index: int
    operation: str
    original_arg1: str
    original_arg2: str
    resolved_arg1: Decimal | str
    resolved_arg2: Decimal | str
    result: Decimal | bool


@dataclass(frozen=True)
class ExecutionResult:
    answer: Decimal | bool
    steps: tuple[ExecutionStep, ...]


def resolve_argument(
    argument: str,
    results: list[Decimal | bool],
) -> Decimal:
    """Resolve a numerical value or intermediate reference."""

    if argument.startswith("#"):

        if not re.fullmatch(r"#[0-9]+", argument):
            raise ValueError(
                f"Invalid reference: {argument}"
            )

        index = int(argument[1:])

        if index >= len(results):
            raise ValueError(
                f"Reference not available: {argument}"
            )

        value = results[index]

        if isinstance(value, bool):
            raise ValueError(
                f"Boolean reference cannot be used "
                f"as a number: {argument}"
            )

        return value

    return normalize_number(argument)


def execute_program(
    program: str,
    table: list[list[str]] | None = None,
) -> ExecutionResult:
    """Execute arithmetic and financial table instructions."""

    instructions = parse_program(program)

    if len(instructions) > 100:
        raise ValueError(
            "Program exceeds 100 instructions."
        )

    results: list[Decimal | bool] = []
    steps: list[ExecutionStep] = []

    for index, instruction in enumerate(instructions):

        try:

            if instruction.operation in TABLE_OPERATIONS:

                if table is None:
                    raise ValueError(
                        "Financial table is required."
                    )

                if instruction.arg2 != "none":
                    raise ValueError(
                        "Table operation requires none "
                        "as its second argument."
                    )

                a = instruction.arg1
                b = instruction.arg2

                result = execute_table_operation(
                    instruction.operation,
                    a,
                    table,
                )

            else:

                a = resolve_argument(
                    instruction.arg1,
                    results,
                )

                b = resolve_argument(
                    instruction.arg2,
                    results,
                )

                result = execute_operation(
                    instruction.operation,
                    a,
                    b,
                )

        except ValueError as error:
            raise ValueError(
                f"Step {index} failed: {error}"
            ) from error

        results.append(result)

        step = ExecutionStep(
            step_index=index,
            operation=instruction.operation,
            original_arg1=instruction.arg1,
            original_arg2=instruction.arg2,
            resolved_arg1=a,
            resolved_arg2=b,
            result=result,
        )

        steps.append(step)

    return ExecutionResult(
        answer=results[-1],
        steps=tuple(steps),
    )
