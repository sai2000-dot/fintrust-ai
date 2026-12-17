
from decimal import Decimal, DecimalException, localcontext

from fintrust_ai.reasoning.normalizer import normalize_number


def execute_operation(
    operation: str,
    arg1: str | int | float | Decimal,
    arg2: str | int | float | Decimal,
) -> Decimal | bool:
    """Execute a supported mathematical operation."""

    supported_operations = {
        "add",
        "subtract",
        "multiply",
        "divide",
        "exp",
        "greater",
    }

    if operation not in supported_operations:
        raise ValueError(
            f"Unsupported operation: {operation}"
        )

    a = normalize_number(arg1)
    b = normalize_number(arg2)

    try:
        with localcontext() as context:
            context.prec = 28

            if operation == "add":
                result = a + b

            elif operation == "subtract":
                result = a - b

            elif operation == "multiply":
                result = a * b

            elif operation == "divide":
                if b == 0:
                    raise ValueError("Division by zero.")

                result = a / b

            elif operation == "exp":
                if abs(b) > 100:
                    raise ValueError(
                        "Exponent exceeds supported limit."
                    )

                result = a ** b

            elif operation == "greater":
                return a > b

    except DecimalException as error:
        raise ValueError(
            f"Calculation failed: {operation}"
        ) from error

    if not result.is_finite():
        raise ValueError("Non-finite calculation result.")

    return result
