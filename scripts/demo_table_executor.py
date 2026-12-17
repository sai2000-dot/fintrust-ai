
from fintrust_ai.reasoning.executor import execute_program


def main():

    table = [
        ["", "2009", "2008", "2007"],
        [
            "expected volatility",
            "67.2% ( 67.2 % )",
            "45.2% ( 45.2 % )",
            "39.8% ( 39.8 % )",
        ],
    ]

    examples = [
        (
            "Arithmetic only",
            "add(100, 50)",
            None,
        ),
        (
            "Table minimum",
            "table_min(expected volatility, none)",
            table,
        ),
        (
            "Table maximum",
            "table_max(expected volatility, none)",
            table,
        ),
        (
            "Combined financial reasoning",
            "table_min(expected volatility, none), "
            "table_max(expected volatility, none), "
            "subtract(#1, #0)",
            table,
        ),
        (
            "Missing financial table",
            "table_min(expected volatility, none)",
            None,
        ),
        (
            "Invalid second argument",
            "table_min(expected volatility, 100)",
            table,
        ),
        (
            "Missing financial row",
            "table_sum(revenue, none)",
            table,
        ),
    ]

    for name, program, financial_table in examples:

        print("\n" + "=" * 65)
        print(name)
        print("=" * 65)
        print(f"Program: {program}")

        try:

            execution = execute_program(
                program,
                table=financial_table,
            )

            for step in execution.steps:

                print(
                    f"Step {step.step_index}: "
                    f"{step.operation}"
                    f"({step.resolved_arg1}, "
                    f"{step.resolved_arg2}) "
                    f"-> {step.result}"
                )

            print(f"Final answer: {execution.answer}")

        except ValueError as error:

            print(f"ERROR: {error}")


if __name__ == "__main__":
    main()
