
from fintrust_ai.reasoning.executor import execute_program


examples = [
    # Single-step programs
    "divide(9896, 23.6%)",
    "greater(150, 100)",
    "multiply(42.61, const_1000000)",

    # Multi-step programs
    "subtract(150, 100), divide(#0, 100), multiply(#1, 100)",

    "divide(100, 100), divide(3.8, #0)",

    "add(100, 50), multiply(#0, 2), subtract(#1, #0)",

    # Invalid programs
    "divide(100, 0)",
    "add(100, 50), divide(#5, 10)",
    "add(#0, 100)",
    "add(100, 50), divide(#-1, 10)",
    "greater(150, 100), add(#0, 10)",
    "unknown(100, 50)",
]

print("=" * 60)
print("FINTRUST AI - PROGRAM EXECUTOR")
print("=" * 60)

for program in examples:

    print(f"\nProgram: {program}")

    try:
        execution = execute_program(program)

        print("Execution trace:")

        for step in execution.steps:

            print(
                f"  #{step.step_index}: "
                f"{step.operation}("
                f"{step.original_arg1}, "
                f"{step.original_arg2})"
            )

            print(
                f"      Resolved: "
                f"{step.resolved_arg1}, "
                f"{step.resolved_arg2}"
            )

            print(f"      Result: {step.result}")

        print(f"Final answer: {execution.answer}")

    except ValueError as error:
        print(f"ERROR: {error}")
