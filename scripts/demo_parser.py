
from fintrust_ai.reasoning.parser import parse_program


examples = [
    "divide(9896, 23.6%)",

    "subtract(150, 100), divide(#0, 100), multiply(#1, 100)",

    "divide(100, 100), divide(3.8, #0)",

    "multiply(42.61, const_1000000)",

    "greater(150, 100)",

    # Invalid programs
    "unknown(10, 20)",
    "add(100)",
    "add(100, 50",
    "add(100, 50),",
    "add(100, 50) divide(50, 10)",
    "",
]

print("=" * 60)
print("FINTRUST AI - PROGRAM PARSER")
print("=" * 60)

for program in examples:

    print(f"\nProgram: {program!r}")

    try:
        instructions = parse_program(program)

        for index, instruction in enumerate(instructions):
            print(f"  Step {index}:")
            print(f"    Operation: {instruction.operation}")
            print(f"    Argument 1: {instruction.arg1}")
            print(f"    Argument 2: {instruction.arg2}")

    except ValueError as error:
        print(f"  ERROR: {error}")
