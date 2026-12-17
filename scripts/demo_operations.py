
from fintrust_ai.reasoning.operations import execute_operation


examples = [
    ("add", "100", "50"),
    ("subtract", "150", "100"),
    ("multiply", "50", "100"),
    ("divide", "50", "100"),
    ("exp", "2", "3"),
    ("greater", "150", "100"),
    ("greater", "100", "150"),

    # Financial examples
    ("divide", "9896", "23.6%"),
    ("multiply", "1327657", "42.61"),
    ("divide", "147.7", "20"),
    ("add", "1,000", "(250)"),

    # Invalid operations
    ("divide", "100", "0"),
    ("add", "abc", "50"),
    ("unknown", "10", "20"),
    ("exp", "2", "101"),
]

print("=" * 60)
print("FINTRUST AI - MATHEMATICAL OPERATIONS")
print("=" * 60)

for operation, arg1, arg2 in examples:

    expression = f"{operation}({arg1}, {arg2})"

    try:
        result = execute_operation(
            operation,
            arg1,
            arg2,
        )

        print(f"{expression:40s} -> {result}")

    except ValueError as error:
        print(f"{expression:40s} -> ERROR: {error}")
