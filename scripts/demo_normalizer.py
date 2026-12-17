from fintrust_ai.reasoning.normalizer import normalize_number

examples = [
    "100",
    "23.6%",
    "1,250,000",
    "-3.2%",
    "const_1000000",
    "const_3",
    "(250)",
    "abc",
    "",
    "NaN",
    "12,34",
    True,
]

print("=" * 60)
print("FINTRUST AI - NUMERICAL NORMALIZER")
print("=" * 60)

for value in examples:
    try:
        result = normalize_number(value)

        print(f"{str(value):20s} -> {result}")

    except ValueError as error:
        print(f"{str(value):20s} -> ERROR: {error}")