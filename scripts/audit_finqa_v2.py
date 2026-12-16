
import json
from collections import Counter
from decimal import (
    Decimal,
    InvalidOperation,
    ROUND_HALF_UP,
    ROUND_DOWN,
)
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "finqa" / "train.json"
)

with DATA_PATH.open("r", encoding="utf-8") as file:
    dataset = json.load(file)


def parse_number(value):
    """Parse a simple numerical answer."""

    if value is None or isinstance(value, bool):
        return None

    text = str(value).strip().replace(",", "")

    try:
        number = Decimal(text)

        if not number.is_finite():
            return None

        return number

    except InvalidOperation:
        return None


def classify_answer(answer, execution_answer):

    expected = parse_number(answer)
    actual = parse_number(execution_answer)

    if expected is None or actual is None:
        return "unparsed"

    if expected == actual:
        return "exact_match"

    # Preserve the reference answer's decimal precision.
    precision = Decimal("1").scaleb(
        min(expected.as_tuple().exponent, 0)
    )

    try:
        rounded = actual.quantize(
            precision,
            rounding=ROUND_HALF_UP,
        )

        if rounded == expected:
            return "rounded_match"

        truncated = actual.quantize(
            precision,
            rounding=ROUND_DOWN,
        )

        if truncated == expected:
            return "truncated_match"

        for factor in (Decimal("100"), Decimal("0.01")):
            scaled = actual * factor

            if scaled.quantize(
                precision,
                rounding=ROUND_HALF_UP,
            ) == expected:
                return "possible_scale_mismatch"

    except InvalidOperation:
        return "unparsed"

    return "unexplained_mismatch"


counts = Counter()
examples = {}

for record in dataset:

    qa = record["qa"]

    category = classify_answer(
        qa.get("answer"),
        qa.get("exe_ans"),
    )

    counts[category] += 1

    if category not in examples:
        examples[category] = []

    if len(examples[category]) < 3:
        examples[category].append({
            "id": record["id"],
            "question": qa.get("question"),
            "answer": qa.get("answer"),
            "exe_ans": qa.get("exe_ans"),
        })


print("=" * 60)
print("FINQA - REFINED DATA QUALITY AUDIT")
print("=" * 60)

print("Total records:", len(dataset))

categories = [
    "exact_match",
    "rounded_match",
    "truncated_match",
    "possible_scale_mismatch",
    "unexplained_mismatch",
    "unparsed",
]

for category in categories:

    count = counts[category]
    percentage = count / len(dataset) * 100

    print(
        f"{category:28s}: "
        f"{count:5d} ({percentage:.2f}%)"
    )

print("\nSELECTED EXAMPLES")
print("=" * 60)

for category in [
    "possible_scale_mismatch",
    "unexplained_mismatch",
    "unparsed",
]:
    print(f"\nCATEGORY: {category}")

    for example in examples.get(category, []):
        print(json.dumps(example, indent=4))
