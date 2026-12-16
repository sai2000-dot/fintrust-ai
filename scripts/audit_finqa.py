
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "finqa"
    / "train.json"
)

with DATA_PATH.open("r", encoding="utf-8") as file:
    dataset = json.load(file)


def parse_number(value):
    """Convert simple numeric values into floats."""

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip().replace(",", ""))
        except ValueError:
            return None
    else:
        return None

    return number if math.isfinite(number) else None


matched = 0
mismatched = 0
skipped = 0

mismatch_examples = []

for record in dataset:

    qa = record["qa"]

    answer = parse_number(qa.get("answer"))
    execution_answer = parse_number(qa.get("exe_ans"))

    if answer is None or execution_answer is None:
        skipped += 1
        continue

    if math.isclose(
        answer,
        execution_answer,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ):
        matched += 1

    else:
        mismatched += 1

        mismatch_examples.append({
            "id": record["id"],
            "question": qa.get("question"),
            "answer": qa.get("answer"),
            "exe_ans": qa.get("exe_ans"),
            "program": qa.get("program"),
        })


print("=" * 60)
print("FINQA - PRELIMINARY DATA QUALITY AUDIT")
print("=" * 60)

print("Total records:", len(dataset))
print("Numeric matches:", matched)
print("Numeric mismatches:", mismatched)
print("Skipped records:", skipped)

comparable = matched + mismatched

if comparable > 0:
    mismatch_rate = mismatched / comparable * 100
    print(f"Numeric mismatch rate: {mismatch_rate:.2f}%")

print("\nFIRST FIVE MISMATCH EXAMPLES")
print("-" * 60)

for example in mismatch_examples[:5]:
    print(json.dumps(example, indent=4))
    print("-" * 60)
