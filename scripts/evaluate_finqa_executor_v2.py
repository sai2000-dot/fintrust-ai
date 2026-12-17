
import json
import math
from collections import Counter
from pathlib import Path

from fintrust_ai.reasoning.executor import execute_program
from fintrust_ai.reasoning.normalizer import normalize_number


DATASET_PATH = Path("data/raw/finqa/train.json")

REL_TOLERANCE = 1e-6
ABS_TOLERANCE = 1e-6



def answers_match(predicted, expected):
    """Compare results using FinQA-style final rounding."""

    if isinstance(predicted, bool):

        if isinstance(expected, bool):
            return predicted is expected

        if isinstance(expected, str):
            expected = expected.strip().lower()

            if expected in {"yes", "true"}:
                return predicted is True

            if expected in {"no", "false"}:
                return predicted is False

        return None

    try:
        expected_number = normalize_number(expected)

        rounded_prediction = round(float(predicted), 5)

        return rounded_prediction == float(expected_number)

    except (ValueError, TypeError, OverflowError):
        return None


def categorize_error(message):
    """Group execution errors into useful categories."""

    if "Unsupported operation" in message:
        return "unsupported_operation"

    if "Invalid numerical input" in message:
        return "invalid_number"

    if "Invalid instruction" in message:
        return "invalid_syntax"

    if "Division by zero" in message:
        return "division_by_zero"

    if "Reference not available" in message:
        return "unavailable_reference"

    if "Invalid reference" in message:
        return "invalid_reference"

    if "Boolean reference" in message:
        return "boolean_reference"

    if "Program cannot be empty" in message:
        return "empty_program"

    if "Exponent exceeds" in message:
        return "exponent_limit"

    return "other_error"


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    counts = Counter()
    errors = Counter()
    unsupported_operations = Counter()

    failure_examples = []
    mismatch_examples = []

    for record in dataset:

        counts["total"] += 1

        record_id = record["id"]
        qa = record["qa"]

        program = qa.get("program")
        expected = qa.get("exe_ans")

        try:
            execution = execute_program(program)

        except ValueError as error:

            counts["execution_failed"] += 1

            message = str(error)
            category = categorize_error(message)

            errors[category] += 1

            if category == "unsupported_operation":
                operation = message.split(
                    "Unsupported operation:", 1
                )[-1].strip()

                unsupported_operations[operation] += 1

            if len(failure_examples) < 10:
                failure_examples.append(
                    {
                        "id": record_id,
                        "program": program,
                        "error": message,
                    }
                )

            continue

        counts["execution_succeeded"] += 1

        predicted = execution.answer

        agreement = answers_match(predicted, expected)

        if agreement is True:
            counts["answer_match"] += 1

        elif agreement is False:
            counts["answer_mismatch"] += 1

            if len(mismatch_examples) < 10:
                mismatch_examples.append(
                    {
                        "id": record_id,
                        "program": program,
                        "predicted": str(predicted),
                        "expected": expected,
                    }
                )

        else:
            counts["uncomparable_answer"] += 1

    total = counts["total"]
    succeeded = counts["execution_succeeded"]

    comparable = (
        counts["answer_match"]
        + counts["answer_mismatch"]
    )

    print("=" * 65)
    print("FINTRUST AI - FINQA EXECUTOR EVALUATION")
    print("=" * 65)

    print(f"\nTotal records: {total}")

    for key in [
        "execution_succeeded",
        "execution_failed",
        "answer_match",
        "answer_mismatch",
        "uncomparable_answer",
    ]:
        count = counts[key]
        percentage = count / total * 100 if total else 0

        print(
            f"{key:25}: "
            f"{count:5} ({percentage:.2f}%)"
        )

    if total:
        print(
            f"\nExecution success rate: "
            f"{succeeded / total * 100:.2f}%"
        )

    if comparable:
        print(
            f"Agreement among comparable results: "
            f"{counts['answer_match'] / comparable * 100:.2f}%"
        )

    print("\nFAILURE CATEGORIES")
    print("-" * 65)

    for category, count in errors.most_common():
        print(f"{category:30}: {count}")

    print("\nUNSUPPORTED OPERATIONS")
    print("-" * 65)

    for operation, count in unsupported_operations.most_common():
        print(f"{operation:30}: {count}")

    print("\nEXECUTION FAILURE EXAMPLES")
    print("-" * 65)

    for example in failure_examples:
        print(json.dumps(example, indent=2))

    print("\nANSWER MISMATCH EXAMPLES")
    print("-" * 65)

    for example in mismatch_examples:
        print(json.dumps(example, indent=2))


if __name__ == "__main__":
    main()
