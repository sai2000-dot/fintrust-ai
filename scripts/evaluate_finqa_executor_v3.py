
import json
from collections import Counter
from pathlib import Path

from fintrust_ai.reasoning.executor import execute_program
from fintrust_ai.reasoning.normalizer import normalize_number


DATASET_PATH = Path("data/raw/finqa/train.json")


def answers_match(predicted, expected):
    """Compare results using five-decimal final rounding."""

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


def categorize_failure(message):
    """Identify the underlying execution failure."""

    categories = [
        ("Unsupported operation:", "unsupported_operation"),
        ("Table row not found:", "missing_table_row"),
        ("Ambiguous table row:", "ambiguous_table_row"),
        ("Table row has no values:", "empty_table_row"),
        ("Conflicting table cell values:", "conflicting_cell"),
        ("Invalid numerical input:", "invalid_number"),
        ("Empty numerical input", "empty_cell"),
        ("Financial table is empty", "empty_table"),
        ("Financial table is required", "missing_table"),
        ("Table operation requires none", "invalid_table_argument"),
        ("Division by zero", "division_by_zero"),
        ("Invalid instruction", "invalid_program"),
        ("Reference not available:", "invalid_reference"),
    ]

    for pattern, category in categories:

        if pattern in message:
            return category

    return "other_error"


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    counts = Counter()
    failure_categories = Counter()

    failure_examples = []
    mismatch_examples = []
    uncomparable_examples = []

    table_programs = 0
    table_successes = 0
    table_matches = 0

    for record in dataset:

        counts["total"] += 1

        qa = record["qa"]
        program = qa["program"]
        expected = qa["exe_ans"]
        table = record["table"]

        uses_table = any(
            f"{operation}(" in program
            for operation in (
                "table_sum",
                "table_average",
                "table_max",
                "table_min",
            )
        )

        if uses_table:
            table_programs += 1

        try:

            execution = execute_program(
                program,
                table=table,
            )

            predicted = execution.answer

            counts["execution_succeeded"] += 1

            if uses_table:
                table_successes += 1

        except ValueError as error:

            counts["execution_failed"] += 1

            message = str(error)
            category = categorize_failure(message)

            failure_categories[category] += 1

            if len(failure_examples) < 10:

                failure_examples.append({
                    "id": record["id"],
                    "question": qa["question"],
                    "program": program,
                    "expected": expected,
                    "category": category,
                    "error": message,
                })

            continue

        agreement = answers_match(predicted, expected)

        if agreement is True:

            counts["answer_match"] += 1

            if uses_table:
                table_matches += 1

        elif agreement is False:

            counts["answer_mismatch"] += 1

            if len(mismatch_examples) < 10:

                mismatch_examples.append({
                    "id": record["id"],
                    "question": qa["question"],
                    "program": program,
                    "predicted": str(predicted),
                    "expected": expected,
                })

        else:

            counts["uncomparable_answer"] += 1

            if len(uncomparable_examples) < 10:

                uncomparable_examples.append({
                    "id": record["id"],
                    "program": program,
                    "predicted": str(predicted),
                    "expected": expected,
                })

    total = counts["total"]

    print("=" * 65)
    print("FINTRUST AI - FINQA EXECUTOR EVALUATION V3")
    print("=" * 65)

    print(f"\nTotal records: {total}")

    metrics = [
        "execution_succeeded",
        "execution_failed",
        "answer_match",
        "answer_mismatch",
        "uncomparable_answer",
    ]

    for metric in metrics:

        value = counts[metric]
        percentage = value / total * 100 if total else 0

        print(
            f"{metric:26}: "
            f"{value:5} ({percentage:.2f}%)"
        )

    comparable = (
        counts["answer_match"]
        + counts["answer_mismatch"]
    )

    execution_rate = (
        counts["execution_succeeded"] / total * 100
        if total else 0
    )

    agreement_rate = (
        counts["answer_match"] / comparable * 100
        if comparable else 0
    )

    print(f"\nExecution success rate: {execution_rate:.2f}%")
    print(
        "Agreement among comparable results: "
        f"{agreement_rate:.2f}%"
    )

    print("\nTABLE PROGRAM PERFORMANCE")
    print("-" * 65)

    print(f"Total table programs: {table_programs}")
    print(f"Successful table executions: {table_successes}")
    print(f"Failed table executions: {table_programs - table_successes}")
    print(f"Matching table answers: {table_matches}")

    if table_programs:

        print(
            "Table execution coverage: "
            f"{table_successes / table_programs * 100:.2f}%"
        )

        print(
            "Table reference-answer match rate: "
            f"{table_matches / table_programs * 100:.2f}%"
        )

    print("\nFAILURE CATEGORIES")
    print("-" * 65)

    for category, count in failure_categories.most_common():
        print(f"{category:30}: {count}")

    print("\nEXECUTION FAILURE EXAMPLES")
    print("-" * 65)

    for example in failure_examples:
        print(json.dumps(example, indent=2))

    print("\nANSWER MISMATCH EXAMPLES")
    print("-" * 65)

    for example in mismatch_examples:
        print(json.dumps(example, indent=2))

    print("\nUNCOMPARABLE ANSWER EXAMPLES")
    print("-" * 65)

    for example in uncomparable_examples:
        print(json.dumps(example, indent=2))


if __name__ == "__main__":
    main()
