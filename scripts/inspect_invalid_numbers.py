
import json
from collections import Counter
from pathlib import Path

from fintrust_ai.reasoning.executor import execute_program


DATASET_PATH = Path("data/raw/finqa/train.json")


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    invalid_numbers = Counter()
    total_failures = 0

    print("=" * 65)
    print("FINTRUST AI - INVALID NUMBER ANALYSIS")
    print("=" * 65)

    for record in dataset:

        program = record["qa"]["program"]

        try:
            execute_program(program)

        except ValueError as error:

            message = str(error)

            if "Invalid numerical input:" not in message:
                continue

            total_failures += 1

            invalid_value = message.split(
                "Invalid numerical input:", 1
            )[-1].strip()

            invalid_numbers[invalid_value] += 1

            print(f"\nRecord ID: {record['id']}")
            print(f"Program: {program}")
            print(f"Invalid value: {invalid_value}")

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)

    print(f"Total invalid-number failures: {total_failures}")
    print(f"Unique invalid values: {len(invalid_numbers)}")

    for value, count in invalid_numbers.most_common():
        print(f"{value:25}: {count}")


if __name__ == "__main__":
    main()
