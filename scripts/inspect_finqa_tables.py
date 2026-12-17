
import json
from pathlib import Path


DATASET_PATH = Path("data/raw/finqa/train.json")

TABLE_OPERATIONS = [
    "table_average",
    "table_sum",
    "table_max",
    "table_min",
]


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    print("=" * 65)
    print("FINTRUST AI - TABLE STRUCTURE ANALYSIS")
    print("=" * 65)

    for operation in TABLE_OPERATIONS:

        print(f"\nOPERATION: {operation}")
        print("-" * 65)

        examples = 0

        for record in dataset:

            qa = record["qa"]
            program = qa["program"]

            if f"{operation}(" not in program:
                continue

            print(f"\nRecord ID: {record['id']}")
            print(f"Question: {qa['question']}")
            print(f"Program: {program}")
            print(f"Expected answer: {qa['exe_ans']}")

            print("\nFinancial table:")

            for row in record["table"]:
                print(json.dumps(row, ensure_ascii=False))

            examples += 1

            if examples == 2:
                break


if __name__ == "__main__":
    main()
