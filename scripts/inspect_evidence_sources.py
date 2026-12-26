
import json
from pathlib import Path


DATASET_PATH = Path("data/raw/finqa/train.json")


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    record = dataset[0]

    print("=" * 70)
    print("FINTRUST AI - EVIDENCE SOURCE INSPECTION")
    print("=" * 70)

    print(f"\nRecord ID: {record['id']}")
    print(f"Document ID: {record['filename']}")

    pre_text = record["pre_text"]
    table = record["table"]
    post_text = record["post_text"]
    original_table = record["table_ori"]

    print("\nSOURCE STATISTICS")
    print("-" * 70)

    print(f"Pre-text entries: {len(pre_text)}")
    print(f"Table rows: {len(table)}")
    print(f"Post-text entries: {len(post_text)}")
    print(f"Original table rows: {len(original_table)}")

    print("\nPRE-TEXT")
    print("-" * 70)

    for index, paragraph in enumerate(pre_text):
        print(f"text_{index}: {paragraph}")

    print("\nPROCESSED FINANCIAL TABLE")
    print("-" * 70)

    for index, row in enumerate(table):
        print(f"table_{index}: {row}")

    print("\nORIGINAL FINANCIAL TABLE")
    print("-" * 70)

    for index, row in enumerate(original_table):
        print(f"original_table_{index}: {row}")

    print("\nPOST-TEXT")
    print("-" * 70)

    for index, paragraph in enumerate(
        post_text,
        start=len(pre_text),
    ):
        print(f"text_{index}: {paragraph}")

    print("\nREFERENCE EVIDENCE - INSPECTION ONLY")
    print("-" * 70)

    print(
        json.dumps(
            record["qa"]["gold_inds"],
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
