
import json
from pathlib import Path


DATASET_PATH = Path("data/raw/finqa/train.json")

FAILED_RECORD_IDS = {
    "PNC/2013/page_158.pdf-1",
    "HOLX/2005/page_27.pdf-1",
    "DISH/2014/page_64.pdf-1",
    "DISH/2014/page_64.pdf-2",
    "HOLX/2005/page_27.pdf-2",
}


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    found = 0

    for record in dataset:

        if record["id"] not in FAILED_RECORD_IDS:
            continue

        found += 1
        qa = record["qa"]

        print("\n" + "=" * 75)
        print(f"RECORD: {record['id']}")
        print("=" * 75)

        fields = [
            "question",
            "answer",
            "exe_ans",
            "program",
            "program_re",
            "explanation",
            "steps",
            "gold_inds",
        ]

        for field in fields:

            print(f"\n{field.upper()}:")

            print(
                json.dumps(
                    qa.get(field),
                    indent=2,
                    ensure_ascii=False,
                )
            )

        print("\nFINANCIAL TABLE:")
        print("-" * 75)

        for index, row in enumerate(record["table"]):

            print(
                f"Row {index:02}: "
                f"{json.dumps(row, ensure_ascii=False)}"
            )

        print("\nORIGINAL TABLE:")
        print("-" * 75)

        for index, row in enumerate(
            record.get("table_ori", [])
        ):

            print(
                f"Row {index:02}: "
                f"{json.dumps(row, ensure_ascii=False)}"
            )

    print("\n" + "=" * 75)
    print(f"Records inspected: {found}")
    print("=" * 75)


if __name__ == "__main__":
    main()
