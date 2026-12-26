
import json
from collections import Counter
from pathlib import Path

from fintrust_ai.retrieval.extractor import (
    extract_record_evidence,
    is_meaningful_text,
)


DATASET_PATH = Path("data/raw/finqa/train.json")


def inspect_missing_key(record, key):

    source_type, index_text = key.rsplit("_", 1)

    index = int(index_text)

    if source_type == "text":

        all_text = (
            record["pre_text"]
            + record["post_text"]
        )

        if not 0 <= index < len(all_text):
            return "text_index_out_of_range", None

        content = all_text[index]

        if not is_meaningful_text(content):
            return "filtered_text", content

        return "unknown_text_issue", content

    if source_type == "table":

        table = record["table"]

        if not 0 <= index < len(table):
            return "table_index_out_of_range", None

        row = table[index]

        if index == 0:
            return "skipped_first_row", row

        if len(row) < 2:
            return "insufficient_table_cells", row

        if not is_meaningful_text(row[0]):
            return "filtered_row_label", row

        return "unknown_table_issue", row

    return "unknown_source_type", None


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    categories = Counter()
    missing_key_counts = Counter()
    examples = []

    for record in dataset:

        evidence_items = extract_record_evidence(record)

        extracted_keys = {
            f"{item.source_type}_{item.source_index}"
            for item in evidence_items
        }

        gold_evidence = record["qa"]["gold_inds"]

        missing_keys = (
            set(gold_evidence) - extracted_keys
        )

        for key in sorted(missing_keys):

            category, source_content = inspect_missing_key(
                record,
                key,
            )

            categories[category] += 1
            missing_key_counts[key] += 1

            examples.append({
                "record_id": record["id"],
                "question": record["qa"]["question"],
                "missing_key": key,
                "category": category,
                "source_content": source_content,
                "reference_content": gold_evidence[key],
            })

    print("=" * 75)
    print("FINTRUST AI - MISSING EVIDENCE INVESTIGATION")
    print("=" * 75)

    print(f"\nTotal missing references: {len(examples)}")

    print("\nFAILURE CATEGORIES")
    print("-" * 75)

    for category, count in categories.most_common():

        print(f"{category:35}: {count}")

    print("\nMISSING KEY DISTRIBUTION")
    print("-" * 75)

    for key, count in missing_key_counts.most_common():

        print(f"{key:35}: {count}")

    print("\nREPRESENTATIVE EXAMPLES")
    print("-" * 75)

    printed_categories = Counter()

    for example in examples:

        category = example["category"]

        if printed_categories[category] >= 3:
            continue

        print(
            json.dumps(
                example,
                indent=2,
                ensure_ascii=False,
            )
        )

        printed_categories[category] += 1


if __name__ == "__main__":
    main()
