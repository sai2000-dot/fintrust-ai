
import json
from collections import Counter
from pathlib import Path

from fintrust_ai.retrieval.extractor import extract_record_evidence


DATASET_PATH = Path("data/raw/finqa/train.json")


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    record = dataset[0]

    evidence_items = extract_record_evidence(record)

    counts = Counter(
        evidence.source_type
        for evidence in evidence_items
    )

    print("=" * 70)
    print("FINTRUST AI - EVIDENCE EXTRACTION")
    print("=" * 70)

    print(f"\nRecord ID: {record['id']}")
    print(f"Document ID: {record['filename']}")

    original_text_count = (
        len(record["pre_text"])
        + len(record["post_text"])
    )

    print("\nEXTRACTION STATISTICS")
    print("-" * 70)

    print(f"Original text entries: {original_text_count}")
    print(f"Extracted text evidence: {counts['text']}")
    print(
        f"Filtered text entries: "
        f"{original_text_count - counts['text']}"
    )

    print(f"Original table rows: {len(record['table'])}")
    print(f"Extracted table evidence: {counts['table']}")
    print(f"Total evidence objects: {len(evidence_items)}")

    print("\nEXTRACTED EVIDENCE")
    print("-" * 70)

    for evidence in evidence_items:

        print(f"\nEvidence ID: {evidence.evidence_id}")
        print(f"Source type: {evidence.source_type}")
        print(f"Source index: {evidence.source_index}")
        print(f"Content: {evidence.content}")

        if evidence.source_type == "table":
            print(f"Raw cells: {evidence.raw_cells}")

    print("\nREFERENCE EVIDENCE CHECK")
    print("-" * 70)

    extracted_keys = {
        f"{evidence.source_type}_{evidence.source_index}"
        for evidence in evidence_items
    }

    for gold_key in record["qa"]["gold_inds"]:

        found = gold_key in extracted_keys

        print(f"{gold_key}: {'FOUND' if found else 'MISSING'}")


if __name__ == "__main__":
    main()
