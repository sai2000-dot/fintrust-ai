import json
from pathlib import Path
from time import perf_counter

from fintrust_ai.retrieval.extractor import (
    extract_record_evidence,
)
from fintrust_ai.retrieval.index import EvidenceIndex


DATA_PATH = Path("data/raw/finqa/train.json")


def main():

    print("=" * 75)
    print("FINTRUST AI - FULL DATASET INDEXING")
    print("=" * 75)

    start = perf_counter()

    with DATA_PATH.open(encoding="utf-8") as file:
        records = json.load(file)

    load_time = perf_counter() - start

    index = EvidenceIndex()

    total_extracted = 0
    total_inserted = 0

    indexing_start = perf_counter()

    for record in records:

        evidence_items = extract_record_evidence(record)

        total_extracted += len(evidence_items)

        inserted = index.add_many(evidence_items)

        total_inserted += inserted

    indexing_time = perf_counter() - indexing_start

    duplicates = total_extracted - total_inserted

    print("\nINDEXING STATISTICS")
    print("-" * 75)

    print(f"Total records:          {len(records):,}")
    print(f"Extracted evidence:     {total_extracted:,}")
    print(f"Unique evidence:        {len(index):,}")
    print(f"Duplicates skipped:     {duplicates:,}")
    print(f"Indexed documents:      {index.document_count:,}")

    print("\nPERFORMANCE")
    print("-" * 75)

    print(f"Dataset loading time:   {load_time:.4f} seconds")
    print(f"Indexing time:          {indexing_time:.4f} seconds")
    print(f"Total elapsed time:     {perf_counter() - start:.4f} seconds")

    print("\nDOCUMENT LOOKUP")
    print("-" * 75)

    document_id = records[0]["filename"]

    document_evidence = index.get_document(document_id)

    print(f"Document: {document_id}")
    print(f"Evidence count: {len(document_evidence)}")

    for evidence in document_evidence[:5]:

        print(f"\nID: {evidence.evidence_id}")
        print(f"Type: {evidence.source_type}")
        print(f"Content: {evidence.content}")

    print("\nDIRECT EVIDENCE LOOKUP")
    print("-" * 75)

    evidence_id = f"{document_id}:text_1"

    result = index.get(evidence_id)

    if result is not None:
        print(f"ID: {result.evidence_id}")
        print(f"Content: {result.content}")
    else:
        print("Evidence not found.")

    print("\nINDEX VALIDATION")
    print("-" * 75)

    assert len(index) == total_inserted

    assert total_extracted == len(index) + duplicates

    assert len(index.all_evidence()) == len(index)

    assert index.document_count == len({
        record["filename"]
        for record in records
    })

    assert all(
        evidence.document_id == document_id
        for evidence in document_evidence
    )

    assert result is not None

    print("All index validation checks passed.")


if __name__ == "__main__":
    main()
