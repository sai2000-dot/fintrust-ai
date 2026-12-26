
import json
from collections import Counter
from pathlib import Path

from fintrust_ai.retrieval.extractor import extract_record_evidence
from fintrust_ai.retrieval.models import Evidence


DATASET_PATH = Path("data/raw/finqa/train.json")


def main():

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    statistics = Counter()

    document_ids = set()

    evidence_registry: dict[str, Evidence] = {}

    collision_examples = []
    missing_reference_examples = []
    extraction_errors = []

    for record in dataset:

        statistics["total_records"] += 1

        document_ids.add(record["filename"])

        try:

            evidence_items = extract_record_evidence(record)

        except (ValueError, TypeError, AttributeError, KeyError) as error:

            statistics["extraction_failed"] += 1

            if len(extraction_errors) < 5:
                extraction_errors.append({
                    "record_id": record["id"],
                    "error": str(error),
                })

            continue

        statistics["extraction_succeeded"] += 1

        for evidence in evidence_items:

            statistics["total_evidence"] += 1
            statistics[f"{evidence.source_type}_evidence"] += 1

            evidence_id = evidence.evidence_id

            if evidence_id not in evidence_registry:

                evidence_registry[evidence_id] = evidence

                statistics["unique_evidence"] += 1

            elif evidence_registry[evidence_id] == evidence:

                statistics["identical_duplicates"] += 1

            else:

                statistics["identifier_collisions"] += 1

                if len(collision_examples) < 5:

                    collision_examples.append({
                        "record_id": record["id"],
                        "evidence_id": evidence_id,
                        "existing_content": (
                            evidence_registry[evidence_id].content
                        ),
                        "new_content": evidence.content,
                    })

        extracted_keys = {
            f"{item.source_type}_{item.source_index}"
            for item in evidence_items
        }

        gold_keys = set(record["qa"]["gold_inds"])

        statistics["total_reference_keys"] += len(gold_keys)

        found_keys = gold_keys & extracted_keys
        missing_keys = gold_keys - extracted_keys

        statistics["reference_keys_found"] += len(found_keys)
        statistics["reference_keys_missing"] += len(missing_keys)

        if missing_keys:

            statistics["records_with_missing_references"] += 1

            if len(missing_reference_examples) < 10:

                missing_reference_examples.append({
                    "record_id": record["id"],
                    "missing_keys": sorted(missing_keys),
                })

    print("=" * 75)
    print("FINTRUST AI - DATASET-WIDE EVIDENCE AUDIT")
    print("=" * 75)

    print(f"\nUnique financial documents: {len(document_ids)}")

    metrics = [
        "total_records",
        "extraction_succeeded",
        "extraction_failed",
        "total_evidence",
        "text_evidence",
        "table_evidence",
        "unique_evidence",
        "identical_duplicates",
        "identifier_collisions",
        "total_reference_keys",
        "reference_keys_found",
        "reference_keys_missing",
        "records_with_missing_references",
    ]

    print("\nAUDIT STATISTICS")
    print("-" * 75)

    for metric in metrics:

        print(f"{metric:35}: {statistics[metric]:,}")

    total_records = statistics["total_records"]

    if total_records:

        success_rate = (
            statistics["extraction_succeeded"]
            / total_records
            * 100
        )

        print(f"\nExtraction success rate: {success_rate:.2f}%")

    total_references = statistics["total_reference_keys"]

    if total_references:

        reference_coverage = (
            statistics["reference_keys_found"]
            / total_references
            * 100
        )

        print(
            f"Reference evidence coverage: "
            f"{reference_coverage:.2f}%"
        )

    sections = [
        ("IDENTIFIER COLLISION EXAMPLES", collision_examples),
        ("MISSING REFERENCE EXAMPLES", missing_reference_examples),
        ("EXTRACTION ERROR EXAMPLES", extraction_errors),
    ]

    for title, examples in sections:

        print(f"\n{title}")
        print("-" * 75)

        if not examples:
            print("None")
            continue

        for example in examples:

            print(
                json.dumps(
                    example,
                    indent=2,
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
