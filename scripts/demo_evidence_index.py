from fintrust_ai.retrieval.models import Evidence
from fintrust_ai.retrieval.index import EvidenceIndex


def main():

    index = EvidenceIndex()

    evidence_1 = Evidence(
        evidence_id="apple:text_0",
        document_id="apple",
        source_type="text",
        content="Revenue increased in 2024.",
        source_index=0,
    )

    evidence_2 = Evidence(
        evidence_id="apple:table_1",
        document_id="apple",
        source_type="table",
        content="Revenue; 2024: $150 million",
        source_index=1,
        row_label="Revenue",
        raw_cells=("Revenue", "$150 million"),
    )

    evidence_3 = Evidence(
        evidence_id="microsoft:text_0",
        document_id="microsoft",
        source_type="text",
        content="Operating profit increased.",
        source_index=0,
    )

    print("=" * 60)
    print("FINTRUST AI - EVIDENCE INDEX DEMONSTRATION")
    print("=" * 60)

    print("\n1. INSERT EVIDENCE")

    inserted = index.add_many([
        evidence_1,
        evidence_2,
        evidence_3,
    ])

    print(f"New evidence inserted: {inserted}")
    print(f"Total unique evidence: {len(index)}")
    print(f"Total documents: {index.document_count}")

    print("\n2. DUPLICATE PROTECTION")

    inserted = index.add(evidence_1)

    print(f"Duplicate inserted: {inserted}")
    print(f"Total unique evidence: {len(index)}")

    print("\n3. DIRECT EVIDENCE LOOKUP")

    result = index.get("apple:table_1")

    print(result)

    print("\n4. DOCUMENT LOOKUP")

    for evidence in index.get_document("apple"):

        print(
            f"{evidence.evidence_id}: "
            f"{evidence.content}"
        )

    print("\n5. MISSING EVIDENCE LOOKUP")

    print(index.get("unknown:text_0"))

    print("\n6. MISSING DOCUMENT LOOKUP")

    print(index.get_document("unknown"))

    print("\n7. COLLISION PROTECTION")

    conflicting_evidence = Evidence(
        evidence_id="apple:text_0",
        document_id="apple",
        source_type="text",
        content="Revenue decreased in 2024.",
        source_index=0,
    )

    try:

        index.add(conflicting_evidence)

    except ValueError as error:

        print(f"Correctly rejected: {error}")

    print("\n8. FINAL INDEX STATE")

    print(f"Unique evidence: {len(index)}")
    print(f"Documents: {index.document_count}")
    print(f"Original evidence: {index.get('apple:text_0').content}")


if __name__ == "__main__":
    main()
