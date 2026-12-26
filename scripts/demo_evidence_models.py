
from fintrust_ai.retrieval.models import Evidence


def main():

    print("=" * 65)
    print("FINTRUST AI - FINANCIAL EVIDENCE MODELS")
    print("=" * 65)

    text_evidence = Evidence(
        evidence_id="example_report:text_0",
        document_id="example_report",
        source_type="text",
        content="Revenue increased to $150 million in 2024.",
        source_index=0,
    )

    table_evidence = Evidence(
        evidence_id="example_report:table_1",
        document_id="example_report",
        source_type="table",
        content=(
            "Revenue in 2023 was $100 million; "
            "revenue in 2024 was $150 million."
        ),
        source_index=1,
        row_label="revenue",
        raw_cells=("revenue", "100", "150"),
    )

    for evidence in [text_evidence, table_evidence]:

        print("\n" + "-" * 65)
        print(f"Evidence ID: {evidence.evidence_id}")
        print(f"Document ID: {evidence.document_id}")
        print(f"Source type: {evidence.source_type}")
        print(f"Content: {evidence.content}")
        print(f"Source index: {evidence.source_index}")
        print(f"Row label: {evidence.row_label}")
        print(f"Raw cells: {evidence.raw_cells}")

    print("\n" + "=" * 65)
    print("INVALID EVIDENCE TEST")
    print("=" * 65)

    try:

        Evidence(
            evidence_id="example_report:text_2",
            document_id="example_report",
            source_type="text",
            content="",
            source_index=2,
        )

    except ValueError as error:

        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()
