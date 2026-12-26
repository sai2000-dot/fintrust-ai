import pytest

from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.models import Evidence


def make_evidence(
    document_id="apple",
    source_index=0,
    content="Revenue increased.",
):
    """Create sample evidence for testing."""

    return Evidence(
        evidence_id=f"{document_id}:text_{source_index}",
        document_id=document_id,
        source_type="text",
        content=content,
        source_index=source_index,
    )


def test_empty_index():
    index = EvidenceIndex()

    assert len(index) == 0
    assert index.document_count == 0
    assert index.all_evidence() == ()


def test_add_evidence():
    index = EvidenceIndex()
    evidence = make_evidence()

    assert index.add(evidence) is True
    assert len(index) == 1
    assert index.document_count == 1


def test_add_identical_duplicate():
    index = EvidenceIndex()

    index.add(make_evidence())

    assert index.add(make_evidence()) is False
    assert len(index) == 1


def test_identifier_collision():
    index = EvidenceIndex()

    index.add(make_evidence())

    conflicting = make_evidence(
        content="Revenue decreased."
    )

    with pytest.raises(
        ValueError,
        match="Evidence identifier collision",
    ):
        index.add(conflicting)


def test_collision_preserves_original():
    index = EvidenceIndex()
    original = make_evidence()

    index.add(original)

    with pytest.raises(ValueError):
        index.add(
            make_evidence(content="Incorrect revenue.")
        )

    assert index.get(original.evidence_id) == original
    assert len(index) == 1
    assert index.document_count == 1
    assert index.get_document("apple") == (original,)


def test_add_many():
    index = EvidenceIndex()

    items = [
        make_evidence(source_index=0),
        make_evidence(source_index=1),
        make_evidence(document_id="microsoft"),
    ]

    assert index.add_many(items) == 3
    assert len(index) == 3
    assert index.document_count == 2


def test_add_many_with_duplicates():
    index = EvidenceIndex()

    items = [
        make_evidence(source_index=0),
        make_evidence(source_index=0),
        make_evidence(source_index=1),
    ]

    assert index.add_many(items) == 2
    assert len(index) == 2


def test_add_many_empty():
    index = EvidenceIndex()

    assert index.add_many([]) == 0
    assert len(index) == 0


def test_get_existing_evidence():
    index = EvidenceIndex()
    evidence = make_evidence()

    index.add(evidence)

    assert index.get("apple:text_0") == evidence


def test_get_missing_evidence():
    index = EvidenceIndex()

    assert index.get("unknown:text_0") is None


def test_get_document():
    index = EvidenceIndex()

    first = make_evidence(source_index=0)
    second = make_evidence(source_index=1)

    index.add_many([
        first,
        second,
        make_evidence(document_id="microsoft"),
    ])

    assert index.get_document("apple") == (
        first,
        second,
    )


def test_get_missing_document():
    index = EvidenceIndex()

    assert index.get_document("unknown") == ()
    assert index.document_count == 0


def test_all_evidence():
    index = EvidenceIndex()

    first = make_evidence()
    second = make_evidence(document_id="microsoft")

    index.add_many([first, second])

    assert index.all_evidence() == (first, second)


def test_document_count():
    index = EvidenceIndex()

    index.add_many([
        make_evidence(source_index=0),
        make_evidence(source_index=1),
        make_evidence(document_id="microsoft"),
        make_evidence(document_id="google"),
    ])

    assert len(index) == 4
    assert index.document_count == 3


def test_duplicate_not_added_to_document():
    index = EvidenceIndex()
    evidence = make_evidence()

    index.add(evidence)
    index.add(evidence)

    assert index.get_document("apple") == (evidence,)


def test_document_isolation():
    index = EvidenceIndex()

    apple = make_evidence(document_id="apple")
    microsoft = make_evidence(document_id="microsoft")

    index.add_many([apple, microsoft])

    assert index.get_document("apple") == (apple,)
    assert index.get_document("microsoft") == (microsoft,)


def test_add_many_accepts_generator():
    index = EvidenceIndex()

    items = (
        make_evidence(source_index=i)
        for i in range(5)
    )

    assert index.add_many(items) == 5
    assert len(index) == 5


def test_table_evidence_storage():
    index = EvidenceIndex()

    evidence = Evidence(
        evidence_id="apple:table_1",
        document_id="apple",
        source_type="table",
        content="Revenue; 2024: $150 million",
        source_index=1,
        row_label="Revenue",
        raw_cells=("Revenue", "$150 million"),
    )

    index.add(evidence)

    result = index.get("apple:table_1")

    assert result == evidence
    assert result.source_type == "table"
    assert result.raw_cells == (
        "Revenue",
        "$150 million",
    )
