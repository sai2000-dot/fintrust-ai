import pytest

from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.models import Evidence
from fintrust_ai.retrieval.retriever import BM25Retriever


def make_evidence(document_id, source_index, content):

    return Evidence(
        evidence_id=f"{document_id}:text_{source_index}",
        document_id=document_id,
        source_type="text",
        content=content,
        source_index=source_index,
    )


@pytest.fixture
def retriever():

    index = EvidenceIndex()

    index.add_many([
        make_evidence(
            "apple", 0,
            "Revenue increased during 2024."
        ),
        make_evidence(
            "apple", 1,
            "Revenue reached 150 million."
        ),
        make_evidence(
            "apple", 2,
            "Operating expenses declined."
        ),
        make_evidence(
            "microsoft", 0,
            "Revenue reached 200 million."
        ),
    ])

    return BM25Retriever(index)


def test_retrieve_matching_evidence(retriever):

    results = retriever.retrieve("revenue", "apple")

    assert len(results) == 2


def test_top_k_limit(retriever):

    results = retriever.retrieve(
        "revenue", "apple", top_k=1
    )

    assert len(results) == 1


def test_top_k_exceeds_matches(retriever):

    results = retriever.retrieve(
        "revenue", "apple", top_k=100
    )

    assert len(results) == 2


def test_document_isolation(retriever):

    results = retriever.retrieve("revenue", "apple")

    assert all(
        result.evidence.document_id == "apple"
        for result in results
    )


def test_missing_document(retriever):

    assert retriever.retrieve("revenue", "unknown") == []


def test_unknown_query(retriever):

    assert retriever.retrieve("libor", "apple") == []


def test_empty_query(retriever):

    assert retriever.retrieve("", "apple") == []


def test_positive_scores_only(retriever):

    results = retriever.retrieve("revenue", "apple")

    assert results
    assert all(result.score > 0 for result in results)


def test_descending_score_order(retriever):

    results = retriever.retrieve(
        "revenue increased", "apple"
    )

    scores = [result.score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_sequential_ranks(retriever):

    results = retriever.retrieve("revenue", "apple")

    assert [result.rank for result in results] == [1, 2]


def test_evidence_id_preserved(retriever):

    results = retriever.retrieve("expenses", "apple")

    assert results[0].evidence.evidence_id == "apple:text_2"


def test_original_content_preserved(retriever):

    results = retriever.retrieve("expenses", "apple")

    assert (
        results[0].evidence.content
        == "Operating expenses declined."
    )


def test_invalid_top_k_zero(retriever):

    with pytest.raises(ValueError):
        retriever.retrieve("revenue", "apple", top_k=0)


def test_invalid_top_k_boolean(retriever):

    with pytest.raises(ValueError):
        retriever.retrieve("revenue", "apple", top_k=True)


def test_deterministic_tie_breaking():

    index = EvidenceIndex()

    index.add_many([
        make_evidence("apple", 1, "Revenue increased."),
        make_evidence("apple", 0, "Revenue increased."),
    ])

    engine = BM25Retriever(index)

    results = engine.retrieve("revenue", "apple")

    assert [
        result.evidence.evidence_id
        for result in results
    ] == [
        "apple:text_0",
        "apple:text_1",
    ]
