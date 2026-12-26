from unittest.mock import Mock

import numpy as np
import pytest

from fintrust_ai.retrieval.hybrid import (
    HybridRetriever,
    reciprocal_rank_fusion,
)
from fintrust_ai.retrieval.models import Evidence
from fintrust_ai.retrieval.retriever import RetrievalResult


def make_ranking(*ids):

    return [
        RetrievalResult(
            evidence=Evidence(
                evidence_id=evidence_id,
                document_id="doc",
                source_type="text",
                content=f"Evidence {evidence_id}",
                source_index=0,
            ),
            score=1.0,
            rank=rank,
        )
        for rank, evidence_id in enumerate(
            ids, start=1
        )
    ]


def get_ids(results):

    return [
        result.evidence.evidence_id
        for result in results
    ]


def test_empty_rankings():

    assert reciprocal_rank_fusion([]) == []


def test_single_ranking():

    results = reciprocal_rank_fusion(
        [make_ranking("A", "B", "C")]
    )

    assert get_ids(results) == ["A", "B", "C"]


def test_shared_evidence_rewarded():

    results = reciprocal_rank_fusion([
        make_ranking("A", "B"),
        make_ranking("B", "C"),
    ])

    assert get_ids(results)[0] == "B"


def test_duplicate_evidence_removed():

    results = reciprocal_rank_fusion([
        make_ranking("A", "B"),
        make_ranking("A", "C"),
    ])

    assert len(results) == 3


def test_rrf_score():

    results = reciprocal_rank_fusion(
        [
            make_ranking("A"),
            make_ranking("A"),
        ],
        rrf_k=10,
    )

    assert results[0].score == pytest.approx(
        2 / 11
    )


def test_weighted_rrf_score():

    results = reciprocal_rank_fusion(
        [
            make_ranking("A"),
            make_ranking("A"),
        ],
        rrf_k=10,
        weights=[1.0, 2.0],
    )

    assert results[0].score == pytest.approx(
        3 / 11
    )


def test_semantic_weight_priority():

    results = reciprocal_rank_fusion(
        [
            make_ranking("A"),
            make_ranking("B"),
        ],
        weights=[1.0, 2.0],
    )

    assert get_ids(results) == ["B", "A"]


def test_zero_weight():

    results = reciprocal_rank_fusion(
        [
            make_ranking("A"),
            make_ranking("B"),
        ],
        weights=[0.0, 1.0],
    )

    assert get_ids(results) == ["B"]


def test_deterministic_ties():

    results = reciprocal_rank_fusion([
        make_ranking("B"),
        make_ranking("A"),
    ])

    assert get_ids(results) == ["A", "B"]


def test_top_k():

    results = reciprocal_rank_fusion(
        [make_ranking("A", "B", "C")],
        top_k=2,
    )

    assert len(results) == 2


def test_sequential_ranks():

    results = reciprocal_rank_fusion([
        make_ranking("A", "B"),
        make_ranking("C", "A"),
    ])

    assert [
        result.rank for result in results
    ] == [1, 2, 3]


def test_duplicate_within_ranking():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion([
            make_ranking("A", "A")
        ])


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5],
)
def test_invalid_top_k(top_k):

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            [make_ranking("A")],
            top_k=top_k,
        )


@pytest.mark.parametrize(
    "rrf_k",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_rrf_k(rrf_k):

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            [make_ranking("A")],
            rrf_k=rrf_k,
        )


@pytest.mark.parametrize(
    "weights",
    [
        [1.0],
        [-1.0, 1.0],
        [0.0, 0.0],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
    ],
)
def test_invalid_weights(weights):

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            [
                make_ranking("A"),
                make_ranking("B"),
            ],
            weights=weights,
        )


@pytest.fixture
def hybrid():

    bm25 = Mock()

    semantic = Mock()

    bm25.retrieve.return_value = make_ranking(
        "A", "B"
    )

    semantic.retrieve_by_vector.return_value = (
        make_ranking("B", "C")
    )

    semantic.model.encode_queries.return_value = (
        np.array([[1.0, 0.0, 0.0]])
    )

    return HybridRetriever(
        bm25=bm25,
        semantic=semantic,
        candidate_k=20,
        rrf_k=10,
        bm25_weight=1.0,
        semantic_weight=2.0,
    )


def test_hybrid_retrieve(hybrid):

    results = hybrid.retrieve(
        "Revenue?",
        "doc",
        top_k=3,
    )

    assert get_ids(results)[0] == "B"

    hybrid.semantic.model.encode_queries.assert_called_once()


def test_hybrid_candidate_depth(hybrid):

    hybrid.retrieve("Revenue?", "doc")

    hybrid.bm25.retrieve.assert_called_once_with(
        "Revenue?",
        "doc",
        top_k=20,
    )


def test_hybrid_excessive_top_k(hybrid):

    with pytest.raises(ValueError):

        hybrid.retrieve(
            "Revenue?",
            "doc",
            top_k=21,
        )


def test_invalid_candidate_k():

    with pytest.raises(ValueError):

        HybridRetriever(
            bm25=Mock(),
            semantic=Mock(),
            candidate_k=0,
        )


def test_default_hybrid_configuration():

    retriever = HybridRetriever(
        bm25=Mock(),
        semantic=Mock(),
    )

    assert retriever.candidate_k == 20
    assert retriever.rrf_k == 10
    assert retriever.weights == [1.0, 2.0]
