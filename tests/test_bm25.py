from math import log

import pytest

from fintrust_ai.retrieval.bm25 import BM25
from fintrust_ai.retrieval.models import Evidence


def make_evidence(contents):

    return [
        Evidence(
            evidence_id=f"demo:text_{index}",
            document_id="demo",
            source_type="text",
            content=content,
            source_index=index,
        )
        for index, content in enumerate(contents)
    ]


def test_document_count():

    engine = BM25(make_evidence(["revenue", "profit"]))

    assert engine.document_count == 2


def test_document_lengths():

    engine = BM25(
        make_evidence(["revenue increased", "profit"])
    )

    assert engine.document_lengths == [2, 1]


def test_average_document_length():

    engine = BM25(
        make_evidence(["revenue increased", "profit"])
    )

    assert engine.average_document_length == 1.5


def test_term_frequency():

    engine = BM25(
        make_evidence(["revenue revenue profit"])
    )

    assert engine.term_frequencies[0]["revenue"] == 2


def test_document_frequency():

    engine = BM25(
        make_evidence(["revenue revenue", "revenue"])
    )

    assert engine.document_frequencies["revenue"] == 2


def test_idf_calculation():

    engine = BM25(
        make_evidence(["revenue", "profit", "expenses"])
    )

    expected = log(1 + 2.5 / 1.5)

    assert engine.idf_scores["revenue"] == pytest.approx(
        expected
    )


def test_rare_term_has_higher_idf():

    engine = BM25(
        make_evidence([
            "company revenue",
            "company profit",
            "company expenses",
        ])
    )

    assert (
        engine.idf_scores["revenue"]
        > engine.idf_scores["company"]
    )


def test_exact_bm25_score():

    engine = BM25(make_evidence(["revenue"]))

    expected = log(1 + 0.5 / 1.5)

    assert engine.score("revenue")[0] == pytest.approx(
        expected
    )


def test_matching_evidence_scores_higher():

    engine = BM25(
        make_evidence(["annual revenue", "net profit"])
    )

    scores = engine.score("revenue")

    assert scores[0] > scores[1]
    assert scores[1] == 0


def test_unknown_query():

    engine = BM25(make_evidence(["revenue", "profit"]))

    assert engine.score("libor") == [0.0, 0.0]


def test_empty_query():

    engine = BM25(make_evidence(["revenue", "profit"]))

    assert engine.score("") == [0.0, 0.0]


def test_empty_collection():

    engine = BM25([])

    assert engine.document_count == 0
    assert engine.score("revenue") == []


def test_repeated_query_tokens():

    engine = BM25(make_evidence(["revenue"]))

    assert engine.score("revenue") == engine.score(
        "revenue revenue"
    )


def test_invalid_k1():

    with pytest.raises(ValueError):
        BM25([], k1=0)


def test_invalid_b():

    with pytest.raises(ValueError):
        BM25([], b=1.5)
