import pytest

from fintrust_ai.retrieval.metrics import evaluate_retrieval


def test_precision():

    result = evaluate_retrieval(
        ["B", "A", "D", "C", "E"],
        {"A", "C", "F"},
        k=5,
    )

    assert result.precision == pytest.approx(0.4)


def test_recall():

    result = evaluate_retrieval(
        ["B", "A", "D", "C", "E"],
        {"A", "C", "F"},
        k=5,
    )

    assert result.recall == pytest.approx(2 / 3)


def test_hit():

    result = evaluate_retrieval(
        ["B", "A"], {"A", "C"}, k=2
    )

    assert result.hit == 1.0


def test_reciprocal_rank():

    result = evaluate_retrieval(
        ["B", "D", "A"], {"A"}, k=3
    )

    assert result.reciprocal_rank == pytest.approx(1 / 3)


def test_first_rank_match():

    result = evaluate_retrieval(
        ["A", "B"], {"A"}, k=2
    )

    assert result.reciprocal_rank == 1.0


def test_complete_recall():

    result = evaluate_retrieval(
        ["A", "C", "F"], {"A", "C", "F"}, k=3
    )

    assert result.complete_recall == 1.0


def test_incomplete_recall():

    result = evaluate_retrieval(
        ["A", "C"], {"A", "C", "F"}, k=3
    )

    assert result.complete_recall == 0.0


def test_perfect_retrieval():

    result = evaluate_retrieval(
        ["A", "B", "C"], {"A", "B", "C"}, k=3
    )

    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.hit == 1.0
    assert result.reciprocal_rank == 1.0
    assert result.complete_recall == 1.0


def test_no_relevant_evidence():

    result = evaluate_retrieval(
        ["B", "D"], {"A", "C"}, k=2
    )

    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.hit == 0.0
    assert result.reciprocal_rank == 0.0
    assert result.complete_recall == 0.0


def test_empty_retrieval():

    result = evaluate_retrieval([], {"A"}, k=5)

    assert result.retrieved_count == 0
    assert result.relevant_count == 0
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.hit == 0.0
    assert result.reciprocal_rank == 0.0
    assert result.complete_recall == 0.0


def test_fewer_than_k_results():

    result = evaluate_retrieval(
        ["A", "C"], {"A", "C"}, k=5
    )

    assert result.retrieved_count == 2
    assert result.precision == pytest.approx(0.4)
    assert result.recall == 1.0


def test_top_k_truncation():

    result = evaluate_retrieval(
        ["B", "D", "A"], {"A"}, k=2
    )

    assert result.retrieved_count == 2
    assert result.relevant_count == 0
    assert result.hit == 0.0


def test_k_equals_one():

    result = evaluate_retrieval(
        ["A", "B"], {"A", "B"}, k=1
    )

    assert result.precision == 1.0
    assert result.recall == 0.5
    assert result.complete_recall == 0.0


def test_result_metadata():

    result = evaluate_retrieval(
        ["A", "B", "D"], {"A", "C"}, k=3
    )

    assert result.k == 3
    assert result.retrieved_count == 3
    assert result.relevant_count == 1
    assert result.reference_count == 2


def test_duplicate_retrieved_ids():

    with pytest.raises(
        ValueError,
        match="Duplicate retrieved evidence IDs",
    ):
        evaluate_retrieval(
            ["A", "A"], {"A"}, k=2
        )


def test_empty_reference_ids():

    with pytest.raises(
        ValueError,
        match="Reference evidence cannot be empty",
    ):
        evaluate_retrieval(["A"], set(), k=1)


@pytest.mark.parametrize(
    "invalid_k",
    [0, -1, True, 2.5, "5"],
)
def test_invalid_k(invalid_k):

    with pytest.raises(
        ValueError,
        match="k must be a positive integer",
    ):
        evaluate_retrieval(
            ["A"], {"A"}, k=invalid_k
        )
