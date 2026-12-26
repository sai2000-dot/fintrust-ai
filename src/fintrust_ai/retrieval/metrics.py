from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalMetrics:
    """Evaluation metrics for one retrieval query."""

    k: int
    retrieved_count: int
    relevant_count: int
    reference_count: int
    precision: float
    recall: float
    hit: float
    reciprocal_rank: float
    complete_recall: float


def evaluate_retrieval(
    retrieved_ids: Sequence[str],
    reference_ids: set[str],
    k: int = 5,
) -> RetrievalMetrics:
    """Evaluate ranked evidence against reference IDs."""

    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or k <= 0
    ):
        raise ValueError("k must be a positive integer.")

    if not reference_ids:
        raise ValueError("Reference evidence cannot be empty.")

    top_results = list(retrieved_ids[:k])

    if len(top_results) != len(set(top_results)):
        raise ValueError("Duplicate retrieved evidence IDs.")

    matched_ids = set(top_results) & reference_ids

    relevant_count = len(matched_ids)

    reference_count = len(reference_ids)

    precision = relevant_count / k

    recall = relevant_count / reference_count

    hit = float(relevant_count > 0)

    reciprocal_rank = 0.0

    for rank, evidence_id in enumerate(
        top_results,
        start=1,
    ):
        if evidence_id in reference_ids:
            reciprocal_rank = 1.0 / rank
            break

    complete_recall = float(
        relevant_count == reference_count
    )

    return RetrievalMetrics(
        k=k,
        retrieved_count=len(top_results),
        relevant_count=relevant_count,
        reference_count=reference_count,
        precision=precision,
        recall=recall,
        hit=hit,
        reciprocal_rank=reciprocal_rank,
        complete_recall=complete_recall,
    )
