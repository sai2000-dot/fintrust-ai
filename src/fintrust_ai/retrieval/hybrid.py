from collections import defaultdict
from collections.abc import Sequence
from math import isfinite

import numpy as np

from fintrust_ai.retrieval.retriever import (
    BM25Retriever,
    RetrievalResult,
)
from fintrust_ai.retrieval.semantic import (
    SemanticRetriever,
)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalResult]],
    top_k: int = 10,
    rrf_k: float = 60,
    weights: Sequence[float] | None = None,
) -> list[RetrievalResult]:
    """Combine ranked evidence using weighted RRF."""

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        raise ValueError(
            "top_k must be a positive integer."
        )

    if not isfinite(rrf_k) or rrf_k <= 0:
        raise ValueError(
            "rrf_k must be positive and finite."
        )

    if weights is None:
        weights = [1.0] * len(rankings)

    if len(weights) != len(rankings):
        raise ValueError(
            "Each ranking requires one weight."
        )

    if any(
        not isfinite(weight) or weight < 0
        for weight in weights
    ):
        raise ValueError(
            "Weights must be finite and non-negative."
        )

    if rankings and not any(weights):
        raise ValueError(
            "At least one weight must be positive."
        )

    scores = defaultdict(float)
    evidence_map = {}

    for ranking, weight in zip(rankings, weights):

        if weight == 0:
            continue

        seen = set()

        for rank, result in enumerate(
            ranking,
            start=1,
        ):

            evidence = result.evidence
            evidence_id = evidence.evidence_id

            if evidence_id in seen:
                raise ValueError(
                    "Duplicate evidence within ranking."
                )

            seen.add(evidence_id)

            if (
                evidence_id in evidence_map
                and evidence_map[evidence_id] != evidence
            ):
                raise ValueError(
                    "Conflicting evidence objects."
                )

            evidence_map[evidence_id] = evidence

            scores[evidence_id] += (
                weight / (rrf_k + rank)
            )

    ranked_ids = sorted(
        scores,
        key=lambda evidence_id: (
            -scores[evidence_id],
            evidence_id,
        ),
    )

    return [
        RetrievalResult(
            evidence=evidence_map[evidence_id],
            score=scores[evidence_id],
            rank=rank,
        )
        for rank, evidence_id in enumerate(
            ranked_ids[:top_k],
            start=1,
        )
    ]


class HybridRetriever:
    """Combine BM25 and semantic retrieval."""

    def __init__(
        self,
        bm25: BM25Retriever,
        semantic: SemanticRetriever,
        candidate_k: int = 20,
        rrf_k: float = 10,
        bm25_weight: float = 1.0,
        semantic_weight: float = 2.0,
    ):

        if (
            isinstance(candidate_k, bool)
            or not isinstance(candidate_k, int)
            or candidate_k <= 0
        ):
            raise ValueError(
                "candidate_k must be a positive integer."
            )

        self.bm25 = bm25
        self.semantic = semantic
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        self.weights = [
            bm25_weight,
            semantic_weight,
        ]

    def retrieve(
        self,
        query: str,
        document_id: str,
        top_k: int = 10,
    ) -> list[RetrievalResult]:

        query_vector = (
            self.semantic.model.encode_queries(
                [query]
            )[0]
        )

        return self.retrieve_by_vector(
            query,
            query_vector,
            document_id,
            top_k,
        )

    def retrieve_by_vector(
        self,
        query: str,
        query_vector: np.ndarray,
        document_id: str,
        top_k: int = 10,
    ) -> list[RetrievalResult]:

        if top_k > self.candidate_k:
            raise ValueError(
                "top_k cannot exceed candidate_k."
            )

        keyword_results = self.bm25.retrieve(
            query,
            document_id,
            top_k=self.candidate_k,
        )

        semantic_results = (
            self.semantic.retrieve_by_vector(
                query_vector,
                document_id,
                top_k=self.candidate_k,
            )
        )

        return reciprocal_rank_fusion(
            rankings=[
                keyword_results,
                semantic_results,
            ],
            top_k=top_k,
            rrf_k=self.rrf_k,
            weights=self.weights,
        )
