from dataclasses import dataclass

from fintrust_ai.retrieval.bm25 import BM25
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.models import Evidence


@dataclass(frozen=True)
class RetrievalResult:
    """A ranked financial evidence result."""

    evidence: Evidence
    score: float
    rank: int


class BM25Retriever:
    """Document-scoped financial evidence retrieval."""

    def __init__(
        self,
        index: EvidenceIndex,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:

        self.index = index
        self.k1 = k1
        self.b = b

    def retrieve(
        self,
        query: str,
        document_id: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        evidence_items = self.index.get_document(
            document_id
        )

        if not evidence_items:
            return []

        bm25 = BM25(
            evidence_items,
            k1=self.k1,
            b=self.b,
        )

        scores = bm25.score(query)

        candidates = [
            (evidence, score)
            for evidence, score in zip(
                evidence_items,
                scores,
            )
            if score > 0
        ]

        candidates.sort(
            key=lambda item: (
                -item[1],
                item[0].evidence_id,
            )
        )

        return [
            RetrievalResult(
                evidence=evidence,
                score=score,
                rank=rank,
            )
            for rank, (evidence, score) in enumerate(
                candidates[:top_k],
                start=1,
            )
        ]
