import hashlib
import json
from pathlib import Path

import numpy as np

from fintrust_ai.retrieval.embeddings import (
    EmbeddingModel,
    QUERY_PREFIX,
)
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.retriever import RetrievalResult


class SemanticRetriever:
    """Document-scoped semantic evidence retrieval."""

    def __init__(
        self,
        index: EvidenceIndex,
        model: EmbeddingModel,
        cache_dir: str | Path,
    ):

        self.index = index
        self.model = model

        cache_dir = Path(cache_dir)

        self.metadata = json.loads(
            (cache_dir / "metadata.json").read_text(
                encoding="utf-8"
            )
        )

        self.embeddings = np.load(
            cache_dir / "embeddings.npy",
            allow_pickle=False,
        )

        self.evidence_ids = self.metadata[
            "evidence_ids"
        ]

        self._validate_cache()

        self.id_to_position = {
            evidence_id: position
            for position, evidence_id in enumerate(
                self.evidence_ids
            )
        }

    def _validate_cache(self):

        if (
            self.metadata["model_name"]
            != self.model.model_name
        ):
            raise ValueError(
                "Embedding model mismatch."
            )

        if (
            self.metadata["query_prefix"]
            != QUERY_PREFIX
        ):
            raise ValueError(
                "Query prefix mismatch."
            )

        if (
            self.metadata["dimension"]
            != self.model.dimension
        ):
            raise ValueError(
                "Embedding dimension mismatch."
            )

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):
            raise ValueError(
                "Duplicate cached evidence IDs."
            )

        expected_shape = (
            len(self.evidence_ids),
            self.model.dimension,
        )

        if self.embeddings.shape != expected_shape:
            raise ValueError(
                "Invalid embedding matrix shape."
            )

        if not np.isfinite(
            self.embeddings
        ).all():
            raise ValueError(
                "Non-finite cached embeddings."
            )

        norms = np.linalg.norm(
            self.embeddings,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-5,
        ):
            raise ValueError(
                "Cached embeddings are not normalized."
            )

        evidence_items = sorted(
            self.index.all_evidence(),
            key=lambda item: item.evidence_id,
        )

        expected_ids = [
            item.evidence_id
            for item in evidence_items
        ]

        if expected_ids != self.evidence_ids:
            raise ValueError(
                "Cached evidence IDs do not match index."
            )

        content_bytes = json.dumps(
            [
                (item.evidence_id, item.content)
                for item in evidence_items
            ],
            ensure_ascii=False,
        ).encode("utf-8")

        fingerprint = hashlib.sha256(
            content_bytes
        ).hexdigest()

        if (
            fingerprint
            != self.metadata["evidence_sha256"]
        ):
            raise ValueError(
                "Evidence content fingerprint mismatch."
            )

    def retrieve(
        self,
        query: str,
        document_id: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        query_vector = self.model.encode_queries(
            [query]
        )[0]

        return self.retrieve_by_vector(
            query_vector,
            document_id,
            top_k,
        )

    def retrieve_by_vector(
        self,
        query_vector: np.ndarray,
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

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32,
        )

        if query_vector.shape != (
            self.model.dimension,
        ):
            raise ValueError(
                "Invalid query vector shape."
            )

        if not np.isfinite(query_vector).all():
            raise ValueError(
                "Invalid query vector values."
            )

        if not np.isclose(
            np.linalg.norm(query_vector),
            1.0,
            atol=1e-5,
        ):
            raise ValueError(
                "Query vector must be normalized."
            )

        evidence_items = self.index.get_document(
            document_id
        )

        if not evidence_items:
            return []

        positions = [
            self.id_to_position[item.evidence_id]
            for item in evidence_items
        ]

        document_embeddings = self.embeddings[
            positions
        ]

        scores = document_embeddings @ query_vector

        candidates = [
            (evidence, float(score))
            for evidence, score in zip(
                evidence_items,
                scores,
            )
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
