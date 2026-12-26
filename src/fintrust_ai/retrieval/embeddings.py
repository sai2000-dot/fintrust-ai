from collections.abc import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)


class EmbeddingModel:
    """Local embedding model for financial retrieval."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str | None = None,
        batch_size: int = 32,
    ):

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive."
            )

        self.model_name = model_name
        self.batch_size = batch_size

        self.device = device or (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        self.model = SentenceTransformer(
            model_name,
            device=self.device,
        )

        self.dimension = (
            self.model.get_embedding_dimension()
        )

    def _encode(
        self,
        texts: Sequence[str],
        show_progress: bool = False,
    ) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        if any(
            not isinstance(text, str)
            or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Embedding inputs must be non-empty strings."
            )

        embeddings = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        expected_shape = (
            len(texts),
            self.dimension,
        )

        if embeddings.shape != expected_shape:
            raise ValueError(
                f"Unexpected embedding shape: "
                f"{embeddings.shape}"
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Non-finite embedding values detected."
            )

        return embeddings

    def encode_documents(
        self,
        texts: Sequence[str],
        show_progress: bool = False,
    ) -> np.ndarray:

        return self._encode(
            texts,
            show_progress=show_progress,
        )

    def encode_queries(
        self,
        queries: Sequence[str],
        show_progress: bool = False,
    ) -> np.ndarray:

        if any(
            not isinstance(query, str)
            or not query.strip()
            for query in queries
        ):
            raise ValueError(
                "Queries must be non-empty strings."
            )

        prepared_queries = [
            QUERY_PREFIX + query
            for query in queries
        ]

        return self._encode(
            prepared_queries,
            show_progress=show_progress,
        )
