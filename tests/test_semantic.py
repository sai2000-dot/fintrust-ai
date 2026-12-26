import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from fintrust_ai.retrieval.embeddings import QUERY_PREFIX
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.models import Evidence
from fintrust_ai.retrieval.semantic import SemanticRetriever


@pytest.fixture
def setup_cache(tmp_path):

    items = [
        Evidence(
            evidence_id="doc1:text_0",
            document_id="doc1",
            source_type="text",
            content="Revenue increased.",
            source_index=0,
        ),
        Evidence(
            evidence_id="doc1:text_1",
            document_id="doc1",
            source_type="text",
            content="Expenses declined.",
            source_index=1,
        ),
        Evidence(
            evidence_id="doc2:text_0",
            document_id="doc2",
            source_type="text",
            content="Sales increased.",
            source_index=0,
        ),
    ]

    index = EvidenceIndex()

    index.add_many(items)

    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    model = SimpleNamespace(
        model_name="test-model",
        dimension=3,
        encode_queries=Mock(
            return_value=np.array(
                [[1.0, 0.0, 0.0]],
                dtype=np.float32,
            )
        ),
    )

    content = json.dumps(
        [
            (item.evidence_id, item.content)
            for item in items
        ],
        ensure_ascii=False,
    ).encode("utf-8")

    metadata = {
        "model_name": "test-model",
        "query_prefix": QUERY_PREFIX,
        "dimension": 3,
        "evidence_ids": [
            item.evidence_id for item in items
        ],
        "evidence_sha256": hashlib.sha256(
            content
        ).hexdigest(),
    }

    np.save(
        tmp_path / "embeddings.npy",
        vectors,
    )

    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata)
    )

    return index, model, tmp_path


@pytest.fixture
def retriever(setup_cache):

    index, model, path = setup_cache

    return SemanticRetriever(
        index, model, path
    )


def test_cache_load(retriever):

    assert retriever.embeddings.shape == (3, 3)


def test_correct_ranking(retriever):

    results = retriever.retrieve_by_vector(
        np.array([1.0, 0.0, 0.0]),
        "doc1",
    )

    assert results[0].evidence.evidence_id == (
        "doc1:text_0"
    )

    assert results[0].score == pytest.approx(1.0)

    assert results[1].score == pytest.approx(0.0)


def test_document_isolation(retriever):

    results = retriever.retrieve_by_vector(
        np.array([1.0, 0.0, 0.0]),
        "doc1",
    )

    assert all(
        result.evidence.document_id == "doc1"
        for result in results
    )


def test_top_k(retriever):

    results = retriever.retrieve_by_vector(
        np.array([1.0, 0.0, 0.0]),
        "doc1",
        top_k=1,
    )

    assert len(results) == 1


def test_unknown_document(retriever):

    assert retriever.retrieve_by_vector(
        np.array([1.0, 0.0, 0.0]),
        "unknown",
    ) == []


def test_query_encoding(retriever):

    results = retriever.retrieve(
        "What was revenue?",
        "doc1",
    )

    retriever.model.encode_queries.assert_called_once_with(
        ["What was revenue?"]
    )

    assert results[0].rank == 1


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5],
)
def test_invalid_top_k(retriever, top_k):

    with pytest.raises(ValueError):

        retriever.retrieve_by_vector(
            np.array([1.0, 0.0, 0.0]),
            "doc1",
            top_k=top_k,
        )


@pytest.mark.parametrize(
    "vector",
    [
        [1.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [np.nan, 0.0, 0.0],
        [np.inf, 0.0, 0.0],
    ],
)
def test_invalid_query_vector(retriever, vector):

    with pytest.raises(ValueError):

        retriever.retrieve_by_vector(
            np.array(vector),
            "doc1",
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "wrong-model"),
        ("dimension", 999),
        ("query_prefix", "wrong-prefix"),
        ("evidence_sha256", "invalid-hash"),
        (
            "evidence_ids",
            ["a", "a", "b"],
        ),
        (
            "evidence_ids",
            ["a", "b", "c"],
        ),
    ],
)
def test_invalid_metadata(
    setup_cache,
    field,
    value,
):

    index, model, path = setup_cache

    metadata_path = path / "metadata.json"

    metadata = json.loads(
        metadata_path.read_text()
    )

    metadata[field] = value

    metadata_path.write_text(
        json.dumps(metadata)
    )

    with pytest.raises(ValueError):
        SemanticRetriever(index, model, path)


@pytest.mark.parametrize(
    "vectors",
    [
        np.zeros((3, 2)),
        np.zeros((3, 3)),
        np.full((3, 3), np.nan),
    ],
)
def test_invalid_cached_vectors(
    setup_cache,
    vectors,
):

    index, model, path = setup_cache

    np.save(
        path / "embeddings.npy",
        vectors,
    )

    with pytest.raises(ValueError):
        SemanticRetriever(index, model, path)
