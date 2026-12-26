from unittest.mock import patch

import numpy as np
import pytest

from fintrust_ai.retrieval.embeddings import (
    EmbeddingModel,
    QUERY_PREFIX,
)


@pytest.fixture
def embedding_model():

    with patch(
        "fintrust_ai.retrieval.embeddings.SentenceTransformer"
    ) as constructor:

        mock = constructor.return_value

        mock.get_embedding_dimension.return_value = 3

        mock.encode.side_effect = (
            lambda texts, **kwargs: np.tile(
                np.array(
                    [1.0, 0.0, 0.0],
                    dtype=np.float32,
                ),
                (len(texts), 1),
            )
        )

        model = EmbeddingModel(device="cpu")

        yield model, mock


def test_embedding_dimension(embedding_model):

    model, _ = embedding_model

    assert model.dimension == 3


def test_document_embedding_shape(embedding_model):

    model, _ = embedding_model

    result = model.encode_documents(
        ["Revenue", "Expenses"]
    )

    assert result.shape == (2, 3)


def test_embedding_dtype(embedding_model):

    model, _ = embedding_model

    result = model.encode_documents(["Revenue"])

    assert result.dtype == np.float32


def test_empty_documents(embedding_model):

    model, mock = embedding_model

    result = model.encode_documents([])

    assert result.shape == (0, 3)

    mock.encode.assert_not_called()


def test_document_without_query_prefix(embedding_model):

    model, mock = embedding_model

    model.encode_documents(["Revenue"])

    assert mock.encode.call_args.args[0] == [
        "Revenue"
    ]


def test_query_prefix(embedding_model):

    model, mock = embedding_model

    model.encode_queries(["What was revenue?"])

    assert mock.encode.call_args.args[0] == [
        QUERY_PREFIX + "What was revenue?"
    ]


def test_normalization_requested(embedding_model):

    model, mock = embedding_model

    model.encode_documents(["Revenue"])

    assert mock.encode.call_args.kwargs[
        "normalize_embeddings"
    ] is True


@pytest.mark.parametrize(
    "invalid",
    ["", "   ", None, 123],
)
def test_invalid_document(embedding_model, invalid):

    model, _ = embedding_model

    with pytest.raises(ValueError):
        model.encode_documents([invalid])


@pytest.mark.parametrize(
    "invalid",
    ["", "   ", None, 123],
)
def test_invalid_query(embedding_model, invalid):

    model, _ = embedding_model

    with pytest.raises(ValueError):
        model.encode_queries([invalid])


def test_invalid_shape(embedding_model):

    model, mock = embedding_model

    mock.encode.side_effect = None

    mock.encode.return_value = np.zeros((1, 2))

    with pytest.raises(ValueError):
        model.encode_documents(["Revenue"])


def test_non_finite_embedding(embedding_model):

    model, mock = embedding_model

    mock.encode.side_effect = None

    mock.encode.return_value = np.array(
        [[np.nan, 0.0, 1.0]]
    )

    with pytest.raises(ValueError):
        model.encode_documents(["Revenue"])


def test_invalid_batch_size():

    with pytest.raises(ValueError):
        EmbeddingModel(batch_size=0)
