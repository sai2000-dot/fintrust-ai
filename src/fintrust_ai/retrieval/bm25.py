from collections import Counter
from collections.abc import Iterable
from math import isfinite, log1p

from fintrust_ai.retrieval.models import Evidence
from fintrust_ai.retrieval.tokenizer import tokenize


class BM25:
    """BM25 relevance scoring for financial evidence."""

    def __init__(
        self,
        evidence_items: Iterable[Evidence],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:

        if not isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be finite and positive.")

        if not isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self.k1 = k1
        self.b = b

        self.evidence_items = tuple(evidence_items)

        self.tokenized_documents = [
            tokenize(evidence.content)
            for evidence in self.evidence_items
        ]

        self.document_count = len(self.evidence_items)

        self.document_lengths = [
            len(tokens)
            for tokens in self.tokenized_documents
        ]

        self.average_document_length = (
            sum(self.document_lengths) / self.document_count
            if self.document_count
            else 0.0
        )

        self.term_frequencies = [
            Counter(tokens)
            for tokens in self.tokenized_documents
        ]

        self.document_frequencies: Counter[str] = Counter()

        for tokens in self.tokenized_documents:
            self.document_frequencies.update(set(tokens))

        self.idf_scores = {
            term: log1p(
                (self.document_count - df + 0.5)
                / (df + 0.5)
            )
            for term, df in self.document_frequencies.items()
        }

    def score(self, query: str) -> list[float]:
        """Return one BM25 score per evidence item."""

        query_tokens = set(tokenize(query))

        scores = [0.0] * self.document_count

        if not query_tokens or not self.average_document_length:
            return scores

        for index in range(self.document_count):

            frequencies = self.term_frequencies[index]

            document_length = self.document_lengths[index]

            length_normalization = self.k1 * (
                1 - self.b
                + self.b * (
                    document_length
                    / self.average_document_length
                )
            )

            for term in sorted(query_tokens):

                frequency = frequencies[term]

                if frequency == 0:
                    continue

                idf = self.idf_scores[term]

                numerator = frequency * (self.k1 + 1)

                denominator = (
                    frequency + length_normalization
                )

                scores[index] += (
                    idf * numerator / denominator
                )

        return scores
