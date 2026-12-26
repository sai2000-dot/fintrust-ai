from collections import defaultdict
from collections.abc import Iterable

from fintrust_ai.retrieval.models import Evidence


class EvidenceIndex:
    """In-memory index for financial evidence."""

    def __init__(self) -> None:

        self._evidence: dict[str, Evidence] = {}

        self._documents: dict[str, list[str]] = defaultdict(list)

    def add(self, evidence: Evidence) -> bool:
        """Add evidence and return True if newly inserted."""

        evidence_id = evidence.evidence_id

        if evidence_id in self._evidence:

            existing = self._evidence[evidence_id]

            if existing == evidence:
                return False

            raise ValueError(
                f"Evidence identifier collision: {evidence_id}"
            )

        self._evidence[evidence_id] = evidence

        self._documents[evidence.document_id].append(
            evidence_id
        )

        return True

    def add_many(
        self,
        evidence_items: Iterable[Evidence],
    ) -> int:
        """Add multiple items and return the number inserted."""

        inserted = 0

        for evidence in evidence_items:

            if self.add(evidence):
                inserted += 1

        return inserted

    def get(
        self,
        evidence_id: str,
    ) -> Evidence | None:
        """Retrieve evidence using its unique identifier."""

        return self._evidence.get(evidence_id)

    def get_document(
        self,
        document_id: str,
    ) -> tuple[Evidence, ...]:
        """Retrieve all indexed evidence for a document."""

        evidence_ids = self._documents.get(
            document_id,
            [],
        )

        return tuple(
            self._evidence[evidence_id]
            for evidence_id in evidence_ids
        )

    def all_evidence(self) -> tuple[Evidence, ...]:
        """Return all unique evidence objects."""

        return tuple(self._evidence.values())

    @property
    def document_count(self) -> int:
        """Return the number of indexed documents."""

        return len(self._documents)

    def __len__(self) -> int:
        """Return the number of unique evidence objects."""

        return len(self._evidence)
