from fintrust_ai.retrieval.bm25 import BM25
from fintrust_ai.retrieval.models import Evidence


contents = [
    "Revenue increased. Total revenue reached $150 million. Revenue growth was strong.",
    "Revenue was $100 million.",
    "Operating expenses increased during 2024.",
]

evidence_items = [
    Evidence(
        evidence_id=f"demo:text_{index}",
        document_id="demo",
        source_type="text",
        content=content,
        source_index=index,
    )
    for index, content in enumerate(contents)
]

bm25 = BM25(evidence_items)

print("=" * 65)
print("FINTRUST AI - BM25 SCORING")
print("=" * 65)

print(f"\nTotal evidence: {bm25.document_count}")
print(f"Document lengths: {bm25.document_lengths}")

print(
    "Average document length: "
    f"{bm25.average_document_length:.4f}"
)

print(f"k1: {bm25.k1}")
print(f"b: {bm25.b}")

queries = [
    "revenue",
    "operating expenses",
    "revenue increased",
    "libor",
    "",
]

for query in queries:

    print(f"\nQuery: {query!r}")
    print("-" * 65)

    scores = bm25.score(query)

    for evidence, score in zip(evidence_items, scores):

        print(f"\nEvidence ID: {evidence.evidence_id}")
        print(f"Content: {evidence.content}")
        print(f"BM25 score: {score:.4f}")
