import json
from pathlib import Path

from fintrust_ai.retrieval.embeddings import (
    EmbeddingModel,
)
from fintrust_ai.retrieval.hybrid import (
    HybridRetriever,
)
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.metrics import (
    evaluate_retrieval,
)
from fintrust_ai.retrieval.retriever import (
    BM25Retriever,
)
from fintrust_ai.retrieval.semantic import (
    SemanticRetriever,
)
from fintrust_ai.retrieval.table_representation import (
    extract_record_evidence_v2,
)


records = json.loads(
    Path("data/raw/finqa/dev.json").read_text()
)

index = EvidenceIndex()

for record in records:
    index.add_many(
        extract_record_evidence_v2(record)
    )

model = EmbeddingModel()

bm25 = BM25Retriever(index)

semantic = SemanticRetriever(
    index=index,
    model=model,
    cache_dir=(
        "data/processed/embeddings/"
        "dev_v2_bge_small"
    ),
)

hybrid = HybridRetriever(
    bm25=bm25,
    semantic=semantic,
    candidate_k=20,
    rrf_k=60,
)

print("=" * 70)
print("FINTRUST AI - HYBRID RETRIEVAL DEMO")
print("=" * 70)

print("Documents:", index.document_count)
print("Evidence items:", len(index))

for record in records[:3]:

    question = record["qa"]["question"]
    document_id = record["filename"]

    references = {
        f"{document_id}:{key}"
        for key in record["qa"]["gold_inds"]
    }

    query_vector = model.encode_queries(
        [question]
    )[0]

    results = {
        "BM25": bm25.retrieve(
            question,
            document_id,
            top_k=5,
        ),
        "Semantic": semantic.retrieve_by_vector(
            query_vector,
            document_id,
            top_k=5,
        ),
        "Hybrid": hybrid.retrieve_by_vector(
            question,
            query_vector,
            document_id,
            top_k=5,
        ),
    }

    print("\n" + "=" * 70)
    print("Question:", question)
    print("Document:", document_id)
    print("Required evidence:", len(references))

    for method, ranking in results.items():

        ids = [
            result.evidence.evidence_id
            for result in ranking
        ]

        metrics = evaluate_retrieval(
            ids,
            references,
            5,
        )

        print(
            f"\n{method}: "
            f"Recall@5={metrics.recall:.2%} | "
            f"Complete={bool(metrics.complete_recall)}"
        )

        for result in ranking:

            evidence_id = (
                result.evidence.evidence_id
            )

            marker = (
                "[REFERENCE]"
                if evidence_id in references
                else ""
            )

            print(
                f"Rank {result.rank} | "
                f"{result.score:.6f} | "
                f"{evidence_id} {marker}"
            )

    hybrid_ids = [
        result.evidence.evidence_id
        for result in results["Hybrid"]
    ]

    assert len(hybrid_ids) == len(
        set(hybrid_ids)
    )

print("\nDuplicate evidence validation: PASSED")
print("Hybrid retrieval demo completed.")
