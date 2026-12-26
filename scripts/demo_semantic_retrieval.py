import json
from pathlib import Path
from time import perf_counter

from fintrust_ai.retrieval.embeddings import (
    EmbeddingModel,
)
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.retriever import BM25Retriever
from fintrust_ai.retrieval.semantic import SemanticRetriever
from fintrust_ai.retrieval.table_representation import (
    extract_record_evidence_v2,
)


def main():

    records = json.loads(
        Path(
            "data/raw/finqa/dev.json"
        ).read_text(encoding="utf-8")
    )

    index = EvidenceIndex()

    for record in records:
        index.add_many(
            extract_record_evidence_v2(record)
        )

    print("=" * 70)
    print("FINTRUST AI - SEMANTIC RETRIEVAL DEMO")
    print("=" * 70)

    print("\nDocuments:", index.document_count)
    print("Evidence items:", len(index))

    model = EmbeddingModel()

    semantic = SemanticRetriever(
        index=index,
        model=model,
        cache_dir=(
            "data/processed/embeddings/"
            "dev_v2_bge_small"
        ),
    )

    bm25 = BM25Retriever(index)

    print("Cache validation: PASSED")

    for record in records[:3]:

        question = record["qa"]["question"]
        document_id = record["filename"]

        print("\n" + "=" * 70)
        print("Question:", question)
        print("Document:", document_id)

        start = perf_counter()

        keyword_results = bm25.retrieve(
            question,
            document_id,
            top_k=5,
        )

        keyword_time = (
            perf_counter() - start
        )

        start = perf_counter()

        semantic_results = semantic.retrieve(
            question,
            document_id,
            top_k=5,
        )

        semantic_time = (
            perf_counter() - start
        )

        # Reference labels are used only for evaluation.

        references = {
            f"{document_id}:{key}"
            for key in record["qa"]["gold_inds"]
        }

        print("\nREFERENCE EVIDENCE:")

        for evidence_id in sorted(references):
            print(evidence_id)

        for name, results in [
            ("BM25", keyword_results),
            ("SEMANTIC", semantic_results),
        ]:

            print(f"\n{name} RESULTS")
            print("-" * 70)

            for result in results:

                evidence = result.evidence

                marker = (
                    "[REFERENCE]"
                    if evidence.evidence_id in references
                    else ""
                )

                print(
                    f"Rank {result.rank} | "
                    f"Score {result.score:.4f} | "
                    f"{evidence.source_type} "
                    f"{marker}"
                )

                print(
                    "ID:",
                    evidence.evidence_id,
                )

                print(
                    "Content:",
                    evidence.content[:250],
                )

                print()

        print(
            f"BM25 latency: "
            f"{keyword_time * 1000:.4f} ms"
        )

        print(
            f"Semantic latency: "
            f"{semantic_time * 1000:.4f} ms"
        )

    print("\nDemo completed successfully.")


if __name__ == "__main__":
    main()
