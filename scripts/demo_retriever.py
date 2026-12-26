import json
from pathlib import Path
from time import perf_counter

from fintrust_ai.retrieval.extractor import (
    extract_record_evidence,
)
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.retriever import BM25Retriever


DATA_PATH = Path("data/raw/finqa/train.json")


def main():

    with DATA_PATH.open(encoding="utf-8") as file:
        records = json.load(file)

    record = records[0]

    document_id = record["filename"]
    question = record["qa"]["question"]

    index = EvidenceIndex()

    index.add_many(
        extract_record_evidence(record)
    )

    retriever = BM25Retriever(index)

    print("=" * 75)
    print("FINTRUST AI - FINANCIAL EVIDENCE RETRIEVAL")
    print("=" * 75)

    print(f"\nDocument: {document_id}")
    print(f"Available evidence: {len(index)}")
    print(f"Question: {question}")

    start = perf_counter()

    results = retriever.retrieve(
        query=question,
        document_id=document_id,
        top_k=5,
    )

    elapsed = perf_counter() - start

    print(f"\nRetrieved evidence: {len(results)}")
    print(f"Retrieval time: {elapsed:.6f} seconds")

    for result in results:

        evidence = result.evidence

        print("\n" + "-" * 75)
        print(f"Rank: {result.rank}")
        print(f"BM25 score: {result.score:.4f}")
        print(f"Evidence ID: {evidence.evidence_id}")
        print(f"Source type: {evidence.source_type}")
        print(f"Content: {evidence.content}")

    print("\n" + "=" * 75)
    print("REFERENCE EVIDENCE COMPARISON")
    print("=" * 75)

    gold_keys = set(record["qa"]["gold_inds"])

    retrieved_keys = {
        result.evidence.evidence_id.rsplit(":", 1)[-1]
        for result in results
    }

    matched_keys = gold_keys & retrieved_keys

    print(f"Reference evidence: {sorted(gold_keys)}")
    print(f"Retrieved evidence: {sorted(retrieved_keys)}")
    print(f"Matched evidence: {sorted(matched_keys)}")

    print(
        "Reference evidence retrieved: "
        f"{bool(matched_keys)}"
    )


if __name__ == "__main__":
    main()
