import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from fintrust_ai.retrieval.extractor import (
    extract_record_evidence,
)
from fintrust_ai.retrieval.table_representation import (
    extract_record_evidence_v2,
)
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.retriever import BM25Retriever
from fintrust_ai.retrieval.metrics import evaluate_retrieval


DATA_PATH = Path("data/raw/finqa/dev.json")

K_VALUES = (5, 10)

METRICS = (
    "precision",
    "recall",
    "hit",
    "reciprocal_rank",
    "complete_recall",
)


def classify_question(keys):
    has_text = any(
        key.startswith("text_") for key in keys
    )

    has_table = any(
        key.startswith("table_") for key in keys
    )

    if has_text and has_table:
        return "mixed"

    if has_table:
        return "table_only"

    if has_text:
        return "text_only"

    return "unknown"


def evaluate(records, extractor):

    start = perf_counter()

    index = EvidenceIndex()

    for record in records:
        index.add_many(extractor(record))

    retriever = BM25Retriever(index)

    totals = defaultdict(
        lambda: defaultdict(float)
    )

    skipped = 0

    for record in records:

        document_id = record["filename"]

        results = retriever.retrieve(
            query=record["qa"]["question"],
            document_id=document_id,
            top_k=max(K_VALUES),
        )

        retrieved_ids = [
            result.evidence.evidence_id
            for result in results
        ]

        keys = set(record["qa"]["gold_inds"])

        if not keys:
            skipped += 1
            continue

        references = {
            f"{document_id}:{key}"
            for key in keys
        }

        category = classify_question(keys)

        for k in K_VALUES:

            metrics = evaluate_retrieval(
                retrieved_ids,
                references,
                k,
            )

            for group in ("overall", category):

                totals[group, k]["count"] += 1

                for metric in METRICS:

                    totals[group, k][metric] += (
                        getattr(metrics, metric)
                    )

    averages = {}

    for key, values in totals.items():

        averages[key] = {
            metric: values[metric] / values["count"]
            for metric in METRICS
        }

    return {
        "metrics": averages,
        "evidence_ids": {
            item.evidence_id
            for item in index.all_evidence()
        },
        "documents": index.document_count,
        "skipped": skipped,
        "elapsed": perf_counter() - start,
    }


def main():

    records = json.loads(
        DATA_PATH.read_text(encoding="utf-8")
    )

    print("=" * 75)
    print("FINTRUST AI - TABLE REPRESENTATION COMPARISON")
    print("=" * 75)

    print(f"\nDataset: {DATA_PATH}")
    print(f"Questions: {len(records):,}")

    print("\nEvaluating V1...")

    v1 = evaluate(
        records,
        extract_record_evidence,
    )

    print("Evaluating V2...")

    v2 = evaluate(
        records,
        extract_record_evidence_v2,
    )

    assert v1["evidence_ids"] == v2["evidence_ids"]
    assert v1["documents"] == v2["documents"]
    assert v1["skipped"] == v2["skipped"]

    print("\nEXPERIMENT VALIDATION")
    print("-" * 75)

    print(f"Documents: {v1['documents']:,}")

    print(
        f"Evidence items: "
        f"{len(v1['evidence_ids']):,}"
    )

    print(f"Skipped questions: {v1['skipped']}")
    print("Identical evidence identifiers: PASSED")

    for category in (
        "overall",
        "text_only",
        "table_only",
        "mixed",
    ):

        for k in K_VALUES:

            key = (category, k)

            if key not in v1["metrics"]:
                continue

            print("\n" + "=" * 75)
            print(f"{category.upper()} - TOP-{k}")
            print("=" * 75)

            print(
                f"{'Metric':22}"
                f"{'V1':>12}"
                f"{'V2':>12}"
                f"{'Change (pp)':>16}"
            )

            for metric in METRICS:

                old = v1["metrics"][key][metric]
                new = v2["metrics"][key][metric]

                change = (new - old) * 100

                print(
                    f"{metric:22}"
                    f"{old:>12.2%}"
                    f"{new:>12.2%}"
                    f"{change:>+16.2f}"
                )

    print("\nEXPERIMENT TIME")
    print("-" * 75)

    print(f"V1: {v1['elapsed']:.4f} seconds")
    print(f"V2: {v2['elapsed']:.4f} seconds")

    print("\nComparison completed successfully.")


if __name__ == "__main__":
    main()
