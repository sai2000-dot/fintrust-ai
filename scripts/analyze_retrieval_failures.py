import json
from collections import defaultdict
from pathlib import Path

from fintrust_ai.retrieval.extractor import (
    extract_record_evidence,
)
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.metrics import evaluate_retrieval
from fintrust_ai.retrieval.retriever import BM25Retriever


DATA_PATH = Path("data/raw/finqa/train.json")

K_VALUES = (5, 10)


def classify_question(reference_keys):

    has_text = any(
        key.startswith("text_")
        for key in reference_keys
    )

    has_table = any(
        key.startswith("table_")
        for key in reference_keys
    )

    if has_text and has_table:
        return "mixed"

    if has_table:
        return "table_only"

    if has_text:
        return "text_only"

    return "unknown"


def main():

    with DATA_PATH.open(encoding="utf-8") as file:
        records = json.load(file)

    index = EvidenceIndex()

    for record in records:
        index.add_many(
            extract_record_evidence(record)
        )

    retriever = BM25Retriever(index)

    statistics = defaultdict(
        lambda: defaultdict(float)
    )

    empty_examples = []

    print("=" * 85)
    print("FINTRUST AI - RETRIEVAL FAILURE ANALYSIS")
    print("=" * 85)

    for record in records:

        document_id = record["filename"]
        question = record["qa"]["question"]

        results = retriever.retrieve(
            query=question,
            document_id=document_id,
            top_k=max(K_VALUES),
        )

        retrieved_ids = [
            result.evidence.evidence_id
            for result in results
        ]

        reference_keys = set(
            record["qa"]["gold_inds"]
        )

        if not reference_keys:
            continue

        reference_ids = {
            f"{document_id}:{key}"
            for key in reference_keys
        }

        category = classify_question(
            reference_keys
        )

        group = statistics[category]

        group["questions"] += 1

        if not retrieved_ids:

            group["empty_retrievals"] += 1

            empty_examples.append({
                "record_id": record["id"],
                "question": question,
                "reference": sorted(reference_keys),
            })

        for k in K_VALUES:

            metrics = evaluate_retrieval(
                retrieved_ids=retrieved_ids,
                reference_ids=reference_ids,
                k=k,
            )

            group[f"recall_{k}"] += metrics.recall

            group[f"hit_{k}"] += metrics.hit

            group[f"complete_{k}"] += (
                metrics.complete_recall
            )

            group[f"misses_{k}"] += (
                metrics.hit == 0
            )

        top_five = results[:5]

        if not any(
            result.evidence.source_type == "table"
            for result in top_five
        ):
            group["no_table_top5"] += 1

        if not any(
            result.evidence.source_type == "text"
            for result in top_five
        ):
            group["no_text_top5"] += 1

    total_questions = sum(
        group["questions"]
        for group in statistics.values()
    )

    print(f"\nEvaluated questions: {int(total_questions):,}")

    for category, group in sorted(
        statistics.items()
    ):

        count = group["questions"]

        print("\n" + "-" * 85)
        print(f"Category: {category}")
        print("-" * 85)

        print(f"Questions: {int(count):,}")

        print(
            "Dataset proportion: "
            f"{count / total_questions:.2%}"
        )

        for k in K_VALUES:

            print(f"\nTop-{k} performance")

            print(
                f"Recall:          "
                f"{group[f'recall_{k}'] / count:.2%}"
            )

            print(
                f"Hit Rate:        "
                f"{group[f'hit_{k}'] / count:.2%}"
            )

            print(
                f"Complete Recall: "
                f"{group[f'complete_{k}'] / count:.2%}"
            )

            print(
                f"Total misses:    "
                f"{int(group[f'misses_{k}']):,}"
            )

        print(
            "\nNo table in Top-5: "
            f"{int(group['no_table_top5']):,} "
            f"({group['no_table_top5'] / count:.2%})"
        )

        print(
            "No text in Top-5:  "
            f"{int(group['no_text_top5']):,} "
            f"({group['no_text_top5'] / count:.2%})"
        )

        print(
            "Empty retrievals:  "
            f"{int(group['empty_retrievals']):,}"
        )

    print("\n" + "=" * 85)
    print("EMPTY RETRIEVAL EXAMPLES")
    print("=" * 85)

    for example in empty_examples[:5]:

        print(f"\nRecord: {example['record_id']}")
        print(f"Question: {example['question']}")
        print(f"Reference: {example['reference']}")

    print("\nFailure analysis completed.")


if __name__ == "__main__":
    main()
