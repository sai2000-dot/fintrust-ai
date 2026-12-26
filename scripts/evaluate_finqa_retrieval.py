import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from fintrust_ai.retrieval.extractor import (
    extract_record_evidence,
)
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.metrics import evaluate_retrieval
from fintrust_ai.retrieval.retriever import BM25Retriever


DATA_PATH = Path("data/raw/finqa/train.json")

K_VALUES = (1, 3, 5, 10)

METRIC_NAMES = (
    "precision",
    "recall",
    "hit",
    "reciprocal_rank",
    "complete_recall",
)


def main():

    total_start = perf_counter()

    print("=" * 85)
    print("FINTRUST AI - FINQA BM25 RETRIEVAL BASELINE")
    print("=" * 85)

    # 1. Load the dataset.

    with DATA_PATH.open(encoding="utf-8") as file:
        records = json.load(file)

    print(f"\nDataset: {DATA_PATH}")
    print(f"Total questions: {len(records):,}")

    # 2. Build the evidence index.

    print("\nBuilding evidence index...")

    index_start = perf_counter()

    index = EvidenceIndex()

    for record in records:

        index.add_many(
            extract_record_evidence(record)
        )

    indexing_time = perf_counter() - index_start

    print(f"Indexed documents: {index.document_count:,}")
    print(f"Unique evidence: {len(index):,}")
    print(f"Indexing time: {indexing_time:.4f} seconds")

    retriever = BM25Retriever(index)

    # 3. Prepare evaluation storage.

    metric_totals = {
        k: {
            name: 0.0
            for name in METRIC_NAMES
        }
        for k in K_VALUES
    }

    latencies = []

    evaluated_questions = 0
    skipped_questions = 0
    empty_retrievals = 0

    total_reference_items = 0
    available_reference_items = 0

    recall_ceiling_total = 0.0
    fully_available_questions = 0

    failure_examples = []

    # 4. Evaluate each financial question.

    print("\nEvaluating questions...")

    evaluation_start = perf_counter()

    for position, record in enumerate(records, start=1):

        document_id = record["filename"]
        question = record["qa"]["question"]

        start = perf_counter()

        results = retriever.retrieve(
            query=question,
            document_id=document_id,
            top_k=max(K_VALUES),
        )

        elapsed = perf_counter() - start

        retrieved_ids = [
            result.evidence.evidence_id
            for result in results
        ]

        # Access reference labels only after retrieval.

        reference_ids = {
            f"{document_id}:{key}"
            for key in record["qa"]["gold_inds"]
        }

        if not reference_ids:

            skipped_questions += 1
            continue

        evaluated_questions += 1

        latencies.append(elapsed)

        if not retrieved_ids:
            empty_retrievals += 1

        # 5. Measure reference availability.

        total_reference_items += len(reference_ids)

        available_ids = {
            evidence_id
            for evidence_id in reference_ids
            if index.get(evidence_id) is not None
        }

        available_reference_items += len(available_ids)

        recall_ceiling_total += (
            len(available_ids) / len(reference_ids)
        )

        if available_ids == reference_ids:
            fully_available_questions += 1

        # 6. Evaluate different retrieval limits.

        for k in K_VALUES:

            metrics = evaluate_retrieval(
                retrieved_ids=retrieved_ids,
                reference_ids=reference_ids,
                k=k,
            )

            for name in METRIC_NAMES:

                metric_totals[k][name] += getattr(
                    metrics,
                    name,
                )

        # 7. Collect examples where Top-5 misses
        # every reference evidence item.

        top_five = set(retrieved_ids[:5])

        if (
            not top_five.intersection(reference_ids)
            and len(failure_examples) < 5
        ):

            failure_examples.append({
                "record_id": record["id"],
                "question": question,
                "reference_ids": sorted(reference_ids),
                "retrieved_ids": retrieved_ids[:5],
            })

        if position % 1000 == 0:

            print(
                f"Processed {position:,}"
                f"/{len(records):,} questions"
            )

    evaluation_time = (
        perf_counter() - evaluation_start
    )

    if not evaluated_questions:
        raise RuntimeError("No questions evaluated.")

    assert (
        evaluated_questions + skipped_questions
        == len(records)
    )

    # 8. Report dataset-level statistics.

    print("\n" + "=" * 85)
    print("EVALUATION SUMMARY")
    print("=" * 85)

    print(f"Total questions:       {len(records):,}")
    print(f"Evaluated questions:   {evaluated_questions:,}")
    print(f"Skipped questions:     {skipped_questions:,}")
    print(f"Empty retrievals:      {empty_retrievals:,}")

    print("\nREFERENCE EVIDENCE AVAILABILITY")
    print("-" * 85)

    print(f"Total references:      {total_reference_items:,}")
    print(f"Available references:  {available_reference_items:,}")

    missing_references = (
        total_reference_items
        - available_reference_items
    )

    print(f"Missing references:    {missing_references:,}")

    coverage = (
        available_reference_items
        / total_reference_items
    )

    print(f"Reference coverage:    {coverage:.2%}")

    recall_ceiling = (
        recall_ceiling_total / evaluated_questions
    )

    complete_recall_ceiling = (
        fully_available_questions / evaluated_questions
    )

    print(f"Macro recall ceiling:  {recall_ceiling:.2%}")

    print(
        "Complete recall ceiling: "
        f"{complete_recall_ceiling:.2%}"
    )

    # 9. Report average retrieval metrics.

    print("\nBM25 RETRIEVAL RESULTS")
    print("-" * 85)

    header = (
        f"{'Metric':25}"
        + "".join(
            f"{'Top-' + str(k):>12}"
            for k in K_VALUES
        )
    )

    print(header)
    print("-" * 85)

    display_names = {
        "precision": "Precision",
        "recall": "Recall",
        "hit": "Hit Rate",
        "reciprocal_rank": "MRR",
        "complete_recall": "Complete Recall",
    }

    for name in METRIC_NAMES:

        row = f"{display_names[name]:25}"

        for k in K_VALUES:

            average = (
                metric_totals[k][name]
                / evaluated_questions
            )

            row += f"{average:>12.4f}"

        print(row)

    # 10. Report performance.

    print("\nRETRIEVAL PERFORMANCE")
    print("-" * 85)

    print(
        "Mean latency:          "
        f"{mean(latencies) * 1000:.4f} ms"
    )

    print(
        "Median latency:        "
        f"{median(latencies) * 1000:.4f} ms"
    )

    sorted_latencies = sorted(latencies)

    p95_index = (
        (95 * len(sorted_latencies) + 99) // 100
    ) - 1

    p95 = sorted_latencies[p95_index]

    print(f"P95 latency:           {p95 * 1000:.4f} ms")
    print(f"Evaluation time:       {evaluation_time:.4f} seconds")

    print(
        "Total elapsed time:    "
        f"{perf_counter() - total_start:.4f} seconds"
    )

    # 11. Display failure examples.

    print("\nTOP-5 RETRIEVAL FAILURE EXAMPLES")
    print("-" * 85)

    for example in failure_examples:

        print(f"\nRecord: {example['record_id']}")
        print(f"Question: {example['question']}")
        print(f"Reference: {example['reference_ids']}")
        print(f"Retrieved: {example['retrieved_ids']}")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
