import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from fintrust_ai.retrieval.embeddings import EmbeddingModel
from fintrust_ai.retrieval.index import EvidenceIndex
from fintrust_ai.retrieval.metrics import evaluate_retrieval
from fintrust_ai.retrieval.retriever import BM25Retriever
from fintrust_ai.retrieval.semantic import SemanticRetriever
from fintrust_ai.retrieval.table_representation import (
    extract_record_evidence_v2,
)


DATA_PATH = Path("data/raw/finqa/dev.json")

CACHE_DIR = Path(
    "data/processed/embeddings/dev_v2_bge_small"
)

OUTPUT_PATH = Path(
    "data/processed/semantic_evaluation_dev.json"
)

K_VALUES = (1, 3, 5, 10)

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


def main():

    total_start = perf_counter()

    records = json.loads(
        DATA_PATH.read_text(encoding="utf-8")
    )

    index = EvidenceIndex()

    for record in records:
        index.add_many(
            extract_record_evidence_v2(record)
        )

    print("=" * 75)
    print("FINTRUST AI - SEMANTIC RETRIEVAL EVALUATION")
    print("=" * 75)

    print("\nDataset:", DATA_PATH)
    print("Questions:", len(records))
    print("Documents:", index.document_count)
    print("Evidence items:", len(index))

    model = EmbeddingModel(batch_size=32)

    semantic = SemanticRetriever(
        index=index,
        model=model,
        cache_dir=CACHE_DIR,
    )

    bm25 = BM25Retriever(index)

    print("Cache validation: PASSED")

    questions = [
        record["qa"]["question"]
        for record in records
    ]

    print("\nEncoding all development questions...")

    encode_start = perf_counter()

    query_vectors = model.encode_queries(
        questions,
        show_progress=True,
    )

    encoding_time = (
        perf_counter() - encode_start
    )

    print("Query embedding shape:", query_vectors.shape)

    print(
        f"Query encoding time: "
        f"{encoding_time:.4f} seconds"
    )

    totals = defaultdict(
        lambda: defaultdict(float)
    )

    latencies = defaultdict(list)

    comparisons = defaultdict(int)

    failure_examples = []

    skipped = 0

    evaluation_start = perf_counter()

    for position, record in enumerate(records):

        document_id = record["filename"]

        question = questions[position]

        keys = set(record["qa"]["gold_inds"])

        if not keys:
            skipped += 1
            continue

        references = {
            f"{document_id}:{key}"
            for key in keys
        }

        category = classify_question(keys)

        start = perf_counter()

        keyword_results = bm25.retrieve(
            question,
            document_id,
            top_k=max(K_VALUES),
        )

        latencies["bm25"].append(
            (perf_counter() - start) * 1000
        )

        start = perf_counter()

        semantic_results = semantic.retrieve_by_vector(
            query_vectors[position],
            document_id,
            top_k=max(K_VALUES),
        )

        latencies["semantic"].append(
            (perf_counter() - start) * 1000
        )

        retrieved = {
            "bm25": [
                result.evidence.evidence_id
                for result in keyword_results
            ],
            "semantic": [
                result.evidence.evidence_id
                for result in semantic_results
            ],
        }

        for method, evidence_ids in retrieved.items():

            for k in K_VALUES:

                metrics = evaluate_retrieval(
                    evidence_ids,
                    references,
                    k,
                )

                for group in ("overall", category):

                    key = (method, group, k)

                    totals[key]["count"] += 1

                    for metric in METRICS:

                        totals[key][metric] += (
                            getattr(metrics, metric)
                        )

        bm25_metrics = evaluate_retrieval(
            retrieved["bm25"],
            references,
            10,
        )

        semantic_metrics = evaluate_retrieval(
            retrieved["semantic"],
            references,
            10,
        )

        bm25_complete = bool(
            bm25_metrics.complete_recall
        )

        semantic_complete = bool(
            semantic_metrics.complete_recall
        )

        if bm25_complete and semantic_complete:
            outcome = "both_complete"

        elif bm25_complete:
            outcome = "bm25_only_complete"

        elif semantic_complete:
            outcome = "semantic_only_complete"

        else:
            outcome = "neither_complete"

        comparisons[outcome] += 1

        if (
            outcome == "semantic_only_complete"
            or outcome == "bm25_only_complete"
        ) and len(failure_examples) < 10:

            failure_examples.append({
                "record_id": record["id"],
                "question": question,
                "category": category,
                "outcome": outcome,
                "references": sorted(references),
                "bm25_ids": retrieved["bm25"],
                "semantic_ids": retrieved["semantic"],
            })

        if (position + 1) % 200 == 0:

            print(
                f"Evaluated {position + 1}/"
                f"{len(records)} questions"
            )

    evaluation_time = (
        perf_counter() - evaluation_start
    )

    averages = {}

    for key, values in totals.items():

        averages[key] = {
            metric: (
                values[metric] / values["count"]
            )
            for metric in METRICS
        }

    print("\nEvaluated questions:", len(records) - skipped)
    print("Skipped questions:", skipped)

    for category in (
        "overall",
        "text_only",
        "table_only",
        "mixed",
    ):

        for k in K_VALUES:

            if category != "overall" and k not in (5, 10):
                continue

            bm25_key = ("bm25", category, k)

            semantic_key = ("semantic", category, k)

            if bm25_key not in averages:
                continue

            print("\n" + "=" * 75)
            print(f"{category.upper()} - TOP-{k}")
            print("=" * 75)

            print(
                f"{'Metric':22}"
                f"{'BM25':>12}"
                f"{'Semantic':>12}"
                f"{'Change (pp)':>16}"
            )

            for metric in METRICS:

                old = averages[bm25_key][metric]

                new = averages[semantic_key][metric]

                print(
                    f"{metric:22}"
                    f"{old:>12.2%}"
                    f"{new:>12.2%}"
                    f"{(new - old) * 100:>+16.2f}"
                )

    print("\n" + "=" * 75)
    print("COMPLETE RECALL OVERLAP - TOP-10")
    print("=" * 75)

    evaluated = len(records) - skipped

    for outcome in (
        "both_complete",
        "bm25_only_complete",
        "semantic_only_complete",
        "neither_complete",
    ):

        count = comparisons[outcome]

        print(
            f"{outcome:30}"
            f"{count:5} "
            f"({count / evaluated:.2%})"
        )

    either_complete = (
        comparisons["both_complete"]
        + comparisons["bm25_only_complete"]
        + comparisons["semantic_only_complete"]
    )

    print(
        f"\nEither-method complete recall: "
        f"{either_complete / evaluated:.2%}"
    )

    print("\n" + "=" * 75)
    print("PERFORMANCE")
    print("=" * 75)

    performance = {}

    for method, values in latencies.items():

        performance[method] = {
            "mean_ms": float(np.mean(values)),
            "median_ms": float(np.median(values)),
            "p95_ms": float(
                np.percentile(values, 95)
            ),
        }

        print(f"\n{method.upper()} ranking latency")

        for metric, value in performance[method].items():

            print(f"{metric:15}: {value:.4f}")

    print(
        f"\nBatch query encoding: "
        f"{encoding_time:.4f} seconds"
    )

    print(
        f"Average batch encoding per query: "
        f"{encoding_time / len(records) * 1000:.4f} ms"
    )

    print(
        f"Evaluation loop: "
        f"{evaluation_time:.4f} seconds"
    )

    output = {
        "split": "dev",
        "representation": "v2",
        "model": model.model_name,
        "questions": len(records),
        "evaluated": evaluated,
        "skipped": skipped,
        "metrics": {
            f"{method}/{group}/top_{k}": values
            for (method, group, k), values
            in averages.items()
        },
        "complete_recall_overlap": dict(comparisons),
        "either_method_complete_recall": (
            either_complete / evaluated
        ),
        "ranking_performance": performance,
        "query_encoding_seconds": encoding_time,
        "failure_examples": failure_examples,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\nResults saved:", OUTPUT_PATH)

    print(
        f"Total execution time: "
        f"{perf_counter() - total_start:.4f} seconds"
    )

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
