import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from fintrust_ai.retrieval.embeddings import EmbeddingModel
from fintrust_ai.retrieval.hybrid import reciprocal_rank_fusion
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
    "data/processed/hybrid_evaluation_dev.json"
)

K_VALUES = (1, 3, 5, 10)

METRICS = (
    "precision",
    "recall",
    "hit",
    "reciprocal_rank",
    "complete_recall",
)

CONFIGURATIONS = {
    "H1_balanced": (1.0, 1.0, 60, 20),
    "H2_semantic": (1.0, 2.0, 60, 20),
    "H3_keyword": (2.0, 1.0, 60, 20),
    "H4_rank": (1.0, 1.0, 10, 20),
    "H5_semantic_rank": (1.0, 2.0, 10, 20),
    "H6_narrow": (1.0, 1.0, 60, 10),
    "H7_wide": (1.0, 1.0, 60, 30),
}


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

    start = perf_counter()

    records = json.loads(
        DATA_PATH.read_text(encoding="utf-8")
    )

    index = EvidenceIndex()

    for record in records:
        index.add_many(
            extract_record_evidence_v2(record)
        )

    print("=" * 80)
    print("FINTRUST AI - HYBRID RETRIEVAL EVALUATION")
    print("=" * 80)

    print("Dataset:", DATA_PATH)
    print("Questions:", len(records))
    print("Documents:", index.document_count)
    print("Evidence items:", len(index))

    model = EmbeddingModel(batch_size=32)

    bm25 = BM25Retriever(index)

    semantic = SemanticRetriever(
        index=index,
        model=model,
        cache_dir=CACHE_DIR,
    )

    questions = [
        record["qa"]["question"]
        for record in records
    ]

    print("\nEncoding questions...")

    query_vectors = model.encode_queries(
        questions,
        show_progress=True,
    )

    totals = defaultdict(
        lambda: defaultdict(float)
    )

    per_question = []

    skipped = 0

    max_candidates = max(
        config[3]
        for config in CONFIGURATIONS.values()
    )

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

        # Generate each ranking only once.

        keyword_results = bm25.retrieve(
            question,
            document_id,
            top_k=max_candidates,
        )

        semantic_results = semantic.retrieve_by_vector(
            query_vectors[position],
            document_id,
            top_k=max_candidates,
        )

        rankings = {
            "BM25": keyword_results[:10],
            "Semantic": semantic_results[:10],
        }

        # Reuse the rankings for every RRF configuration.

        for name, config in CONFIGURATIONS.items():

            bm_weight, sem_weight, rrf_k, depth = config

            rankings[name] = reciprocal_rank_fusion(
                rankings=[
                    keyword_results[:depth],
                    semantic_results[:depth],
                ],
                top_k=10,
                rrf_k=rrf_k,
                weights=[bm_weight, sem_weight],
            )

        question_result = {
            "record_id": record["id"],
            "category": category,
            "references": sorted(references),
            "methods": {},
        }

        for method, ranking in rankings.items():

            evidence_ids = [
                result.evidence.evidence_id
                for result in ranking
            ]

            assert len(evidence_ids) == len(
                set(evidence_ids)
            )

            question_result["methods"][method] = (
                evidence_ids
            )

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

        per_question.append(question_result)

        if (position + 1) % 200 == 0:

            print(
                f"Evaluated {position + 1}/"
                f"{len(records)} questions"
            )

    averages = {}

    for key, values in totals.items():

        averages[key] = {
            metric: values[metric] / values["count"]
            for metric in METRICS
        }

    methods = [
        "BM25",
        "Semantic",
        *CONFIGURATIONS,
    ]

    print("\nEvaluated:", len(records) - skipped)
    print("Skipped:", skipped)

    for k in K_VALUES:

        print("\n" + "=" * 80)
        print(f"OVERALL RESULTS - TOP-{k}")
        print("=" * 80)

        print(
            f"{'Method':22}"
            f"{'Precision':>11}"
            f"{'Recall':>10}"
            f"{'Hit':>10}"
            f"{'MRR':>10}"
            f"{'Complete':>11}"
        )

        for method in methods:

            result = averages[
                method, "overall", k
            ]

            print(
                f"{method:22}"
                f"{result['precision']:>11.2%}"
                f"{result['recall']:>10.2%}"
                f"{result['hit']:>10.2%}"
                f"{result['reciprocal_rank']:>10.2%}"
                f"{result['complete_recall']:>11.2%}"
            )

    print("\n" + "=" * 80)
    print("CATEGORY RESULTS - TOP-10")
    print("=" * 80)

    print(
        f"{'Method':22}"
        f"{'Text R':>10}"
        f"{'Table R':>10}"
        f"{'Mixed R':>10}"
        f"{'Mixed CR':>12}"
    )

    for method in methods:

        text = averages[
            method, "text_only", 10
        ]

        table = averages[
            method, "table_only", 10
        ]

        mixed = averages[
            method, "mixed", 10
        ]

        print(
            f"{method:22}"
            f"{text['recall']:>10.2%}"
            f"{table['recall']:>10.2%}"
            f"{mixed['recall']:>10.2%}"
            f"{mixed['complete_recall']:>12.2%}"
        )

    # Select using complete recall as the primary metric.
    # Break ties using recall, then MRR.

    def selection_key(method):

        result = averages[
            method, "overall", 10
        ]

        return (
            result["complete_recall"],
            result["recall"],
            result["reciprocal_rank"],
        )

    best_hybrid = max(
        CONFIGURATIONS,
        key=selection_key,
    )

    best_overall = max(
        methods,
        key=selection_key,
    )

    print("\n" + "=" * 80)
    print("CONFIGURATION SELECTION")
    print("=" * 80)

    print("Best hybrid:", best_hybrid)
    print("Best overall:", best_overall)

    print(
        "Best hybrid configuration:",
        CONFIGURATIONS[best_hybrid],
    )

    print("\nBEST HYBRID VS SEMANTIC - TOP-10")

    for metric in METRICS:

        old = averages[
            "Semantic", "overall", 10
        ][metric]

        new = averages[
            best_hybrid, "overall", 10
        ][metric]

        print(
            f"{metric:22}"
            f"{old:>10.2%} -> "
            f"{new:>10.2%} "
            f"({(new - old) * 100:+.2f} pp)"
        )

    overlap = defaultdict(int)

    for result in per_question:

        references = set(result["references"])

        semantic_complete = references.issubset(
            result["methods"]["Semantic"]
        )

        hybrid_complete = references.issubset(
            result["methods"][best_hybrid]
        )

        if semantic_complete and hybrid_complete:
            outcome = "both_complete"

        elif semantic_complete:
            outcome = "semantic_only_complete"

        elif hybrid_complete:
            outcome = "hybrid_only_complete"

        else:
            outcome = "neither_complete"

        overlap[outcome] += 1

    print("\nBEST HYBRID VS SEMANTIC OVERLAP")

    for outcome, count in overlap.items():

        print(
            f"{outcome:30}"
            f"{count:5} "
            f"({count / len(per_question):.2%})"
        )

    elapsed = perf_counter() - start

    output = {
        "split": "dev",
        "representation": "v2",
        "model": model.model_name,
        "evaluated": len(per_question),
        "skipped": skipped,
        "configurations": CONFIGURATIONS,
        "selection_metric": "complete_recall_at_10",
        "best_hybrid": best_hybrid,
        "best_overall": best_overall,
        "metrics": {
            f"{method}/{group}/top_{k}": values
            for (method, group, k), values
            in averages.items()
        },
        "overlap": dict(overlap),
        "per_question": per_question,
        "elapsed_seconds": elapsed,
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
    print(f"Total execution time: {elapsed:.4f}s")
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
