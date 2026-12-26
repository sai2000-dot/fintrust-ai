from fintrust_ai.retrieval.metrics import evaluate_retrieval


reference_ids = {"A", "C", "F"}

examples = [
    ("Partial retrieval", ["B", "A", "D", "C", "E"]),
    ("Perfect retrieval", ["A", "C", "F", "B", "D"]),
    ("No relevant evidence", ["B", "D", "E", "G", "H"]),
    ("First result relevant", ["A", "B", "D", "E", "G"]),
    ("Fewer than K results", ["A", "C"]),
    ("Empty retrieval", []),
]

print("=" * 70)
print("FINTRUST AI - RETRIEVAL EVALUATION")
print("=" * 70)

for name, retrieved_ids in examples:

    metrics = evaluate_retrieval(
        retrieved_ids=retrieved_ids,
        reference_ids=reference_ids,
        k=5,
    )

    print(f"\nScenario: {name}")
    print("-" * 70)

    print(f"Reference evidence: {sorted(reference_ids)}")
    print(f"Retrieved evidence: {retrieved_ids}")

    print(f"Retrieved count:    {metrics.retrieved_count}")
    print(f"Relevant count:     {metrics.relevant_count}")

    print(f"Precision@5:        {metrics.precision:.4f}")
    print(f"Recall@5:           {metrics.recall:.4f}")
    print(f"Hit@5:              {metrics.hit:.4f}")
    print(f"RR@5:               {metrics.reciprocal_rank:.4f}")
    print(f"Complete Recall@5:  {metrics.complete_recall:.4f}")
