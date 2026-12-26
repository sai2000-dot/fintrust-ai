# FinTrust AI — Financial Evidence Retrieval Baseline

## 1. Objective

Implement and evaluate a deterministic keyword-based
financial evidence retrieval system using BM25.

This baseline provides a reference point for future
semantic retrieval, hybrid retrieval, table-aware
retrieval, and reranking experiments.

## 2. Architecture

Financial question and document ID
    -> Evidence extraction
    -> Evidence index
    -> Financial tokenizer
    -> BM25 scoring
    -> Ranked Top-K retrieval
    -> Reference evidence evaluation

The system operates without an LLM, external API,
embedding model, or vector database.

## 3. Implementation

### Evidence representation

- Immutable Evidence data model.
- Unique document-scoped evidence identifiers.
- Text paragraph and table row representation.
- Original table cells preserved.
- Original source indices preserved.
- Duplicate evidence detection.
- Identifier collision detection.

### Evidence extraction

- Extract narrative text and financial table rows.
- Filter punctuation-only text.
- Preserve original source indices.
- Include meaningful labeled first table rows.
- Linearize table rows using available column headers.
- Preserve raw table cells for downstream reasoning.

### Evidence indexing

- In-memory evidence storage.
- Direct evidence identifier lookup.
- Document-scoped evidence lookup.
- Identical duplicate elimination.
- Conflicting identifier rejection.

### BM25 retrieval

- Financial text tokenization.
- Term frequency calculation.
- Inverse document frequency calculation.
- Document length normalization.
- Positive-score filtering.
- Deterministic ranking.
- Configurable Top-K retrieval.

## 4. Experimental Configuration

| Parameter | Value |
|---|---|
| Dataset | FinQA training split |
| Questions | 6,251 |
| Document identifiers | 2,110 |
| Retrieval algorithm | BM25 |
| Search scope | Given document excerpt |
| k1 | 1.5 |
| b | 0.75 |
| Retrieval limits | 1, 3, 5, 10 |
| Evaluation labels | gold_inds |
| Parameter tuning | None |

## 5. Evidence Extraction Results

| Metric | Result |
|---|---:|
| Total extracted evidence occurrences | 179,546 |
| Text evidence occurrences | 142,153 |
| Table evidence occurrences | 37,393 |
| Unique evidence items | 60,433 |
| Identical duplicates | 119,113 |
| Identifier collisions | 0 |
| Total reference occurrences | 10,692 |
| Available reference occurrences | 10,684 |
| Missing reference occurrences | 8 |
| Reference coverage | 99.93% |
| Macro recall ceiling | 99.95% |
| Complete recall ceiling | 99.89% |

Reference coverage measures identifier availability,
not semantic correctness or financial answer accuracy.

## 6. BM25 Retrieval Results

All 6,251 questions were evaluated.
No questions were skipped.
One question returned no evidence.

| Metric | Top-1 | Top-3 | Top-5 | Top-10 |
|---|---:|---:|---:|---:|
| Precision | 0.4978 | 0.3021 | 0.2224 | 0.1377 |
| Recall | 0.3634 | 0.6038 | 0.7152 | 0.8493 |
| Hit Rate | 0.4978 | 0.7476 | 0.8405 | 0.9346 |
| MRR | 0.4978 | 0.6080 | 0.6294 | 0.6423 |
| Complete Recall | 0.2500 | 0.4690 | 0.5913 | 0.7586 |

### Evaluation definitions

- Precision@K: matched reference IDs divided by K.
- Recall@K: matched reference IDs divided by the
  total reference IDs for the question.
- Hit@K: whether at least one reference was retrieved.
- RR@K: reciprocal rank of the first reference match.
- MRR@K: mean reciprocal rank across questions.
- Complete Recall@K: whether all reference IDs
  were retrieved.

All reported metrics are macro-averaged across
evaluated questions.

Missing reference IDs remain in the recall denominator.

Reference labels are not supplied to the retriever.

## 7. Evidence Category Analysis

| Category | Questions | Dataset proportion |
|---|---:|---:|
| Text-only | 1,458 | 23.32% |
| Table-only | 3,922 | 62.74% |
| Mixed | 871 | 13.93% |

### Top-5 performance

| Category | Recall | Hit Rate | Complete Recall |
|---|---:|---:|---:|
| Text-only | 88.38% | 96.78% | 79.84% |
| Table-only | 67.96% | 77.26% | 58.82% |
| Mixed | 59.32% | 93.34% | 25.83% |

### Top-10 performance

| Category | Recall | Hit Rate | Complete Recall |
|---|---:|---:|---:|
| Text-only | 93.51% | 99.11% | 87.65% |
| Table-only | 83.60% | 90.26% | 77.03% |
| Mixed | 76.58% | 98.39% | 50.86% |

### Questions with zero reference matches

| Category | Top-5 | Top-10 |
|---|---:|---:|
| Text-only | 47 | 13 |
| Table-only | 892 | 382 |
| Mixed | 58 | 14 |
| Total | 997 | 409 |

Table-only questions account for approximately
93.40% of Top-10 zero-reference-match cases.

Mixed-source questions have the lowest complete
reference coverage.

These findings motivate further investigation of
table representation and multi-source retrieval.

## 8. Retrieval Performance

Hardware: MacBook Air M5, 24 GB RAM.
Python: 3.12.14.

| Metric | Observed result |
|---|---:|
| Index construction | 0.2398 seconds |
| Mean retrieval latency | 0.2947 ms |
| Median retrieval latency | 0.2829 ms |
| P95 retrieval latency | 0.4396 ms |
| Evaluation time | 1.8935 seconds |
| Total elapsed time | 2.3380 seconds |

These are single-run local measurements of in-memory,
document-scoped retrieval.

They are not production scalability benchmarks.

## 9. Failure Analysis

### Semantic vocabulary mismatch

Record: MS/2013/page_298.pdf-1

Question:
How big is South America compared to Asia?

Reference evidence:
- table_4: Japan, reported total 26,799.
- table_8: Brazil, reported total 5,712.

The document contains 12 extracted evidence items.

None of the query tokens overlap with any extracted
evidence tokens.

All BM25 scores are therefore zero, resulting in
an empty retrieval.

This demonstrates a lexical retrieval limitation.

The question also contains ambiguity because Brazil
and Japan cannot be assumed to represent their
entire continents, and the intended measurement
is not explicitly specified.

Retrieving the annotated rows would not independently
establish that an answer is financially valid.

### Table retrieval limitations

Table-only questions have lower recall than
text-only questions.

Potential explanations include vocabulary mismatch,
insufficient table context, and competition from
narrative text.

These explanations remain hypotheses requiring
additional experiments.

### Missing reference evidence

Eight annotated reference occurrences are unavailable:

- Five punctuation-only text references.
- Two unlabeled first-row table references.
- One negative text-index reference.

These references are retained in evaluation
denominators.

## 10. Automated Testing

| Component | Passing tests |
|---|---:|
| Financial calculation engine | 175 |
| Evidence data models | 19 |
| Evidence extraction | 28 |
| Evidence indexing | 18 |
| Financial tokenizer | 15 |
| BM25 scoring | 15 |
| Ranked retrieval | 15 |
| Retrieval metrics | 21 |
| Total | 306 |

Observed full test suite result:
306 passed in 0.07 seconds.

## 11. Known Limitations

- Evaluation is restricted to the training split.
- The correct document excerpt is supplied.
- Cross-document retrieval is not evaluated.
- BM25 cannot inherently resolve semantic relationships.
- Table headers and section context are imperfect.
- Labeled first rows may be incorrectly reused
  as column headers for subsequent rows.
- Evidence availability does not guarantee correctness.
- BM25 scores are not calibrated confidence values.
- BM25 statistics are rebuilt for each request.
- Reference annotations may contain inconsistencies.
- Precision measures reference agreement, not all
  potentially relevant evidence.
- End-to-end financial question answering has
  not yet been evaluated.

## 12. Future Experiments

1. Improve table representation.
2. Implement semantic embedding retrieval.
3. Combine lexical and semantic retrieval.
4. Evaluate table-aware retrieval strategies.
5. Implement candidate reranking.
6. Evaluate evidence sufficiency.
7. Compare configurations on the development split.
8. Reserve the test split for final comparisons.

Each retrieval improvement should be compared against
the unchanged BM25 baseline using consistent metrics.

## 13. Reproduction

From the project root:

    uv run pytest -q

    uv run python scripts/audit_evidence_extraction.py

    uv run python scripts/build_finqa_index.py

    uv run python scripts/evaluate_finqa_retrieval.py

    uv run python scripts/analyze_retrieval_failures.py

The FinQA dataset must be available locally under:

    data/raw/finqa/train.json

Dataset source:
https://github.com/czyssrs/FinQA

## 14. Conclusion

The deterministic BM25 baseline achieves 84.93%
macro Recall@10 and 75.86% Complete Recall@10
on the FinQA training split.

Table-only and mixed-source questions represent
important opportunities for improvement.

These results establish an exploratory retrieval
baseline, not a held-out benchmark or an end-to-end
financial reasoning accuracy claim.
