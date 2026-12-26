# FinTrust AI — Advanced Financial Evidence Retrieval

## 1. Objective

Improve financial evidence retrieval through better table
representation, dense semantic embeddings and hybrid
ranking.

The objective is to retrieve the evidence required for
downstream financial reasoning, rather than directly
generate financial answers.

## 2. Experimental Dataset

- Dataset: FinQA
- Split: Development
- Questions: 883
- Financial documents: 299
- Unique evidence items: 8,673
- Skipped questions: 0

All methods retrieve evidence from the document supplied
with each question.

Documents sharing identifiers were checked for differing
candidate sets. No differing candidate sets were detected
in the development split.

Gold evidence annotations were used for evaluation,
not as retrieval inputs.

## 3. Table Representation V2

The original table representation assumed that the first
table row always contained column headers.

V2 introduces heuristic header detection and preserves
reporting context, row labels and column-value
relationships.

Original evidence identifiers and raw cells are retained.

### BM25 Representation Comparison

| Metric | V1 | V2 |
|---|---:|---:|
| Recall@5 | 72.30% | 75.14% |
| Recall@10 | 87.06% | 88.43% |
| Complete Recall@10 | 79.28% | 81.31% |
| MRR@10 | 65.02% | 70.00% |
| Table Recall@5 | 68.85% | 73.52% |
| Table Complete Recall@5 | 57.93% | 63.10% |

V2 improves overall retrieval and is retained for
subsequent experiments.

Header detection remains heuristic and does not fully
resolve multi-section financial tables.

## 4. Embedding Model

Model: BAAI/bge-small-en-v1.5

Configuration:

- Embedding dimensions: 384
- Maximum sequence length: 512
- Data type: float32
- Default batch size: 32
- Execution device: Apple MPS
- Normalized embeddings
- Query-specific retrieval instruction

Evidence embeddings are generated locally without
paid embedding API calls.

### Embedding Generation

- Evidence items: 8,673
- Matrix shape: (8673, 384)
- Matrix storage: 12.70 MiB

| Batch size | Encoding time | Evidence/sec |
|---|---:|---:|
| 32 | 9.8022 s | 884.80 |
| 8 | 11.6134 s | 746.81 |

These are individual measured runs, not repeated
statistical performance benchmarks.

Generated embeddings and metadata are excluded from Git.

## 5. Semantic Retrieval

Semantic retrieval uses normalized vector dot products
to calculate cosine similarity.

Retrieval is restricted to the supplied document.

Cache validation checks:

- Embedding model name
- Query instruction
- Embedding dimensions
- Evidence identifier uniqueness
- Matrix shape
- Finite numerical values
- Vector normalization
- Evidence identifier consistency
- Evidence content fingerprint

Exact model revision pinning and embedding matrix
checksums remain future improvements.

## 6. Semantic Retrieval Results

| Metric | BM25 V2 | Semantic |
|---|---:|---:|
| Recall@1 | 41.89% | 45.87% |
| Recall@3 | 64.87% | 72.22% |
| Recall@5 | 75.14% | 82.71% |
| Recall@10 | 88.43% | 92.81% |
| Hit Rate@10 | 95.24% | 97.51% |
| MRR@10 | 70.00% | 75.76% |
| Complete Recall@10 | 81.31% | 86.75% |

Semantic retrieval improves overall retrieval,
particularly for table-based evidence.

BM25 remains stronger for some text-only questions.

### Complete Recall Overlap at Top-10

- Both methods complete: 680
- BM25 only complete: 38
- Semantic only complete: 86
- Neither complete: 79

Either-method complete recall: 91.05%.

This is an oracle diagnostic, not an achieved hybrid
retrieval result or a strict fusion upper bound.

## 7. Hybrid Retrieval

Hybrid retrieval combines BM25 and semantic rankings
using weighted Reciprocal Rank Fusion.

Each evidence item receives a contribution based on
its rank in each retrieval method.

Duplicate evidence is merged by evidence identifier.

Original BM25 and semantic scores are not directly
combined because they use different scoring scales.

## 8. Hybrid Configuration Experiments

Seven hybrid configurations were evaluated alongside
the BM25 and semantic baselines.

| Configuration | BM25 weight | Semantic weight | RRF k | Depth |
|---|---:|---:|---:|---:|
| H1 | 1 | 1 | 60 | 20 |
| H2 | 1 | 2 | 60 | 20 |
| H3 | 2 | 1 | 60 | 20 |
| H4 | 1 | 1 | 10 | 20 |
| H5 | 1 | 2 | 10 | 20 |
| H6 | 1 | 1 | 60 | 10 |
| H7 | 1 | 1 | 60 | 30 |

Selection criteria:

1. Complete Recall@10
2. Recall@10
3. MRR@10

## 9. Comparative Results

| Method | Recall@10 | Complete Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 V2 | 88.43% | 81.31% | 70.00% |
| Semantic | 92.81% | 86.75% | 75.76% |
| H1 | 92.23% | 85.96% | 77.08% |
| H2 | 92.34% | 86.30% | 76.59% |
| H3 | 91.41% | 85.05% | 73.87% |
| H4 | 92.02% | 85.62% | 77.01% |
| H5 | 92.87% | 86.75% | 76.75% |
| H6 | 92.43% | 86.41% | 77.07% |
| H7 | 92.35% | 85.84% | 77.12% |

H5 was selected under the predefined selection criteria.

Its improvement over standalone semantic retrieval
is marginal.

### Selected Configuration

- BM25 weight: 1.0
- Semantic weight: 2.0
- RRF constant: 10
- Candidate depth: 20 per method
- Evaluation output depth: 10

Standalone semantic retrieval is retained as a baseline.

## 10. Category-Level Evaluation

| Metric | BM25 V2 | Semantic | Hybrid H5 |
|---|---:|---:|---:|
| Text Recall@10 | 95.29% | 93.01% | 94.87% |
| Table Recall@10 | 88.58% | 94.79% | 94.17% |
| Mixed Recall@10 | 78.39% | 85.05% | 85.16% |
| Mixed Complete Recall@10 | 57.34% | 63.64% | 65.03% |

Mixed-source evidence retrieval remains challenging.

The provisional mixed complete recall target of 70%
has not been achieved.

## 11. Semantic and Hybrid Overlap

At Top-10:

- Both complete: 744
- Semantic only complete: 22
- Hybrid only complete: 22
- Neither complete: 95

Both methods achieve complete evidence retrieval
on 766 of 883 questions.

The results do not establish statistically significant
superiority of hybrid retrieval.

## 12. Performance

Measured mean ranking latency:

- BM25: 0.3213 ms
- Semantic: 0.0302 ms

Semantic ranking latency excludes query encoding.

Batch encoding of 883 questions:

- Total: 0.9455 seconds
- Amortized encoding time: 1.0708 ms per question

These measurements are specific to the local hardware
and experimental implementation.

They do not establish production latency or throughput.

## 13. Automated Testing

New tests added:

- Table representation: 32
- Embedding module: 18
- Semantic retrieval: 24
- Hybrid retrieval: 30, including configuration regression

Expected total regression suite: 410 tests.

Embedding unit tests use mocked models.

Semantic retrieval tests use synthetic vectors.

Actual model integration was evaluated separately using
the FinQA development dataset.

## 14. Known Limitations

- Evaluation is restricted to the development split.
- Configuration selection may introduce selection bias.
- The relevant document is supplied in advance.
- Cross-document retrieval has not been evaluated.
- Table header detection remains heuristic.
- Long evidence may be truncated by the embedding model.
- Semantic similarity is not calibrated confidence.
- RRF can suppress evidence favored by only one method.
- Mixed-source complete recall remains below target.
- Exact model revision is not pinned.
- Retrieval metrics measure reference evidence agreement,
  not end-to-end financial answer accuracy.
- Gold evidence may contain annotation inconsistencies.

## 15. Reproduction

Run from the project root:

    uv sync
    uv run pytest -q

Compare table representations:

    uv run python scripts/compare_table_representations.py

Generate evidence embeddings:

    uv run python scripts/build_evidence_embeddings.py --split dev

Evaluate semantic retrieval:

    uv run python scripts/evaluate_semantic_retrieval.py

Evaluate hybrid configurations:

    uv run python scripts/evaluate_hybrid_retrieval.py

FinQA dataset files must be available locally.

The embedding model is downloaded on first use.

## 16. Conclusion

Improved table representation and semantic retrieval
provide substantial development-set improvements over
the original BM25 baseline.

Hybrid retrieval offers complementary ranking behavior
but does not improve overall complete recall over
standalone semantic retrieval in this experiment.

H5 is retained as a provisional hybrid configuration
for subsequent reasoning and verification experiments.

Independent evaluation is required before making
generalization claims.
