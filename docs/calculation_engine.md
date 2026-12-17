
# FinTrust AI — Deterministic Financial Calculation Engine

## 1. Objective

Develop a deterministic calculation engine capable of
executing structured financial reasoning programs with
explicit input validation and intermediate execution traces.

## 2. Architecture

The reasoning engine contains five core modules:

- normalizer.py: Numerical input normalization.
- operations.py: Arithmetic and comparison operations.
- parser.py: Structured program interpretation.
- executor.py: Sequential execution and intermediate references.
- table_operations.py: Financial table extraction and aggregation.

The engine uses Python Decimal arithmetic with a configured
precision of 28 significant digits for core calculations.

## 3. Supported Operations

Arithmetic operations:

- add
- subtract
- multiply
- divide
- exp
- greater

Financial table operations:

- table_sum
- table_average
- table_max
- table_min

## 4. Input Validation

Implemented safeguards include:

- Invalid numerical input rejection.
- Non-finite numerical input rejection.
- Division-by-zero detection.
- Unsupported operation rejection.
- Intermediate reference validation.
- Boolean-to-number reference rejection.
- Exponent magnitude restriction.
- Program instruction-count restriction.
- Missing financial table detection.
- Missing and duplicate row detection.
- Conflicting numerical representation detection.
- Invalid table argument rejection.

These safeguards are preliminary and do not constitute
complete security or financial validation.

## 5. Automated Testing

| Component | Passing Tests |
|---|---:|
| Numerical normalizer | 33 |
| Arithmetic operations | 30 |
| Program parser | 27 |
| Program executor | 35 |
| Financial table operations | 35 |
| Table executor integration | 15 |
| Total | 175 |

All 175 automated tests passed.

## 6. FinQA Training Dataset Evaluation

Dataset: FinQA training split.

Total records: 6,251.

Evaluation executes supplied reference reasoning programs
and compares calculated results against qa.exe_ans.

Numerical predictions are rounded to five decimal places
before comparison. Boolean answers are compared using
explicit Boolean and yes/no mappings.

This comparison method has not been established as fully
equivalent to the official FinQA evaluator.

### Development Results

| Metric | V1 | V2 | V2 + Constants | V3 |
|---|---:|---:|---:|---:|
| Total records | 6251 | 6251 | 6251 | 6251 |
| Successful executions | 6036 | 6036 | 6053 | 6246 |
| Execution failures | 215 | 215 | 198 | 5 |
| Answer matches | 3386 | 6036 | 6053 | 6246 |
| Answer mismatches | 2650 | 0 | 0 | 0 |
| Execution coverage | 96.56% | 96.56% | 96.83% | 99.92% |

The V1-to-V2 improvement resulted from changing the
evaluation comparison rule, not the calculation engine.

Subsequent improvements resulted from supporting the
const_m1 constant and financial table operations.

Earlier evaluation results are historical measurements.
Running earlier scripts against the updated engine may
not reproduce their original execution counts.

### Final V3 Results

- Successful executions: 6,246.
- Failed executions: 5.
- Execution coverage: 99.92%.
- Reference-answer matches: 6,246.
- Reference-answer mismatches: 0.
- Conditional reference-answer agreement: 100%.
- Table programs: 198.
- Successful table programs: 193.
- Table execution coverage: 97.47%.

## 7. Remaining Failure Analysis

### PNC/2013/page_158.pdf-1

Two identically labelled rows contain equivalent values.

Annotated answer: 2797.5.
Executable reference answer: 2799.
Calculated answer from the table: 2799.

Issue: equivalent duplicate evidence and inconsistent
annotated answer.

### HOLX/2005/page_27.pdf-1

The reference program uses table_sum with two numerical
arguments rather than an explicit row and placeholder.

Annotated answer: 18813643.
Executable reference answer: 1273628.
Calculated total from the supplied table: 18813643.

Issue: operation-semantics inconsistency and incorrect
executable reference answer relative to the table.

### DISH/2014/page_64.pdf-1

The reasoning program does not distinguish between
fourth-quarter rows for 2013 and 2014.

Annotated answer: 67.19.
Executable reference answer: 51.8.
Calculated 2014 high-low midpoint: 68.685.

The executable reference answer corresponds to the
2013 high-low midpoint.

The actual average trading price cannot be established
from the high and low alone.

Issue: temporal ambiguity and answer inconsistency.

### DISH/2014/page_64.pdf-2

The question requests the first quarter of 2013, but the
program does not specify a year.

Both reference answers equal 38.02, which matches the
2013 table value.

The gold evidence text incorrectly identifies the
selected values as belonging to 2014.

Issue: temporal ambiguity and evidence annotation error.

### HOLX/2005/page_27.pdf-2

Annotated answer: 94.1%.
Executable reference answer: 13.89356.
Calculated supporting-vote proportion: approximately
94.0553%.

The executable reference answer represents 1389.356%,
outside the valid range for a voting proportion.

Issue: operation-semantics inconsistency and financial
constraint violation.

## 8. Engineering Decision

Preserve the original dataset and strict execution
behavior rather than modify reference programs to
artificially increase execution coverage.

Retain the five failed records as diagnostic examples
for future verification-layer development.

## 9. Limitations

- Evaluation uses supplied reference programs.
- Results are measured on the training split.
- Independent question-answering accuracy is not measured.
- Generalization to unseen data is not established.
- Official evaluator equivalence is not established.
- Reference-answer agreement does not guarantee factual
  or financial correctness.
- Table row selection does not yet use temporal context.
- Equivalent duplicate rows are currently rejected.
- Execution traces do not yet include source-cell provenance.
- Comprehensive financial unit and constraint validation
  remains future work.
- Findings from five rejected records cannot establish
  dataset-wide annotation error prevalence.

## 10. Future Work

- Evidence-grounded retrieval.
- Financial reasoning program generation.
- Temporal and entity-aware evidence selection.
- Source-cell provenance.
- Financial constraint validation.
- Selective abstention.
- Development and held-out test split evaluation.
- End-to-end financial question-answering evaluation.
