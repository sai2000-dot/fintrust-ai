# FinQA Dataset — Preliminary Quality Audit

## 1. Dataset

- Dataset: FinQA
- Source: https://github.com/czyssrs/FinQA
- Split analyzed: Training
- Total records: 6,251
- Audit date: December 16, 2026

## 2. Objective

Investigate numerical consistency between annotated reference answers and stored program execution answers before developing the FinTrust AI evaluation framework.

## 3. Initial Audit

Script: `scripts/audit_finqa.py`

| Category | Count |
|---|---:|
| Numeric matches | 1,571 |
| Numeric mismatches | 893 |
| Skipped records | 3,787 |
| Total | 6,251 |

The initial numerical mismatch rate was 36.24% among 2,464 comparable records.

The initial comparison did not adequately account for rounding, truncation, percentage representation or non-numerical answers.

## 4. Refined Audit

Script: `scripts/audit_finqa_v2.py`

| Category | Count | Percentage of dataset |
|---|---:|---:|
| Exact match | 1,515 | 24.24% |
| Rounded match | 598 | 9.57% |
| Truncated match | 41 | 0.66% |
| Possible scale mismatch | 33 | 0.53% |
| Unexplained mismatch | 277 | 4.43% |
| Unparsed | 3,787 | 60.58% |

## 5. Preliminary Observations

- Many numerical differences are consistent with rounding or truncation.
- Percentage answers may be represented as either percentages or decimal fractions.
- Some records contain substantial numerical disagreements.
- Boolean answers require separate evaluation logic.
- Numerical agreement alone does not establish financial or semantic correctness.

## 6. Engineering Implications

FinTrust AI should support:

- Numerical normalization
- Percentage conversion
- Explicit precision and rounding policies
- Financial unit normalization
- Boolean comparisons
- Evidence-grounded calculation
- Answer verification and abstention

## 7. Limitations

These audits use custom diagnostic comparison rules rather than the official FinQA evaluator.

The observed mismatches are not confirmed annotation errors. Further investigation would require the official evaluation implementation, original financial evidence and appropriate financial interpretation.

The audit covers only the training split. No dataset annotations have been modified.

## 8. Reproducibility

Run the following commands from the project root:

```bash
uv run python scripts/audit_finqa.py
uv run python scripts/audit_finqa_v2.py
```

The original dataset files are excluded from Git through `.gitignore`.