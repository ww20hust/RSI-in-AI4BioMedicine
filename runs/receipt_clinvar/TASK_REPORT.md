# RSI on `clinvar_variants`

> excluded 3 column(s) by request: clinical_significance, clinvar_id, title

> **No probe vetoed this result.** It is still retrospective.

## Result

| | |
|---|---|
| metric | `auc` (higher is better) |
| split | `cluster` |
| baseline | **0.9350** |
| after RSI | **0.9404** |
| improvement | **+0.0053** (+0.6%) |
| mutations accepted | 0 of 20 |
| behaviour cells | 16 |
| wall clock | 98 s |

Best genome: `screen_gradient_boosting[aa_composition+kmer→gradient_boosting]`

## Probes

| probe | verdict | measurement |
|---|---|---|
| `tool_silence` | ✓ pass | {"tool_calls_checked": 10, "n_tools": 5, "silent_failures": {}} |
| `effective_n` | ✓ pass | {"n_test": 854, "minority_class_test": 120, "required_total": 60, "required_minority": 20, "min_detectable_effect": 0.0251} |
| `label_restatement` | ✓ pass | {"columns_checked": 2} |
| `identity_blinding` | ✓ pass | {"applicable": false, "feature_blocks": "aa_composition, kmer"} |
| `perfect_score` | ✓ pass | {"score": 0.9404, "n_test": 854, "ceiling": 0.999} |
| `tier_drift` | ✓ pass | {"n_accepted": 0} |

- **tool_silence** — every declared tool returned every promised field on both a representative and a degenerate input
- **effective_n** — the test set carries 854 rows (120 minority): adequate for comparisons down to ~0.025 auc.
- **label_restatement** — no low-cardinality column restates the label: the target is not re-encoded in a feature column.
- **identity_blinding** — the genome featurises aa_composition, kmer, not the identifier column, so identity leakage is structurally excluded for this candidate. (A future `tabular` genome on this task would be re-tested.)
- **perfect_score** — auc=0.9404: plausible for noisy real labels.
- **tier_drift** — no change was accepted, so there is no composition to report.

## Metric detail

| metric | baseline | after RSI |
|---|---:|---:|
| auc | 0.9350 | 0.9404 |
| auprc | 0.9895 | 0.9896 |
| ece | 0.1025 | 0.0182 |
| ef10 | 1.1635 | 1.1635 |
| ef5 | 1.1635 | 1.1635 |
| recall5 | 0.0586 | 0.0586 |

## How the task was read

- excluded 3 column(s) by request: clinical_significance, clinvar_id, title
- target inferred as 'pathogenic' (exact column name match)
- task_type inferred as 'classification' (target has 2 distinct values)
- metric inferred as 'auc' (prevalence 87.3%)

## Accepted changes

| gen | mutation | Δ | objective | rationale |
|---:|---|---:|---:|---|
| — | — | — | — | nothing beat the gate |

## Audits

### identity_probe
```json
{
  "columns": [
    "gene"
  ],
  "auc_from_identity_only": 0.6331,
  "meaning": "A high value means the label is partly encoded in the identifiers; the headline score is inflated."
}
```

### permutation_probe
```json
{
  "observed": 0.9404,
  "permuted_mean": 0.488,
  "permuted_max": 0.5412,
  "chance_level": 0.488,
  "verdict": "pipeline respects the null"
}
```

## What this does not establish

- Retrospective analysis; no prospective or wet-lab validation.
- Correlation is not causation; univariate associations may be confounded.
- A good score on this split is not evidence of clinical utility.

