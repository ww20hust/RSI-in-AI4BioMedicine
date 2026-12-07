# RSI on `clinvar_variants`

> task_type inferred as 'classification' (target has 2 distinct values)

## Result

| | |
|---|---|
| metric | `auc` (higher is better) |
| split | `cluster` |
| baseline | **0.9587** |
| after RSI | **0.9754** |
| improvement | **+0.0166** (+1.7%) |
| mutations accepted | 0 of 12 |
| behaviour cells | 11 |
| wall clock | 18 s |

Best genome: `screen_gradient_boosting[aa_composition+physchem_window→gradient_boosting]`

## Metric detail

| metric | baseline | after RSI |
|---|---:|---:|
| auc | 0.9587 | 0.9754 |
| auprc | 0.9953 | 0.9979 |
| ece | 0.0638 | 0.0212 |
| ef10 | 1.0846 | 1.0846 |
| ef5 | 1.0846 | 1.0846 |
| recall5 | 0.0550 | 0.0550 |

## How the task was read

- task_type inferred as 'classification' (target has 2 distinct values)
- kind inferred as 'peptide' from column 'protein_change'
- metric inferred as 'auc' (prevalence 87.3%)
- group column inferred as 'gene' (enables a group-disjoint split)
- split inferred as 'cluster' on 'gene'

## Accepted changes

| gen | mutation | Δ | objective | rationale |
|---:|---|---:|---:|---|
| — | — | — | — | nothing beat the gate |

## Audits

### identity_probe
```json
{
  "columns": [
    "clinvar_id",
    "gene"
  ],
  "auc_from_identity_only": 0.549,
  "meaning": "A high value means the label is partly encoded in the identifiers; the headline score is inflated."
}
```

### permutation_probe
```json
{
  "observed": 0.9754,
  "permuted_mean": 0.5087,
  "permuted_max": 0.5402,
  "chance_level": 0.5087,
  "verdict": "pipeline respects the null"
}
```

## What this does not establish

- Retrospective analysis; no prospective or wet-lab validation.
- Correlation is not causation; univariate associations may be confounded.
- A good score on this split is not evidence of clinical utility.

