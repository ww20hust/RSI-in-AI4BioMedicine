# RSI on `bace`

> target inferred as 'Class' (exact column name match)

## Result

| | |
|---|---|
| metric | `auc` (higher is better) |
| split | `scaffold` |
| baseline | **0.7887** |
| after RSI | **0.8656** |
| improvement | **+0.0770** (+9.8%) |
| mutations accepted | 0 of 12 |
| behaviour cells | 14 |
| wall clock | 133 s |

Best genome: `screen_hist_gradient_boosting[morgan+descriptors→hist_gradient_boosting]`

## Metric detail

| metric | baseline | after RSI |
|---|---:|---:|
| auc | 0.7887 | 0.8656 |
| auprc | 0.6757 | 0.7712 |
| ece | 0.2246 | 0.1017 |
| ef10 | 1.9322 | 2.1957 |
| ef5 | 2.2835 | 2.1078 |
| recall5 | 0.1130 | 0.1043 |

## How the task was read

- target inferred as 'Class' (exact column name match)
- task_type inferred as 'classification' (target has 2 distinct values)
- kind inferred as 'molecular' from column 'mol' (SMILES syntax)
- metric inferred as 'auc' (prevalence 45.7%)
- split inferred as 'scaffold' (molecular task: random splits leak near-duplicate chemistry)

## Accepted changes

| gen | mutation | Δ | objective | rationale |
|---:|---|---:|---:|---|
| — | — | — | — | nothing beat the gate |

## Audits

### identity_probe
```json
{
  "columns": [
    "CID"
  ],
  "auc_from_identity_only": 0.9001,
  "meaning": "A high value means the label is partly encoded in the identifiers; the headline score is inflated."
}
```

### permutation_probe
```json
{
  "observed": 0.8656,
  "permuted_mean": 0.4992,
  "permuted_max": 0.5185,
  "chance_level": 0.4992,
  "verdict": "pipeline respects the null"
}
```

### split_sensitivity
```json
{
  "scaffold_split": 0.8656,
  "random_split": 0.9217,
  "gap_random_minus_scaffold": 0.056,
  "meaning": "A large positive gap means the random-split number depends on near-duplicate scaffolds. Report the scaffold number for a new chemical series."
}
```

## ⛔ Vetoes

- identity probe AUC 0.90: identifiers partially encode the label. Headline performance must not be reported as mechanism.

## What this does not establish

- Retrospective analysis; no prospective or wet-lab validation.
- Correlation is not causation; univariate associations may be confounded.
- A good score on this split is not evidence of clinical utility.

