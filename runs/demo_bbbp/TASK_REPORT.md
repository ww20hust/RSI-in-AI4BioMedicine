# RSI on `BBBP`

> target inferred as 'p_np'

## Result

| | |
|---|---|
| metric | `auc` (higher is better) |
| split | `scaffold` |
| baseline | **0.8421** |
| after RSI | **0.9054** |
| improvement | **+0.0633** (+7.5%) |
| mutations accepted | 0 of 20 |
| behaviour cells | 22 |
| wall clock | 225 s |

Best genome: `screen_hist_gradient_boosting[morgan+descriptors→hist_gradient_boosting]`

## Metric detail

| metric | baseline | after RSI |
|---|---:|---:|
| auc | 0.8421 | 0.9054 |
| auprc | 0.9308 | 0.9640 |
| ece | 0.1241 | 0.0861 |
| ef10 | 1.2914 | 1.3237 |
| ef5 | 1.3237 | 1.3237 |
| recall5 | 0.0673 | 0.0673 |

## How the task was read

- target inferred as 'p_np'
- task_type inferred as 'classification' (target has 2 distinct values)
- kind inferred as 'molecular' from column 'smiles' (SMILES syntax)
- metric inferred as 'auc' (prevalence 76.4%)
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
    "name"
  ],
  "auc_from_identity_only": 0.7569,
  "meaning": "A high value means the label is partly encoded in the identifiers; the headline score is inflated."
}
```

### permutation_probe
```json
{
  "observed": 0.9054,
  "permuted_mean": 0.4732,
  "permuted_max": 0.5162,
  "chance_level": 0.4732,
  "verdict": "pipeline respects the null"
}
```

### split_sensitivity
```json
{
  "scaffold_split": 0.9054,
  "random_split": 0.91,
  "gap_random_minus_scaffold": 0.0047,
  "meaning": "A large positive gap means the random-split number depends on near-duplicate scaffolds. Report the scaffold number for a new chemical series."
}
```

## ⛔ Vetoes

- identity probe AUC 0.76: identifiers partially encode the label. Headline performance must not be reported as mechanism.

## What this does not establish

- Retrospective analysis; no prospective or wet-lab validation.
- Correlation is not causation; univariate associations may be confounded.
- A good score on this split is not evidence of clinical utility.

