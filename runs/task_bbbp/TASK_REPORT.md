# RSI on `BBBP`

> target inferred as 'p_np'

## Result

| | |
|---|---|
| metric | `auc` (higher is better) |
| split | `scaffold` |
| baseline | **0.8421** |
| after RSI | **0.9076** |
| improvement | **+0.0655** (+7.8%) |
| mutations accepted | 1 of 30 |
| behaviour cells | 14 |
| wall clock | 95 s |

Best genome: `morgan2/2048+descriptors->random_forest|platt[morgan+descriptors→random_forest]`

## Metric detail

| metric | baseline | after RSI |
|---|---:|---:|
| auc | 0.8421 | 0.9076 |
| auprc | 0.9308 | 0.9660 |
| ece | 0.1241 | 0.0646 |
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
| 30 | `add_calibration` | +0.06550 | 0.90759 | accepted: delta +0.0655, p=0.04100 < alpha=0.05000 |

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
  "observed": 0.9076,
  "permuted_mean": 0.4555,
  "permuted_max": 0.5097,
  "chance_level": 0.4555,
  "verdict": "pipeline respects the null"
}
```

### split_sensitivity
```json
{
  "scaffold_split": 0.9184,
  "random_split": 0.902,
  "gap_random_minus_scaffold": -0.0164,
  "meaning": "A large positive gap means the random-split number depends on near-duplicate scaffolds. Report the scaffold number for a new chemical series."
}
```

## ⛔ Vetoes

- identity probe AUC 0.76: identifiers partially encode the label. Headline performance must not be reported as mechanism.

## What this does not establish

- Retrospective analysis; no prospective or wet-lab validation.
- Correlation is not causation; univariate associations may be confounded.
- A good score on this split is not evidence of clinical utility.

