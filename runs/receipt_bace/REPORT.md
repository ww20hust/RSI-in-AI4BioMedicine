# RSI-Bio run report — `task:bace`

* generations: **12**  
* archive nodes: **23** (accepted 1, rejected 22, errors 0)  
* behaviour cells occupied: **14**  (diversity of the search)
* seed objective: **0.78867** → best: **0.86563** (Δ 0.07697)
* steering → hidden generalisation: **0.86563** → **None**
* wall clock: 64.1 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 13,
  "n_screened": 10,
  "n_accepted": 1,
  "acceptance_rate": 0.0769,
  "mean_candidate_delta": -0.01059,
  "median_candidate_delta": 0.00023,
  "frac_positive": 0.5,
  "note": "under a true null, frac_positive should be ~0.5"
}
```

## Accepted lineage

| gen | node | objective | Δ | mutation | diff |
|----:|------|----------:|--:|----------|------|
| 0 | n00000 | 0.78867 | +0.00000 | `seed` | — |
| 0 | n00003 | 0.86563 | +0.07697 | `screen` | ~model: logreg -> hist_gradient_boosting<br>~scaler: standard -> none<br>~model_params: {} -> {"learning_rate": 0.06, "m |

## Elite frontier (one per behaviour cell)

| objective | genome | cell |
|----------:|--------|------|
| 0.87169 | `morgan2/2048+descriptors->ridge[morgan+descriptors→ridge]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=4` |
| 0.86563 | `screen_hist_gradient_boosting[morgan+descriptors→hist_gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=2|width_bucket=4` |
| 0.86341 | `morgan2/2048->ridge[morgan→ridge]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=1|width_bucket=4` |
| 0.86260 | `screen_random_forest[morgan+descriptors→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=4` |
| 0.85460 | `morgan2/2048+descriptors->hist_gradient_boosting-descriptors[morgan→hist_gradient_boosting]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=1|width_bucket=4` |
| 0.85030 | `screen_mlp&extra_trees[morgan+descriptors→ensemble_rank]` | `families=2|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=2|width_bucket=4` |
| 0.82183 | `morgan2/2048+descriptors+atom_pair->logreg*[morgan+descriptors+atom_pair→logreg]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=6` |
| 0.81318 | `morgan2/2048+descriptors+atom_pair->logreg~atom_pair[morgan+descriptors+atom_pair→logreg]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=8` |
| 0.80957 | `screen_mlp[morgan+descriptors→mlp]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=4|n_blocks=2|width_bucket=4` |
| 0.79709 | `screen_mr2[morgan+descriptors→logreg]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=8` |
| 0.78515 | `screen_charges~model[morgan+descriptors+charges→logreg]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=4` |
| 0.75782 | `morgan2/2048+descriptors->knn_tanimoto*[morgan+descriptors→knn_tanimoto]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=2|n_blocks=2|width_bucket=4` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `set_hyperparam` | ✗ | +0.00000 | 0.75782 | regression on protected task bace (-0.1078) |
| 2 | `drop_block` | ✗ | -0.01103 | 0.85460 | improvement -0.0110 below min_improvement 0.005 |
| 3 | `add_member` | ✗ | -0.01533 | 0.85030 | improvement -0.0153 below min_improvement 0.005 |
| 4 | `add_block` | ✗ | +0.00000 | 0.74713 | regression on protected task bace (-0.1185) |
| 5 | `threshold_policy` | ✗ | +0.00000 | 0.81193 | regression on protected task bace (-0.0537) |
| 6 | `change_selector` | ✗ | +0.00000 | 0.78515 | regression on protected task bace (-0.0805) |
| 7 | `swap_model` | ✗ | +0.00606 | 0.87169 | not significant (p=0.3930 >= alpha=0.05000) |
| 8 | `change_preproc` | ✗ | +0.00000 | 0.79847 | regression on protected task bace (-0.0672) |
| 9 | `drop_block` | ✗ | +0.00000 | 0.73888 | regression on protected task bace (-0.1268) |
| 10 | `swap_model` | ✗ | -0.00222 | 0.86341 | improvement -0.0022 below min_improvement 0.005 |
| 11 | `set_hyperparam` | ✗ | +0.00000 | 0.82183 | regression on protected task bace (-0.0438) |
| 12 | `retune_block` | ✗ | +0.00000 | 0.81318 | regression on protected task bace (-0.0525) |
