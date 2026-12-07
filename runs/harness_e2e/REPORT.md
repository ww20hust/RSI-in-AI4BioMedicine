# RSI-Bio run report — `task:BBBP`

* generations: **8**  
* archive nodes: **19** (accepted 1, rejected 18, errors 0)  
* behaviour cells occupied: **13**  (diversity of the search)
* seed objective: **0.84209** → best: **0.90537** (Δ 0.06328)
* steering → hidden generalisation: **0.90537** → **None**
* wall clock: 78.2 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 9,
  "n_screened": 10,
  "n_accepted": 1,
  "acceptance_rate": 0.1111,
  "mean_candidate_delta": -0.00291,
  "median_candidate_delta": -0.00067,
  "frac_positive": 0.375,
  "note": "under a true null, frac_positive should be ~0.5"
}
```

## Accepted lineage

| gen | node | objective | Δ | mutation | diff |
|----:|------|----------:|--:|----------|------|
| 0 | n00000 | 0.84209 | +0.00000 | `seed` | — |
| 0 | n00003 | 0.90537 | +0.06328 | `screen` | ~model: logreg -> hist_gradient_boosting<br>~scaler: standard -> none<br>~model_params: {} -> {"learning_rate": 0.06, "m |

## Elite frontier (one per behaviour cell)

| objective | genome | cell |
|----------:|--------|------|
| 0.90537 | `screen_hist_gradient_boosting[morgan+descriptors→hist_gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=2|width_bucket=4` |
| 0.89652 | `screen_charges&hist_gradient_boosting[morgan+descriptors+charges→ensemble_rank]` | `families=3|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=3|width_bucket=4` |
| 0.89101 | `screen_random_forest[morgan+descriptors→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=4` |
| 0.87590 | `screen_mlp&extra_trees[morgan+descriptors→ensemble_rank]` | `families=2|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=2|width_bucket=4` |
| 0.87106 | `screen_atom_pair[morgan+descriptors+atom_pair→logreg]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=6` |
| 0.86469 | `screen_mlp[morgan+descriptors→mlp]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=4|n_blocks=2|width_bucket=4` |
| 0.85577 | `morgan2/2048+descriptors+charges->logreg+morgan[morgan+descriptors+charges+morgan→logreg]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=4|width_bucket=8` |
| 0.85247 | `screen_charges[morgan+descriptors+charges→logreg]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=4` |
| 0.85133 | `morgan2/2048+descriptors->knn_tanimoto*[morgan+descriptors→knn_tanimoto]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=2|n_blocks=2|width_bucket=4` |
| 0.84381 | `screen_mr2[morgan+descriptors→logreg]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=8` |
| 0.84352 | `screen_mr3[morgan+descriptors→logreg]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=4` |
| 0.84196 | `morgan2/2048+descriptors+charges->logreg+scaffold[morgan+descriptors+charges+scaffold→logreg]` | `families=4|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=4|width_bucket=4` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `set_hyperparam` | ✗ | +0.00000 | 0.85133 | regression on protected task BBBP (-0.0540) |
| 2 | `drop_block` | ✗ | +0.00000 | 0.83862 | regression on protected task BBBP (-0.0668) |
| 3 | `add_member` | ✗ | +0.00000 | 0.87590 | regression on protected task BBBP (-0.0295) |
| 4 | `add_block` | ✗ | +0.00000 | 0.84196 | regression on protected task BBBP (-0.0634) |
| 5 | `threshold_policy` | ✗ | +0.00000 | 0.87106 | regression on protected task BBBP (-0.0343) |
| 6 | `add_member` | ✗ | -0.00885 | 0.89652 | improvement -0.0089 below min_improvement 0.005 |
| 7 | `add_block` | ✗ | +0.00000 | 0.85577 | regression on protected task BBBP (-0.0496) |
| 8 | `change_selector` | ✗ | +0.00000 | 0.84063 | regression on protected task BBBP (-0.0647) |
