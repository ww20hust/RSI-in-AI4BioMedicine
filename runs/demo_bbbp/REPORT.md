# RSI-Bio run report — `task:BBBP`

* generations: **20**  
* archive nodes: **31** (accepted 1, rejected 30, errors 0)  
* behaviour cells occupied: **22**  (diversity of the search)
* seed objective: **0.84209** → best: **0.90537** (Δ 0.06328)
* steering → hidden generalisation: **0.90537** → **None**
* wall clock: 122.3 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 21,
  "n_screened": 10,
  "n_accepted": 1,
  "acceptance_rate": 0.0476,
  "mean_candidate_delta": 0.00442,
  "median_candidate_delta": 0.00969,
  "frac_positive": 0.55,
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
| 0.90572 | `morgan2/2048+descriptors+charges->hist_gradient_boosting[morgan+descriptors+charges→hist_gradient_boosting]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=3|width_bucket=4` |
| 0.90537 | `screen_hist_gradient_boosting[morgan+descriptors→hist_gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=2|width_bucket=4` |
| 0.90120 | `morgan2/2048+descriptors->random_forest+charges[morgan+descriptors+charges→random_forest]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=4` |
| 0.89672 | `morgan2/2048+descriptors+atom_pair->extra_trees[morgan+descriptors+atom_pair→extra_trees]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=6` |
| 0.89652 | `screen_charges&hist_gradient_boosting[morgan+descriptors+charges→ensemble_rank]` | `families=3|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=3|width_bucket=4` |
| 0.89101 | `screen_random_forest[morgan+descriptors→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=4` |
| 0.88601 | `descriptors->random_forest[descriptors→random_forest]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=1|width_bucket=0` |
| 0.87592 | `screen_mlp&extra_trees[morgan+descriptors→ensemble_rank]` | `families=2|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=2|width_bucket=4` |
| 0.87249 | `morgan2/2048+descriptors->knn_tanimoto+atom_pair[morgan+descriptors+atom_pair→knn_tanimoto]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=2|n_blocks=3|width_bucket=6` |
| 0.87106 | `screen_atom_pair[morgan+descriptors+atom_pair→logreg]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=6` |
| 0.86545 | `morgan2/2048+descriptors->hist_gradient_boosting-descriptors&extra_trees[morgan→ensemble_mean]` | `families=1|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=1|width_bucket=4` |
| 0.86469 | `screen_mlp[morgan+descriptors→mlp]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=4|n_blocks=2|width_bucket=4` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `set_hyperparam` | ✗ | +0.00000 | 0.85133 | regression on protected task BBBP (-0.0540) |
| 2 | `drop_block` | ✗ | +0.00000 | 0.83862 | regression on protected task BBBP (-0.0668) |
| 3 | `add_member` | ✗ | +0.00000 | 0.87592 | regression on protected task BBBP (-0.0294) |
| 4 | `add_block` | ✗ | +0.00000 | 0.84196 | regression on protected task BBBP (-0.0634) |
| 5 | `threshold_policy` | ✗ | +0.00000 | 0.87106 | regression on protected task BBBP (-0.0343) |
| 6 | `add_member` | ✗ | -0.00885 | 0.89652 | improvement -0.0089 below min_improvement 0.005 |
| 7 | `add_block` | ✗ | +0.00000 | 0.85577 | regression on protected task BBBP (-0.0496) |
| 8 | `change_selector` | ✗ | +0.00000 | 0.84063 | regression on protected task BBBP (-0.0647) |
| 9 | `add_block` | ✗ | +0.00000 | 0.87249 | regression on protected task BBBP (-0.0329) |
| 10 | `threshold_policy` | ✗ | +0.00000 | 0.86469 | regression on protected task BBBP (-0.0407) |
| 11 | `drop_block` | ✗ | +0.00000 | 0.86269 | regression on protected task BBBP (-0.0427) |
| 12 | `add_block` | ✗ | -0.00417 | 0.90120 | improvement -0.0042 below min_improvement 0.005 |
| 13 | `swap_model` | ✗ | +0.00000 | 0.84923 | regression on protected task BBBP (-0.0561) |
| 14 | `drop_block` | ✗ | +0.00000 | 0.83303 | regression on protected task BBBP (-0.0723) |
| 15 | `add_member` | ✗ | +0.00000 | 0.86545 | regression on protected task BBBP (-0.0399) |
| 16 | `add_member` | ✗ | +0.00000 | 0.86047 | regression on protected task BBBP (-0.0449) |
| 17 | `swap_model` | ✗ | +0.00035 | 0.90572 | improvement +0.0003 below min_improvement 0.005 |
| 18 | `swap_model` | ✗ | -0.01936 | 0.88601 | improvement -0.0194 below min_improvement 0.005 |
| 19 | `swap_model` | ✗ | -0.00865 | 0.89672 | improvement -0.0086 below min_improvement 0.005 |
| 20 | `retune_block` | ✗ | +0.00000 | 0.84777 | regression on protected task BBBP (-0.0576) |
