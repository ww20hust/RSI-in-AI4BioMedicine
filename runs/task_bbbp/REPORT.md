# RSI-Bio run report — `task:BBBP`

* generations: **30**  
* archive nodes: **31** (accepted 2, rejected 29, errors 0)  
* behaviour cells occupied: **14**  (diversity of the search)
* seed objective: **0.84209** → best: **0.90759** (Δ 0.0655)
* steering → hidden generalisation: **0.90759** → **0.90759**
* wall clock: 76.4 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 31,
  "n_accepted": 2,
  "acceptance_rate": 0.0645,
  "mean_candidate_delta": -0.00815,
  "median_candidate_delta": -0.00226,
  "frac_positive": 0.2667,
  "note": "under a true null, frac_positive should be ~0.5"
}
```

## Accepted lineage

| gen | node | objective | Δ | mutation | diff |
|----:|------|----------:|--:|----------|------|
| 0 | n00000 | 0.84209 | +0.00000 | `seed` | — |
| 1 | n00001 | 0.90759 | +0.06550 | `swap_model` | ~model: logreg -> random_forest<br>~scaler: standard -> none<br>~model_params: {} -> {"max_depth": 12, "min_samples_leaf |
| 30 | n00030 | 0.90759 | +0.00000 | `add_calibration` | ~calibrator: none -> platt |

## Elite frontier (one per behaviour cell)

| objective | genome | cell |
|----------:|--------|------|
| 0.90759 | `morgan2/2048+descriptors->random_forest[morgan+descriptors→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=4` |
| 0.90759 | `morgan2/2048+descriptors->random_forest|platt[morgan+descriptors→random_forest]` | `families=2|has_calibration=1|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=4` |
| 0.90699 | `morgan2/2048+morgan3/4096->random_forest+descriptors[morgan+morgan+descriptors→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=8` |
| 0.88604 | `morgan2/2048+descriptors->random_forest-descriptors&extra_trees[morgan→ensemble_mean]` | `families=1|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=1|width_bucket=4` |
| 0.88404 | `morgan2/2048->random_forest+morgan[morgan+morgan→random_forest]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=8` |
| 0.88311 | `morgan2/2048+descriptors->random_forest-descriptors_24[morgan→random_forest]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=1|width_bucket=4` |
| 0.88311 | `morgan2/2048+descriptors->random_forest-descriptors_24|temperature[morgan→random_forest]` | `families=1|has_calibration=1|is_ensemble=0|model_cost=3|n_blocks=1|width_bucket=4` |
| 0.87598 | `morgan2/2048->naive_bayes[morgan→naive_bayes]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=1|width_bucket=4` |
| 0.86978 | `morgan2/2048->hist_gradient_boosting~morgan[morgan→hist_gradient_boosting]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=1|width_bucket=8` |
| 0.85632 | `morgan2/2048+descriptors->knn_tanimoto-descriptors[morgan→knn_tanimoto]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=2|n_blocks=1|width_bucket=4` |
| 0.84461 | `morgan2/2048+descriptors->knn_tanimoto[morgan+descriptors→knn_tanimoto]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=2|n_blocks=2|width_bucket=4` |
| 0.84209 | `seed[morgan+descriptors→logreg]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=4` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `swap_model` | ✗ | +0.06550 | 0.90759 | not significant (p=0.1280 >= alpha=0.05000) |
| 2 | `swap_model` | ✗ | +0.06398 | 0.90607 | not significant (p=0.1170 >= alpha=0.05000) |
| 3 | `set_hyperparam` | ✗ | +0.05693 | 0.89902 | not significant (p=0.1240 >= alpha=0.05000) |
| 4 | `swap_model` | ✗ | +0.00000 | 0.81050 | regression on protected task BBBP (-0.0316) |
| 5 | `change_selector` | ✗ | +0.06382 | 0.90591 | not significant (p=0.1385 >= alpha=0.05000) |
| 6 | `drop_block` | ✗ | +0.03892 | 0.88101 | not significant (p=0.1875 >= alpha=0.05000) |
| 7 | `swap_model` | ✗ | -0.00584 | 0.83625 | improvement -0.0058 below min_improvement 0.005 |
| 8 | `swap_model` | ✗ | +0.03608 | 0.87817 | not significant (p=0.9445 >= alpha=0.05000) |
| 9 | `add_member` | ✗ | +0.03016 | 0.87226 | not significant (p=1.0000 >= alpha=0.05000) |
| 10 | `change_selector` | ✗ | +0.03016 | 0.87226 | not significant (p=1.0000 >= alpha=0.05000) |
| 11 | `swap_model` | ✗ | +0.03389 | 0.87598 | not significant (p=0.4110 >= alpha=0.05000) |
| 12 | `swap_model` | ✗ | +0.03386 | 0.87595 | not significant (p=0.9425 >= alpha=0.05000) |
| 13 | `swap_model` | ✗ | +0.00252 | 0.84461 | improvement +0.0025 below min_improvement 0.005 |
| 14 | `swap_model` | ✗ | +0.03553 | 0.87762 | not significant (p=0.4780 >= alpha=0.05000) |
| 15 | `add_block` | ✗ | +0.04195 | 0.88404 | not significant (p=0.3080 >= alpha=0.05000) |
| 16 | `swap_model` | ✗ | -0.00347 | 0.83862 | improvement -0.0035 below min_improvement 0.005 |
| 17 | `retune_block` | ✗ | +0.02769 | 0.86978 | not significant (p=0.2980 >= alpha=0.05000) |
| 18 | `swap_model` | ✗ | -0.00900 | 0.83310 | improvement -0.0090 below min_improvement 0.005 |
| 19 | `add_member` | ✗ | +0.04395 | 0.88604 | not significant (p=0.3265 >= alpha=0.05000) |
| 20 | `change_preproc` | ✗ | +0.00000 | 0.84209 | improvement +0.0000 below min_improvement 0.005 |
| 21 | `retune_block` | ✗ | +0.02618 | 0.86827 | not significant (p=0.3505 >= alpha=0.05000) |
| 22 | `swap_model` | ✗ | +0.02053 | 0.86262 | not significant (p=0.8465 >= alpha=0.05000) |
| 23 | `add_block` | ✗ | +0.06490 | 0.90699 | not significant (p=0.1090 >= alpha=0.05000) |
| 24 | `drop_block` | ✗ | +0.04102 | 0.88311 | not significant (p=0.1935 >= alpha=0.05000) |
| 25 | `add_calibration` | ✗ | +0.04102 | 0.88311 | not significant (p=0.1845 >= alpha=0.05000) |
| 26 | `change_selector` | ✗ | +0.00221 | 0.84430 | improvement +0.0022 below min_improvement 0.005 |
| 27 | `threshold_policy` | ✗ | +0.03389 | 0.87598 | not significant (p=0.4145 >= alpha=0.05000) |
| 28 | `drop_block` | ✗ | +0.01423 | 0.85632 | not significant (p=0.4800 >= alpha=0.05000) |
| 29 | `change_preproc` | ✗ | +0.01961 | 0.86170 | not significant (p=0.8185 >= alpha=0.05000) |
| 30 | `add_calibration` | ✓ | +0.06550 | 0.90759 | accepted: delta +0.0655, p=0.04100 < alpha=0.05000 |
