# RSI-Bio run report — `protein_engineering`

* generations: **25**  
* archive nodes: **26** (accepted 3, rejected 22, errors 1)  
* behaviour cells occupied: **7**  (diversity of the search)
* seed objective: **0.74871** → best: **0.81795** (Δ 0.06924)
* steering → hidden generalisation: **0.81795** → **0.78119**
* wall clock: 36.8 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 25,
  "n_accepted": 3,
  "acceptance_rate": 0.12,
  "mean_candidate_delta": 0.01474,
  "median_candidate_delta": 0.0,
  "frac_positive": 0.4583,
  "note": "under a true null, frac_positive should be ~0.5"
}
```

## Accepted lineage

| gen | node | objective | Δ | mutation | diff |
|----:|------|----------:|--:|----------|------|
| 0 | n00000 | 0.74871 | +0.00000 | `seed` | — |
| 3 | n00003 | 0.74871 | +0.00000 | `add_calibration` | ~calibrator: none -> isotonic |
| 9 | n00009 | 0.80840 | +0.05969 | `swap_model` | ~model: logreg -> gradient_boosting<br>~scaler: standard -> none<br>~model_params: {} -> {"learning_rate": 0.02, "max_de |
| 23 | n00023 | 0.81795 | +0.00955 | `swap_model` | ~model: gradient_boosting -> random_forest<br>~model_params: {"learning_rate": 0.02, "max_depth": 4, "n_estimators": 400 |

## Elite frontier (one per behaviour cell)

| objective | genome | cell |
|----------:|--------|------|
| 0.81836 | `tabular->random_forest[tabular→random_forest]` | `families=1|has_calibration=1|is_ensemble=0|model_cost=3|n_blocks=1|width_bucket=0` |
| 0.81531 | `tabular->random_forest&extra_trees[tabular→ensemble_mean]` | `families=1|has_calibration=1|is_ensemble=1|model_cost=6|n_blocks=1|width_bucket=0` |
| 0.80840 | `tabular->gradient_boosting[tabular→gradient_boosting]` | `families=1|has_calibration=1|is_ensemble=0|model_cost=5|n_blocks=1|width_bucket=0` |
| 0.76217 | `tabular->mlp[tabular→mlp]` | `families=1|has_calibration=1|is_ensemble=0|model_cost=4|n_blocks=1|width_bucket=0` |
| 0.76079 | `tabular->svm_rbf[tabular→svm_rbf]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=1|width_bucket=0` |
| 0.74871 | `seed[tabular→logreg]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=1|width_bucket=0` |
| 0.74871 | `seed|isotonic[tabular→logreg]` | `families=1|has_calibration=1|is_ensemble=0|model_cost=1|n_blocks=1|width_bucket=0` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `change_preproc` | ✗ | +0.00000 | 0.74871 | improvement +0.0000 below min_improvement 0.002 |
| 2 | `set_hyperparam` | ✗ | +0.00000 | 0.74871 | improvement +0.0000 below min_improvement 0.002 |
| 3 | `add_calibration` | ✗ | +0.00000 | 0.74871 | improvement +0.0000 below min_improvement 0.002 |
| 4 | `add_calibration` | ✗ | +0.00000 | 0.74871 | improvement +0.0000 below min_improvement 0.002 |
| 5 | `add_member` | ✗ | +0.01622 | 0.76493 | not significant (p=3.0000 >= alpha=0.00256) |
| 6 | `change_selector` | ✗ | +0.01622 | 0.76493 | not significant (p=3.0000 >= alpha=0.00270) |
| 7 | `add_member` | ✗ | +0.05050 | 0.79921 | not significant (p=3.0000 >= alpha=0.00285) |
| 8 | `set_hyperparam` | ✗ | -0.00017 | 0.74854 | improvement -0.0002 below min_improvement 0.002 |
| 9 | `swap_model` | ✓ | +0.05969 | 0.80840 | accepted: delta +0.0597, p=0.00150 < alpha=0.00320 |
| 10 | `set_hyperparam` | ✗ | -0.00734 | 0.80106 | improvement -0.0073 below min_improvement 0.002 |
| 11 | `change_preproc` | ✗ | -0.00919 | 0.79921 | improvement -0.0092 below min_improvement 0.002 |
| 12 | `add_member` | ✗ | -0.00459 | 0.80381 | improvement -0.0046 below min_improvement 0.002 |
| 13 | `swap_model` | ✗ | +0.00997 | 0.81836 | rejected_marginal |
| 14 | `swap_model` | ✗ | -0.04623 | 0.76217 | improvement -0.0462 below min_improvement 0.002 |
| 15 | `add_member` | ✗ | -0.01800 | 0.79040 | improvement -0.0180 below min_improvement 0.002 |
| 16 | `add_member` | ✗ | -0.01422 | 0.79418 | improvement -0.0142 below min_improvement 0.002 |
| 17 | `add_member` | ✗ | -0.04595 | 0.76245 | improvement -0.0460 below min_improvement 0.002 |
| 18 | `change_preproc` | ✗ | -0.00024 | 0.80816 | improvement -0.0002 below min_improvement 0.002 |
| 19 | `set_hyperparam` | ✗ | -0.06070 | 0.74770 | improvement -0.0607 below min_improvement 0.002 |
| 20 | `change_preproc` | ✗ | +0.00997 | 0.81836 | rejected_marginal |
| 21 | `swap_model` | ✗ | -0.04761 | 0.76079 | improvement -0.0476 below min_improvement 0.002 |
| 22 | `add_member` | ✗ | +0.00691 | 0.81531 | not significant (p=0.9105 >= alpha=0.01695) |
| 23 | `swap_model` | ✓ | +0.00955 | 0.81795 | accepted: delta +0.0096, p=0.02400 < alpha=0.02532 |
| 24 | `set_hyperparam` | ✗ | -0.06390 | 0.75405 | improvement -0.0639 below min_improvement 0.002 |
| 25 | `change_selector` | ✗ | -0.81795 | 0.00000 | error: ValueError: Unknown label type: continuous. Maybe you are tryin |
