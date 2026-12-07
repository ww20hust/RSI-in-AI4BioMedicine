# RSI-Bio run report — `task:clinvar_variants`

* generations: **12**  
* archive nodes: **22** (accepted 1, rejected 21, errors 0)  
* behaviour cells occupied: **11**  (diversity of the search)
* seed objective: **0.95875** → best: **0.97537** (Δ 0.01662)
* steering → hidden generalisation: **0.97537** → **None**
* wall clock: 13.1 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 13,
  "n_screened": 9,
  "n_accepted": 1,
  "acceptance_rate": 0.0769,
  "mean_candidate_delta": -0.03473,
  "median_candidate_delta": -0.00018,
  "frac_positive": 0.25,
  "note": "under a true null, frac_positive should be ~0.5"
}
```

## Accepted lineage

| gen | node | objective | Δ | mutation | diff |
|----:|------|----------:|--:|----------|------|
| 0 | n00000 | 0.95875 | +0.00000 | `seed` | — |
| 0 | n00003 | 0.97537 | +0.01662 | `screen` | ~model: random_forest -> gradient_boosting<br>~model_params: {} -> {"learning_rate": 0.05, "max_depth": 3, "n_estimators |

## Elite frontier (one per behaviour cell)

| objective | genome | cell |
|----------:|--------|------|
| 0.97944 | `aa_composition+win16->random_forest-physchem_window[aa_composition→random_forest]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=1|width_bucket=0` |
| 0.97537 | `screen_gradient_boosting[aa_composition+physchem_window→gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=2|width_bucket=0` |
| 0.97077 | `aa_composition+win16+win24->random_forest[aa_composition+physchem_window+physchem_window→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=0` |
| 0.96649 | `screen_mlp[aa_composition+physchem_window→mlp]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=4|n_blocks=2|width_bucket=0` |
| 0.96010 | `aa_composition+win16+kmer2->random_forest*[aa_composition+physchem_window+kmer→random_forest]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=2` |
| 0.95906 | `screen_kmer[aa_composition+physchem_window+kmer→random_forest]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=4` |
| 0.95875 | `seed[aa_composition+physchem_window→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=0` |
| 0.95589 | `screen_kmer&knn_tanimoto[aa_composition+physchem_window+kmer→ensemble_rank]` | `families=3|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=3|width_bucket=4` |
| 0.95444 | `screen_logreg[aa_composition+physchem_window→logreg]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=0` |
| 0.93805 | `aa_composition+win16+win24->ridge[aa_composition+physchem_window+physchem_window→ridge]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=0` |
| 0.92912 | `screen_knn_tanimoto[aa_composition+physchem_window→knn_tanimoto]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=2|n_blocks=2|width_bucket=0` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `set_hyperparam` | ✗ | -0.01527 | 0.96010 | improvement -0.0153 below min_improvement 0.005 |
| 2 | `swap_model` | ✗ | +0.00000 | 0.93805 | regression on protected task clinvar_variants (-0.0373) |
| 3 | `change_preproc` | ✗ | +0.00000 | 0.95444 | regression on protected task clinvar_variants (-0.0209) |
| 4 | `change_preproc` | ✗ | -0.01646 | 0.95891 | improvement -0.0165 below min_improvement 0.005 |
| 5 | `change_selector` | ✗ | -0.01662 | 0.95875 | improvement -0.0166 below min_improvement 0.005 |
| 6 | `drop_block` | ✗ | +0.00407 | 0.97944 | improvement +0.0041 below min_improvement 0.005 |
| 7 | `change_preproc` | ✗ | +0.00000 | 0.53525 | regression on protected task clinvar_variants (-0.4401) |
| 8 | `swap_model` | ✗ | -0.00396 | 0.97141 | improvement -0.0040 below min_improvement 0.005 |
| 9 | `add_member` | ✗ | -0.01948 | 0.95589 | improvement -0.0195 below min_improvement 0.005 |
| 10 | `change_selector` | ✗ | +0.00407 | 0.97944 | improvement +0.0041 below min_improvement 0.005 |
| 11 | `swap_model` | ✗ | +0.00000 | 0.93105 | regression on protected task clinvar_variants (-0.0443) |
| 12 | `swap_model` | ✗ | -0.00460 | 0.97077 | improvement -0.0046 below min_improvement 0.005 |
