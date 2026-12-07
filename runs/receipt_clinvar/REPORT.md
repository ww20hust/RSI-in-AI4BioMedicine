# RSI-Bio run report — `task:clinvar_variants`

* generations: **20**  
* archive nodes: **31** (accepted 1, rejected 30, errors 0)  
* behaviour cells occupied: **16**  (diversity of the search)
* seed objective: **0.93503** → best: **0.94037** (Δ 0.00534)
* steering → hidden generalisation: **0.94037** → **None**
* wall clock: 87.7 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 21,
  "n_screened": 10,
  "n_accepted": 1,
  "acceptance_rate": 0.0476,
  "mean_candidate_delta": 0.00101,
  "median_candidate_delta": 0.0,
  "frac_positive": 0.4,
  "note": "under a true null, frac_positive should be ~0.5"
}
```

## Accepted lineage

| gen | node | objective | Δ | mutation | diff |
|----:|------|----------:|--:|----------|------|
| 0 | n00000 | 0.93503 | +0.00000 | `seed` | — |
| 0 | n00004 | 0.94037 | +0.00534 | `screen` | ~model: ridge -> gradient_boosting<br>~scaler: standard -> none<br>~model_params: {} -> {"learning_rate": 0.05, "max_dep |

## Elite frontier (one per behaviour cell)

| objective | genome | cell |
|----------:|--------|------|
| 0.94067 | `aa_composition+kmer3->gradient_boosting~kmer&hist_gradient_boosting[aa_composition+kmer→ensemble_mean]` | `families=2|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=2|width_bucket=4` |
| 0.94037 | `screen_gradient_boosting[aa_composition+kmer→gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=2|width_bucket=2` |
| 0.93950 | `aa_composition+kmer3->gradient_boosting+kmer[aa_composition+kmer+kmer→gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=3|width_bucket=6` |
| 0.93816 | `aa_composition+kmer4->gradient_boosting+physchem_window[aa_composition+kmer+physchem_window→gradient_boosting]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=3|width_bucket=4` |
| 0.93816 | `aa_composition+kmer4->gradient_boosting+physchem_window|platt[aa_composition+kmer+physchem_window→gradient_boosting]` | `families=3|has_calibration=1|is_ensemble=0|model_cost=5|n_blocks=3|width_bucket=4` |
| 0.93787 | `screen_kmer&hist_gradient_boosting[aa_composition+kmer+kmer→ensemble_rank]` | `families=2|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=3|width_bucket=4` |
| 0.93749 | `aa_composition+kmer3+kmer4->ridge[aa_composition+kmer+kmer→ridge]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=6` |
| 0.93703 | `screen_random_forest&extra_trees[aa_composition+kmer→ensemble_mean]` | `families=2|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=2|width_bucket=2` |
| 0.93699 | `aa_composition+kmer3+kmer4->extra_trees[aa_composition+kmer+kmer→extra_trees]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=6` |
| 0.93634 | `aa_composition+kmer3->gradient_boosting~kmer[aa_composition+kmer→gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=2|width_bucket=4` |
| 0.93547 | `screen_logreg[aa_composition+kmer→logreg]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=2` |
| 0.93518 | `screen_physchem_window[aa_composition+kmer+physchem_window→ridge]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=3|width_bucket=2` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `change_preproc` | ✗ | +0.00000 | 0.88797 | regression on protected task clinvar_variants (-0.0524) |
| 2 | `retune_block` | ✗ | -0.00404 | 0.93634 | improvement -0.0040 below min_improvement 0.005 |
| 3 | `add_member` | ✗ | -0.00334 | 0.93703 | improvement -0.0033 below min_improvement 0.005 |
| 4 | `swap_model` | ✗ | -0.01687 | 0.92351 | improvement -0.0169 below min_improvement 0.005 |
| 5 | `add_member` | ✗ | -0.00250 | 0.93787 | improvement -0.0025 below min_improvement 0.005 |
| 6 | `change_preproc` | ✗ | -0.00404 | 0.93634 | improvement -0.0040 below min_improvement 0.005 |
| 7 | `change_selector` | ✗ | -0.00404 | 0.93634 | improvement -0.0040 below min_improvement 0.005 |
| 8 | `add_block` | ✗ | -0.00087 | 0.93950 | improvement -0.0009 below min_improvement 0.005 |
| 9 | `change_selector` | ✗ | -0.00549 | 0.93488 | improvement -0.0055 below min_improvement 0.005 |
| 10 | `swap_model` | ✗ | -0.01803 | 0.92234 | improvement -0.0180 below min_improvement 0.005 |
| 11 | `add_block` | ✗ | -0.00221 | 0.93816 | improvement -0.0022 below min_improvement 0.005 |
| 12 | `swap_model` | ✗ | -0.00884 | 0.93153 | improvement -0.0088 below min_improvement 0.005 |
| 13 | `change_selector` | ✗ | +0.00000 | 0.90277 | regression on protected task clinvar_variants (-0.0376) |
| 14 | `change_preproc` | ✗ | -0.00250 | 0.93787 | improvement -0.0025 below min_improvement 0.005 |
| 15 | `add_calibration` | ✗ | -0.00221 | 0.93816 | improvement -0.0022 below min_improvement 0.005 |
| 16 | `add_member` | ✗ | +0.00030 | 0.94067 | improvement +0.0003 below min_improvement 0.005 |
| 17 | `swap_model` | ✗ | -0.00286 | 0.93752 | improvement -0.0029 below min_improvement 0.005 |
| 18 | `swap_model` | ✗ | -0.00288 | 0.93749 | improvement -0.0029 below min_improvement 0.005 |
| 19 | `change_preproc` | ✗ | -0.00250 | 0.93787 | improvement -0.0025 below min_improvement 0.005 |
| 20 | `swap_model` | ✗ | -0.00338 | 0.93699 | improvement -0.0034 below min_improvement 0.005 |
