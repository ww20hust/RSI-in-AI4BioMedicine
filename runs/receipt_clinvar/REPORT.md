# RSI-Bio run report — `task:clinvar_variants`

* generations: **15**  
* archive nodes: **25** (accepted 1, rejected 24, errors 0)  
* behaviour cells occupied: **17**  (diversity of the search)
* seed objective: **0.95875** → best: **0.97537** (Δ 0.01662)
* steering → hidden generalisation: **0.97537** → **None**
* wall clock: 21.6 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 16,
  "n_screened": 9,
  "n_accepted": 1,
  "acceptance_rate": 0.0625,
  "mean_candidate_delta": -0.01754,
  "median_candidate_delta": -0.00037,
  "frac_positive": 0.2,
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
| 0.97537 | `screen_gradient_boosting[aa_composition+physchem_window→gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=2|width_bucket=0` |
| 0.97500 | `screen_gradient_boosting&random_forest[aa_composition+physchem_window→ensemble_rank]` | `families=2|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=2|width_bucket=0` |
| 0.97082 | `screen_kmer&hist_gradient_boosting[aa_composition+physchem_window+kmer→ensemble_rank]` | `families=3|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=3|width_bucket=2` |
| 0.96649 | `screen_mlp[aa_composition+physchem_window→mlp]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=4|n_blocks=2|width_bucket=0` |
| 0.96057 | `aa_composition+win16+kmer2+kmer4->random_forest-aa_composition[physchem_window+kmer+kmer→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=6` |
| 0.96031 | `aa_composition+win16+kmer2->random_forest+kmer_7[aa_composition+physchem_window+kmer+kmer→random_forest]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=4|width_bucket=6` |
| 0.96028 | `screen_kmer|isotonic[aa_composition+physchem_window+kmer→random_forest]` | `families=3|has_calibration=1|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=2` |
| 0.95928 | `screen_kmer[aa_composition+physchem_window+kmer→random_forest]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=2` |
| 0.95928 | `screen_physchem_window[aa_composition+physchem_window+physchem_window→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=0` |
| 0.95906 | `screen_kmer[aa_composition+physchem_window+kmer→random_forest]` | `families=3|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=3|width_bucket=4` |
| 0.95875 | `seed[aa_composition+physchem_window→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=0` |
| 0.95864 | `aa_composition+win16+kmer4->random_forest-aa_composition[physchem_window+kmer→random_forest]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=3|n_blocks=2|width_bucket=4` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `change_preproc` | ✗ | -0.00888 | 0.96649 | improvement -0.0089 below min_improvement 0.005 |
| 2 | `retune_block` | ✗ | +0.00000 | 0.92912 | regression on protected task clinvar_variants (-0.0462) |
| 3 | `add_member` | ✗ | -0.00037 | 0.97500 | improvement -0.0004 below min_improvement 0.005 |
| 4 | `add_block` | ✗ | -0.01662 | 0.95875 | improvement -0.0166 below min_improvement 0.005 |
| 5 | `threshold_policy` | ✗ | -0.01609 | 0.95928 | improvement -0.0161 below min_improvement 0.005 |
| 6 | `add_member` | ✗ | -0.00455 | 0.97082 | improvement -0.0045 below min_improvement 0.005 |
| 7 | `add_block` | ✗ | -0.01506 | 0.96031 | improvement -0.0151 below min_improvement 0.005 |
| 8 | `add_calibration` | ✗ | -0.01509 | 0.96028 | improvement -0.0151 below min_improvement 0.005 |
| 9 | `change_preproc` | ✗ | -0.00455 | 0.97082 | improvement -0.0045 below min_improvement 0.005 |
| 10 | `drop_block` | ✗ | -0.01480 | 0.96057 | improvement -0.0148 below min_improvement 0.005 |
| 11 | `drop_block` | ✗ | -0.01673 | 0.95864 | improvement -0.0167 below min_improvement 0.005 |
| 12 | `add_block` | ✗ | +0.00000 | 0.92838 | regression on protected task clinvar_variants (-0.0470) |
| 13 | `swap_model` | ✗ | +0.00000 | 0.93969 | regression on protected task clinvar_variants (-0.0357) |
| 14 | `drop_block` | ✗ | +0.00000 | 0.74249 | regression on protected task clinvar_variants (-0.2329) |
| 15 | `add_member` | ✗ | +0.00000 | 0.95502 | regression on protected task clinvar_variants (-0.0203) |
