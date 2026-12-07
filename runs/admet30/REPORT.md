# RSI-Bio run report — `admet_core`

* generations: **30**  
* archive nodes: **31** (accepted 2, rejected 28, errors 1)  
* behaviour cells occupied: **9**  (diversity of the search)
* seed objective: **0.81538** → best: **0.88148** (Δ 0.0661)
* steering → hidden generalisation: **0.88148** → **0.77919**
* wall clock: 179.8 s, LLM calls: 0

## Did the loop improve, or select noise?

```json
{
  "n_evaluated": 30,
  "n_accepted": 2,
  "acceptance_rate": 0.0667,
  "mean_candidate_delta": -0.00531,
  "median_candidate_delta": 0.0,
  "frac_positive": 0.3103,
  "note": "under a true null, frac_positive should be ~0.5"
}
```

## Accepted lineage

| gen | node | objective | Δ | mutation | diff |
|----:|------|----------:|--:|----------|------|
| 0 | n00000 | 0.81538 | +0.00000 | `seed` | — |
| 3 | n00003 | 0.81550 | +0.00012 | `change_selector` | ~selector: variance -> none |
| 4 | n00004 | 0.83577 | +0.02026 | `set_hyperparam` | ~model_params: {} -> {"C": 0.1, "penalty": "l1", "solver": "liblinear"} |
| 6 | n00006 | 0.79546 | -0.04031 | `drop_block` | -feature morgan{"n_bits": 2048, "radius": 2} |
| 9 | n00009 | 0.88148 | +0.08602 | `add_member` | ~model: logreg -> ensemble_mean<br>~ensemble_members: null -> [{"calibrator": "none", "class_weight": "balanced", "featu |

## Elite frontier (one per behaviour cell)

| objective | genome | cell |
|----------:|--------|------|
| 0.88148 | `morgan2/2048+descriptors->logreg-morgan_6&extra_trees[descriptors→ensemble_mean]` | `families=1|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=1|width_bucket=0` |
| 0.87868 | `morgan2/2048+descriptors->gradient_boosting[morgan+descriptors→gradient_boosting]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=5|n_blocks=2|width_bucket=4` |
| 0.86649 | `morgan2/2048+descriptors->mlp&hist_gradient_boosting[morgan+descriptors→ensemble_mean]` | `families=2|has_calibration=0|is_ensemble=1|model_cost=6|n_blocks=2|width_bucket=4` |
| 0.85945 | `morgan2/2048+descriptors->ridge[morgan+descriptors→ridge]` | `families=2|has_calibration=1|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=4` |
| 0.84984 | `morgan2/2048+descriptors->logreg*~univariate[morgan+descriptors→logreg]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=2|width_bucket=4` |
| 0.82700 | `morgan2/2048+descriptors->mlp[morgan+descriptors→mlp]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=4|n_blocks=2|width_bucket=4` |
| 0.79546 | `morgan2/2048+descriptors->logreg-morgan_6[descriptors→logreg]` | `families=1|has_calibration=0|is_ensemble=0|model_cost=1|n_blocks=1|width_bucket=0` |
| 0.79257 | `morgan2/2048+descriptors->knn_tanimoto[morgan+descriptors→knn_tanimoto]` | `families=2|has_calibration=0|is_ensemble=0|model_cost=2|n_blocks=2|width_bucket=4` |
| 0.79124 | `morgan2/2048+descriptors->knn_tanimoto|temperature[morgan+descriptors→knn_tanimoto]` | `families=2|has_calibration=1|is_ensemble=0|model_cost=2|n_blocks=2|width_bucket=4` |

## All generations

| gen | op | accepted | Δ | objective | reason |
|----:|----|:--------:|--:|----------:|--------|
| 1 | `swap_model` | ✗ | -0.01556 | 0.79982 | improvement -0.0156 below min_improvement 0.002 |
| 2 | `change_preproc` | ✗ | +0.00000 | 0.81538 | improvement +0.0000 below min_improvement 0.002 |
| 3 | `change_selector` | ✗ | +0.00012 | 0.81550 | improvement +0.0001 below min_improvement 0.002 |
| 4 | `set_hyperparam` | ✗ | +0.02039 | 0.83577 | not significant (p=0.0910 >= alpha=0.00197) |
| 5 | `drop_block` | ✗ | -0.01995 | 0.79543 | improvement -0.0200 below min_improvement 0.002 |
| 6 | `drop_block` | ✗ | -0.01992 | 0.79546 | improvement -0.0199 below min_improvement 0.002 |
| 7 | `swap_model` | ✗ | +0.01162 | 0.82700 | not significant (p=0.3650 >= alpha=0.00223) |
| 8 | `threshold_policy` | ✗ | -0.01992 | 0.79546 | improvement -0.0199 below min_improvement 0.002 |
| 9 | `add_member` | ✓ | +0.06610 | 0.88148 | accepted: delta +0.0661, p=0.00100 < alpha=0.00244 |
| 10 | `change_preproc` | ✗ | +0.00000 | 0.88148 | improvement +0.0000 below min_improvement 0.002 |
| 11 | `change_selector` | ✗ | +0.00000 | 0.88148 | improvement +0.0000 below min_improvement 0.002 |
| 12 | `add_block` | ✗ | -0.88148 | 0.00000 | error: unknown model 'ensemble_mean' |
| 13 | `change_preproc` | ✗ | -0.08602 | 0.79546 | improvement -0.0860 below min_improvement 0.002 |
| 14 | `swap_model` | ✗ | -0.00280 | 0.87868 | improvement -0.0028 below min_improvement 0.002 |
| 15 | `swap_model` | ✗ | -0.25678 | 0.62470 | improvement -0.2568 below min_improvement 0.002 |
| 16 | `change_selector` | ✗ | -0.03163 | 0.84984 | improvement -0.0316 below min_improvement 0.002 |
| 17 | `set_hyperparam` | ✗ | -0.00494 | 0.87654 | improvement -0.0049 below min_improvement 0.002 |
| 18 | `change_preproc` | ✗ | -0.08706 | 0.79442 | improvement -0.0871 below min_improvement 0.002 |
| 19 | `add_member` | ✗ | +0.00000 | 0.88148 | improvement +0.0000 below min_improvement 0.002 |
| 20 | `change_preproc` | ✗ | -0.04571 | 0.83577 | improvement -0.0457 below min_improvement 0.002 |
| 21 | `set_hyperparam` | ✗ | -0.00490 | 0.87657 | improvement -0.0049 below min_improvement 0.002 |
| 22 | `swap_model` | ✗ | -0.25678 | 0.62470 | improvement -0.2568 below min_improvement 0.002 |
| 23 | `change_selector` | ✗ | -0.08602 | 0.79546 | improvement -0.0860 below min_improvement 0.002 |
| 24 | `add_member` | ✗ | -0.01630 | 0.86518 | improvement -0.0163 below min_improvement 0.002 |
| 25 | `add_member` | ✗ | -0.01499 | 0.86649 | improvement -0.0150 below min_improvement 0.002 |
| 26 | `swap_model` | ✗ | -0.08891 | 0.79257 | improvement -0.0889 below min_improvement 0.002 |
| 27 | `change_selector` | ✗ | -0.00480 | 0.87667 | improvement -0.0048 below min_improvement 0.002 |
| 28 | `add_calibration` | ✗ | -0.09024 | 0.79124 | improvement -0.0902 below min_improvement 0.002 |
| 29 | `threshold_policy` | ✗ | -0.08602 | 0.79546 | improvement -0.0860 below min_improvement 0.002 |
| 30 | `swap_model` | ✗ | -0.02203 | 0.85945 | improvement -0.0220 below min_improvement 0.002 |
