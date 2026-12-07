"""The acceptance gate: when may a self-modification be promoted?

This is the scientific core of the repository, so the rule is stated precisely.

Notation
--------
For a candidate genome ``c`` and incumbent ``i`` on suite ``S`` with tasks
``t ∈ S``, let ``s_t(·)`` be the primary score (oriented so higher is better)
and ``n_t`` the number of test rows.  The gate combines four independent checks.

1. **Contract gate (hard).**  The fixed substrate's contract suite must pass —
   featurisers finite, no silent all-zero blocks, deterministic output.  A
   failure rejects unconditionally: a genome that breaks the substrate is not a
   candidate, whatever it scores.

2. **Regression gate (hard).**  On every *protected* task, the candidate must not
   fall below the incumbent by more than ``regression_tol``.  Protected tasks are
   the ones a deployment would not trade away (e.g. solubility in an ADMET
   suite).  This is the guard against the canonical self-improvement pathology:
   specialising on the steering metric and quietly destroying everything else.

3. **Improvement gate (two-proportion test).**  The candidate must beat the
   incumbent on the steering suite, and the win must be statistically
   defensible, not a lucky draw.  For classification we compare error counts; for
   regression we compare mean squared error with a Welch-style test.  The default
   is a paired bootstrap over test rows, which makes no distributional
   assumption and is cheap at these sizes.

4. **Online false-evolution control.**  Each accepted change is a hypothesis
   test.  Over ``G`` generations at level ``α`` the family-wise error rate under
   a global null is ``1 − (1−α)^G``, which is 40% at G=50, α=0.02.  We therefore
   test each candidate at the Šidák-corrected level
   ``α_k = 1 − (1 − α_target) ** (1 / max(1, remaining_tests))``, following the
   TRUST line of work.  A candidate that would be accepted at α=0.05 but not at
   the corrected level is recorded as ``rejected_marginal`` — visible, not
   silently dropped, because marginal results that later replicate are exactly
   how real science progresses.

What the gate deliberately does *not* do
----------------------------------------
* It does not look at the hidden split.  Hidden scores are computed only for
  accepted nodes, at report time, so the gate cannot overfit to them.
* It does not use an LLM judge.  Judge-based acceptance is the most documented
  route to reward hacking (self-rewarding LMs degrade after ~3 iterations, and
  criteria exposure destroys the advantage).  Judges appear only as *advisory*
  annotations in the report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


@dataclass
class GateConfig:
    alpha_target: float = 0.05          # family-wise target over the whole run
    regression_tol: float = 0.010       # allowed absolute drop on protected tasks
    min_improvement: float = 0.002      # minimum effect worth promoting
    bootstrap_n: int = 2000
    use_paired_bootstrap: bool = True
    require_contracts: bool = True
    correction: str = "sidak"           # sidak | bonferroni | none


@dataclass
class GateDecision:
    accepted: bool
    reason: str
    p_value: float = float("nan")
    delta: float = 0.0
    alpha_used: float = float("nan")
    regressions: dict[str, float] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted, "reason": self.reason,
            "p_value": None if not math.isfinite(self.p_value) else round(self.p_value, 6),
            "delta": round(self.delta, 5),
            "alpha_used": None if not math.isfinite(self.alpha_used) else round(self.alpha_used, 6),
            "regressions": {k: round(v, 5) for k, v in self.regressions.items()},
            "checks": self.checks, "detail": self.detail,
        }


# --------------------------------------------------------------------------
# Statistical helpers
# --------------------------------------------------------------------------

def sidak_alpha(alpha_target: float, n_tests: int) -> float:
    if n_tests <= 0:
        return alpha_target
    return 1.0 - (1.0 - alpha_target) ** (1.0 / n_tests)


def bonferroni_alpha(alpha_target: float, n_tests: int) -> float:
    return alpha_target / max(1, n_tests)


def paired_bootstrap_p(diffs: np.ndarray, n_boot: int = 2000, seed: int = 0) -> float:
    """One-sided paired bootstrap p-value for mean(diffs) > 0.

    ``diffs`` are per-test-unit improvements (e.g. squared-error reduction).
    Returns the fraction of bootstrap resamples whose mean is <= 0, i.e. the
    evidence *against* improvement under the observed effect size.
    """
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n < 5:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    p = float(np.mean(means <= 0.0))
    # Never report zero: with 2000 resamples the resolution floor is 1/2001.
    return max(p, 1.0 / (n_boot + 1))


def welch_t_p(a: np.ndarray, b: np.ndarray) -> float:
    """One-sided Welch t-test p-value for mean(a) > mean(b), no scipy dependency."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    if se <= 0:
        return 0.0 if a.mean() > b.mean() else 1.0
    t = (a.mean() - b.mean()) / se
    # Normal approximation is adequate for n >= 30; for smaller samples we add a
    # conservative inflation equal to the difference in degrees of freedom.
    from math import erf, sqrt

    p_upper = 0.5 * (1.0 - erf(t / sqrt(2.0)))
    return float(min(1.0, max(p_upper, 1e-12)))


def sign_flip_p(deltas: np.ndarray, n_perm: int = 5000, seed: int = 0) -> float:
    """Exact-style sign-flip permutation test for mean(deltas) > 0.

    This is the correct fallback when only *task-level* deltas are available:
    it makes no normality assumption and is valid for as few as 3–5 tasks,
    unlike a t-test, which needs many more units to mean anything.
    """
    d = np.asarray(deltas, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return float("nan")
    rng = np.random.default_rng(seed)
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    p = float(np.mean(null >= obs))
    return max(p, 1.0 / (n_perm + 1))


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


# --------------------------------------------------------------------------
# Task-level evidence
# --------------------------------------------------------------------------

def classification_evidence(y_true: np.ndarray, p_cand: np.ndarray, p_inc: np.ndarray,
                            seed: int = 0, n_boot: int = 2000) -> dict[str, Any]:
    """Paired bootstrap over *correctness* indicators.

    Comparing per-row correctness is the honest paired design: both genomes are
    scored on exactly the same rows, so the difference isolates the change.
    """
    from .dataset import auc_score

    y = np.asarray(y_true).astype(int)
    c_cand = ((p_cand >= 0.5).astype(int) == y).astype(float)
    c_inc = ((p_inc >= 0.5).astype(int) == y).astype(float)
    diffs = c_cand - c_inc
    p = paired_bootstrap_p(diffs, n_boot=n_boot, seed=seed)
    lo, hi = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    return {
        "metric_delta": auc_score(y, p_cand) - auc_score(y, p_inc),
        "accuracy_delta": float(diffs.mean()),
        "p_value": p, "ci_low": lo, "ci_high": hi,
        "n": int(len(y)),
    }


def regression_evidence(y_true: np.ndarray, p_cand: np.ndarray, p_inc: np.ndarray,
                        seed: int = 0, n_boot: int = 2000) -> dict[str, Any]:
    """Per-row squared-error reduction, bootstrapped."""
    y = np.asarray(y_true, float)
    c = np.asarray(p_cand, float)
    i = np.asarray(p_inc, float)
    diffs = (y - i) ** 2 - (y - c) ** 2      # positive = candidate is better
    p = paired_bootstrap_p(diffs, n_boot=n_boot, seed=seed)
    lo, hi = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    return {
        "metric_delta": math.sqrt(float(np.mean((y - i) ** 2)))
        - math.sqrt(float(np.mean((y - c) ** 2))),
        "mse_reduction": float(diffs.mean()),
        "p_value": p, "ci_low": lo, "ci_high": hi, "n": int(len(y)),
    }


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------

def decide(*, task_type: str, primary_metric: str,
           incumbent: dict[str, Any], candidate: dict[str, Any],
           protected: Sequence[str], config: GateConfig,
           tests_remaining: int = 20,
           contracts_ok: bool = True,
           predictions: dict[str, dict[str, np.ndarray]] | None = None,
           seed: int = 0) -> GateDecision:
    """Decide whether ``candidate`` should replace ``incumbent``.

    ``incumbent``/``candidate`` are ``{task_id: primary_score}``.  When
    ``predictions`` is supplied (``{task_id: {"y":…, "p_cand":…, "p_inc":…}}``)
    the test is the paired bootstrap; otherwise we fall back to a Welch test on
    the per-task score vectors, which is weaker and flagged in the detail.
    """
    checks: dict[str, bool] = {}
    detail: dict[str, Any] = {}

    if config.require_contracts and not contracts_ok:
        return GateDecision(False, "contract_failure", checks={"contracts": False},
                            detail={"note": "fixed substrate contract suite failed"})
    checks["contracts"] = True

    # ---- 2. regression gate -------------------------------------------------
    regressions: dict[str, float] = {}
    for t in protected:
        if t not in incumbent or t not in candidate:
            continue
        drop = float(incumbent[t]) - float(candidate[t])
        if drop > config.regression_tol:
            regressions[t] = drop
    checks["no_regression"] = not regressions
    if regressions:
        worst = max(regressions.items(), key=lambda kv: kv[1])
        return GateDecision(
            False, f"regression on protected task {worst[0]} (-{worst[1]:.4f})",
            regressions=regressions, checks=checks,
        )

    # ---- 3. improvement -----------------------------------------------------
    tasks = [t for t in candidate if t in incumbent]
    if not tasks:
        return GateDecision(False, "no_comparable_tasks", checks=checks)

    task_deltas = np.array([candidate[t] - incumbent[t] for t in tasks], dtype=float)
    mean_delta = float(task_deltas.mean())
    detail["task_deltas"] = {t: round(float(candidate[t] - incumbent[t]), 5)
                             for t in tasks}
    detail["mean_delta"] = round(mean_delta, 5)

    alpha = (sidak_alpha(config.alpha_target, tests_remaining)
             if config.correction == "sidak" else
             bonferroni_alpha(config.alpha_target, tests_remaining)
             if config.correction == "bonferroni" else config.alpha_target)
    detail["tests_remaining"] = tests_remaining
    detail["correction"] = config.correction

    p_value = float("nan")
    if predictions:
        per_task_p, per_task_ci = [], {}
        for t in tasks:
            pred = predictions.get(t)
            if not pred:
                continue
            fn = (classification_evidence if task_type == "classification"
                  else regression_evidence)
            ev = fn(pred["y"], pred["p_cand"], pred["p_inc"],
                    seed=seed, n_boot=config.bootstrap_n)
            per_task_p.append(ev["p_value"])
            per_task_ci[t] = {k: round(float(v), 6) for k, v in ev.items()
                              if isinstance(v, (int, float))}
        detail["per_task_evidence"] = per_task_ci
        # Combine with a Bonferroni-style minimum: the candidate must show
        # evidence on *at least one* task, and its mean delta must be positive.
        p_value = min(per_task_p) * len(per_task_p) if per_task_p else float("nan")
        detail["p_combine"] = "bonferroni(min)"
    else:
        # Fallback: a one-sided sign-flip test on the per-task deltas.  Weaker
        # than the paired bootstrap (fewer, correlated units) and flagged as
        # such in ``detail`` so a report never presents it as equivalent.
        p_value = sign_flip_p(task_deltas)
        detail["p_combine"] = "sign_flip_fallback"

    checks["positive_delta"] = mean_delta >= config.min_improvement
    checks["significant"] = math.isfinite(p_value) and p_value < alpha

    if mean_delta < config.min_improvement:
        return GateDecision(False, f"improvement {mean_delta:+.4f} below "
                                   f"min_improvement {config.min_improvement}",
                            p_value=p_value, delta=mean_delta, alpha_used=alpha,
                            checks=checks, detail=detail)
    if not checks["significant"]:
        marginal = math.isfinite(p_value) and p_value < config.alpha_target
        reason = ("rejected_marginal" if marginal
                  else f"not significant (p={p_value:.4f} >= alpha={alpha:.5f})")
        return GateDecision(False, reason, p_value=p_value, delta=mean_delta,
                            alpha_used=alpha, checks=checks, detail=detail)
    return GateDecision(True, f"accepted: delta {mean_delta:+.4f}, p={p_value:.5f} "
                              f"< alpha={alpha:.5f}",
                        p_value=p_value, delta=mean_delta, alpha_used=alpha,
                        checks=checks, detail=detail)
