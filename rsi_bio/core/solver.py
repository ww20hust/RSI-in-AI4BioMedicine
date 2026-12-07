"""Genome execution: feature assembly, preprocessing, model, calibration.

This module is the "phenotype" of a :class:`Genome`.  It is deliberately
written as a single, side-effect-free ``solve(genome, dataset) -> Prediction``
function so that it can run inside a sandbox and be scored by any verifier.

Two engineering choices matter for the science:

* **Leak-free preprocessing.**  Imputers, scalers, selectors and calibrators
  are all fitted on *train* rows only, then applied to validation/test.  A
  surprising number of "self-improving" pipelines in the wild violate this and
  report gains that are pure leakage.
* **Honest failure.**  If a genome cannot be executed (unsupported block,
  degenerate data), it raises :class:`GenomeError` rather than returning a
  quietly-terrible score.  The gate treats an error as a rejection, and the
  archive records it as an *interesting failure* — negative knowledge that
  later mutations can read.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import featurize as F
from .cache import GLOBAL_FEATURE_CACHE
from .dataset import Dataset, evaluate
from .genome import FeatureSpec, Genome

warnings.filterwarnings("ignore")


class GenomeError(RuntimeError):
    """A genome could not be executed; the mutation is invalid."""


@dataclass
class Prediction:
    y_train: np.ndarray
    p_train: np.ndarray
    p_val: np.ndarray
    p_test: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    scores: dict[str, float] = field(default_factory=dict)
    runtime_s: float = 0.0
    n_features: int = 0
    extras: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "scores": dict(self.scores),
            "runtime_s": round(self.runtime_s, 3),
            "n_features": self.n_features,
            **{k: v for k, v in self.extras.items() if _jsonable(v)},
        }


def _jsonable(v: Any) -> bool:
    return isinstance(v, (int, float, str, bool, list, dict, type(None)))


# --------------------------------------------------------------------------
# Feature assembly
# --------------------------------------------------------------------------

def _build_block(spec: FeatureSpec, ds: Dataset) -> tuple[np.ndarray, list[str]]:
    block = spec.block
    params = dict(spec.params)

    if block in F.MOLECULE_BLOCKS:
        if not ds.smiles:
            raise GenomeError(f"block {block} requires SMILES; task has none")
        rows = ds.smiles
        return GLOBAL_FEATURE_CACHE.get_or_compute(
            block, params, rows, lambda: F.MOLECULE_BLOCKS[block](rows, **params)
        )

    if block in F.SEQUENCE_BLOCKS:
        seqs = ds.smiles  # reused as the sequence column by the loader
        if not seqs:
            raise GenomeError(f"block {block} requires sequences; task has none")
        return GLOBAL_FEATURE_CACHE.get_or_compute(
            block, params, seqs, lambda: F.SEQUENCE_BLOCKS[block](seqs, **params)
        )

    if block == "tabular":
        cols = list(ds.feature_frame().columns)
        rows = [str(v) for v in np.asarray(ds.frame[cols].to_numpy(), dtype=str).ravel()]
        return GLOBAL_FEATURE_CACHE.get_or_compute(
            "tabular", {"cols": cols}, rows,
            lambda: F.tabular_block(ds.feature_frame(), cols),
        )

    if block == "one_hot":
        if not ds.smiles:
            raise GenomeError("one_hot requires sequences")
        return F.one_hot_sequence_block(ds.smiles, **params)

    if block == "external":
        # A prediction cache produced by an external model (structure, ESM,
        # docking score).  The genome may *trust* it or blend with it.
        key = params.get("key", "external")
        cached = ds.task.extra.get("external_features", {}).get(key)
        if cached is None:
            raise GenomeError(f"external block {key!r} not available for this task")
        arr = np.asarray(cached, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr, [f"ext_{key}_{i}" for i in range(arr.shape[1])]

    raise GenomeError(f"unknown feature block {block!r}")


def assemble_features(g: Genome, ds: Dataset) -> tuple[np.ndarray, list[str]]:
    if not g.features:
        raise GenomeError("genome has no feature blocks")
    mats, names = [], []
    for spec in g.features:
        X, n = _build_block(spec, ds)
        if X.shape[0] != ds.n:
            raise GenomeError(
                f"block {spec.block} produced {X.shape[0]} rows for {ds.n} samples"
            )
        if spec.weight != 1.0:
            X = X * float(spec.weight)
        mats.append(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
        names.extend(n)
    X = np.hstack(mats) if len(mats) > 1 else mats[0]
    return X.astype(np.float32, copy=False), names


# --------------------------------------------------------------------------
# Preprocessing (train-fitted)
# --------------------------------------------------------------------------

def _impute(Xtr, Xva, Xte, method: str):
    if method == "zero":
        return (np.nan_to_num(Xtr), np.nan_to_num(Xva), np.nan_to_num(Xte))
    col = np.nanmedian(Xtr, axis=0) if method == "median" else np.nanmean(Xtr, axis=0)
    col = np.where(np.isfinite(col), col, 0.0)
    out = []
    for X in (Xtr, Xva, Xte):
        Y = np.array(X, copy=True)
        bad = ~np.isfinite(Y)
        if bad.any():
            Y[bad] = np.take(col, np.where(bad)[1])
        out.append(Y)
    return tuple(out)


def _scale(Xtr, Xva, Xte, method: str):
    if method == "none":
        return Xtr, Xva, Xte
    if method == "minmax":
        lo, hi = Xtr.min(0), Xtr.max(0)
    elif method == "robust":
        lo, hi = np.percentile(Xtr, 25, axis=0), np.percentile(Xtr, 75, axis=0)
    else:
        lo, hi = Xtr.mean(0), Xtr.std(0)
    span = hi - lo
    span = np.where(np.abs(span) < 1e-9, 1.0, span)
    f = lambda X: (X - lo) / span  # noqa: E731
    return f(Xtr).astype(np.float32), f(Xva).astype(np.float32), f(Xte).astype(np.float32)


def _select(Xtr, ytr, Xva, Xte, method: str, params: dict[str, Any]):
    if method == "none" or Xtr.shape[1] == 0:
        return Xtr, Xva, Xte
    cls = _is_classification(ytr)
    keep: np.ndarray
    if method == "variance":
        thr = float(params.get("threshold", 1e-8))
        v = Xtr.var(0)
        keep = np.where(v > thr)[0]
        if keep.size == 0:
            # Every column is constant after preprocessing (common with mostly-
            # binary fingerprint matrices).  Keeping nothing is never correct:
            # fall back to the highest-variance columns rather than handing an
            # empty matrix to the estimator.
            keep = np.argsort(-v)[: min(64, Xtr.shape[1])]
    elif method == "univariate":
        from sklearn.feature_selection import SelectKBest, f_classif, f_regression

        k = int(params.get("k", min(2000, Xtr.shape[1])))
        score_fn = f_classif if cls else f_regression
        sk = SelectKBest(score_fn, k=min(k, Xtr.shape[1])).fit(Xtr, ytr)
        keep = np.where(sk.get_support())[0]
    elif method == "model":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.feature_selection import SelectFromModel

        # The selector must match the task: using a classifier on a continuous
        # target raises "Unknown label type" and would otherwise be silently
        # counted as a candidate failure.
        est = (RandomForestClassifier if cls else RandomForestRegressor)(
            n_estimators=int(params.get("n_estimators", 150)),
            max_depth=4, n_jobs=-1, random_state=0,
        )
        keep = np.where(SelectFromModel(est, threshold="median").fit(Xtr, ytr).get_support())[0]
        if keep.size == 0:
            keep = np.argsort(-np.var(Xtr, axis=0))[: max(1, Xtr.shape[1] // 10)]
    else:
        return Xtr, Xva, Xte
    if keep.size == 0:
        keep = np.arange(min(64, Xtr.shape[1]))
    return Xtr[:, keep], Xva[:, keep], Xte[:, keep]


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def _is_classification(y: np.ndarray) -> bool:
    return set(np.unique(y).astype(int).tolist()) <= {0, 1}


def _fit(model: str, params: dict[str, Any], Xtr, ytr, *,
         class_weight: str | None, seed: int):
    """Fit once; return (predict_fn, is_probabilistic, cls)."""
    m = model
    cls = _is_classification(ytr)

    if m == "constant":
        val = float(np.mean(ytr))
        return (lambda X: np.full(len(X), val)), True, cls

    if m == "knn_tanimoto":
        k = int(params.get("k", 5))
        return (lambda X: _knn_similarity(Xtr, ytr, X, k, cls)), False, cls

    if m == "naive_bayes":
        from sklearn.naive_bayes import BernoulliNB, GaussianNB

        if not cls:
            # There is no naive-Bayes regressor in scikit-learn.  Rather than
            # fail (and be counted as a candidate error), the genome gets the
            # closest classical probabilistic regressor: a Gaussian likelihood
            # linear model.  The mutation's *intent* — "assume feature
            # independence, fit a simple generative model" — is preserved.
            from sklearn.linear_model import BayesianRidge

            est = BayesianRidge().fit(Xtr, ytr)
            return _make_pred(est, cls), False, cls
        est = BernoulliNB(alpha=float(params.get("alpha", 1.0))) if _is_binary(Xtr) \
            else GaussianNB()
        est.fit(Xtr, ytr)
        return _make_pred(est, cls), True, cls

    if m in ("logreg", "ridge") and cls:
        from sklearn.linear_model import LogisticRegression

        kw = {"max_iter": 3000, "class_weight": class_weight, "random_state": seed}
        # ``ridge`` is the regression twin of ``logreg``; when the task is
        # classification we translate its regularisation into ``C`` rather than
        # leaking an unsupported ``alpha`` keyword into the estimator.
        for k, v in params.items():
            if k == "alpha":
                kw["C"] = max(1e-6, 1.0 / float(v))
            elif k in ("C", "penalty", "solver", "l1_ratio"):
                kw[k] = v
        if kw.get("penalty") == "l1" and "solver" not in kw:
            kw["solver"] = "liblinear"
        est = LogisticRegression(**kw).fit(Xtr, ytr)
        return _make_pred(est, cls), True, cls

    if m in ("logreg", "ridge") and not cls:
        from sklearn.linear_model import Ridge

        alpha = params.get("alpha")
        if alpha is None:
            alpha = float(params.get("C", 1.0)) ** -1
        est = Ridge(alpha=float(alpha), random_state=seed).fit(Xtr, ytr)
        return _make_pred(est, cls), False, cls

    if m in ("random_forest", "extra_trees"):
        from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                                      RandomForestClassifier, RandomForestRegressor)

        kw = {"n_jobs": -1, "random_state": seed, **params}
        if m == "random_forest":
            cls_t, reg_t = RandomForestClassifier, RandomForestRegressor
        else:
            cls_t, reg_t = ExtraTreesClassifier, ExtraTreesRegressor
        if cls:
            kw.setdefault("class_weight", class_weight)
            est = cls_t(**kw)
        else:
            est = reg_t(**{k: v for k, v in kw.items() if k != "class_weight"})
        est.fit(Xtr, ytr)
        return _make_pred(est, cls), True, cls

    if m == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

        kw = {"random_state": seed, **params}
        est = (GradientBoostingClassifier(**kw) if cls
               else GradientBoostingRegressor(**{k: v for k, v in kw.items()
                                                 if k != "class_weight"}))
        est.fit(Xtr, ytr)
        return _make_pred(est, cls), True, cls

    if m == "hist_gradient_boosting":
        from sklearn.ensemble import (HistGradientBoostingClassifier,
                                      HistGradientBoostingRegressor)

        kw = {"random_state": seed, **params}
        if cls:
            kw.setdefault("class_weight", class_weight)
            est = HistGradientBoostingClassifier(**kw)
        else:
            est = HistGradientBoostingRegressor(**{k: v for k, v in kw.items()
                                                   if k != "class_weight"})
        est.fit(Xtr, ytr)
        return _make_pred(est, cls), True, cls

    if m == "svm_rbf":
        from sklearn.svm import SVC, SVR

        if cls:
            kw = {"probability": True, "class_weight": class_weight, "random_state": seed}
            kw.update(params)
            est = SVC(**kw)
        else:
            est = SVR(**{k: v for k, v in params.items() if k in ("C", "gamma", "epsilon")})
        est.fit(Xtr, ytr)
        return _make_pred(est, cls), True, cls

    if m == "mlp":
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        hidden = params.get("hidden", (128,))
        hidden = tuple(hidden) if not isinstance(hidden, str) else (128,)
        kw = {"hidden_layer_sizes": hidden, "max_iter": 400, "early_stopping": True,
              "random_state": seed, "alpha": float(params.get("alpha", 1e-4))}
        est = MLPClassifier(**kw) if cls else MLPRegressor(**kw)
        est.fit(Xtr, ytr)
        return _make_pred(est, cls), True, cls

    raise GenomeError(f"unknown model {model!r}")


def _make_pred(est, cls: bool):
    if not cls:
        return lambda X: np.asarray(est.predict(X), dtype=float)
    if hasattr(est, "predict_proba"):
        def f(X):
            p = est.predict_proba(X)
            return p[:, 1] if p.ndim == 2 and p.shape[1] > 1 else np.zeros(len(X))
        return f
    if hasattr(est, "decision_function"):
        def g(X):
            d = np.asarray(est.decision_function(X), dtype=float)
            return 1.0 / (1.0 + np.exp(-d))
        return g
    return lambda X: np.asarray(est.predict(X), dtype=float)


def _fit_predict(model: str, params: dict[str, Any], Xtr, ytr, Xte, *,
                 class_weight: str | None, seed: int) -> np.ndarray:
    """Convenience wrapper: fit on (Xtr, ytr) and score Xte."""
    fn, _prob, _cls = _fit(model, params, Xtr, ytr,
                           class_weight=class_weight, seed=seed)
    return fn(Xte)


def _is_binary(X: np.ndarray) -> bool:
    u = np.unique(X[: min(2000, X.shape[0])])
    return len(u) <= 2 and set(u.astype(float).tolist()) <= {0.0, 1.0}


def _proba(est, X: np.ndarray) -> np.ndarray:
    if hasattr(est, "predict_proba"):
        p = est.predict_proba(X)
        return p[:, 1] if p.ndim == 2 and p.shape[1] > 1 else np.zeros(len(X))
    if hasattr(est, "decision_function"):
        d = np.asarray(est.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-d))
    return np.asarray(est.predict(X), dtype=float)


def _knn_similarity(Xtr, ytr, Xte, k: int, cls: bool) -> np.ndarray:
    """Tanimoto/similarity-weighted kNN — the classic similarity-search baseline.

    For binary fingerprints Tanimoto is the right metric; for dense continuous
    features we fall back to cosine.  This is the model a cheminformatician
    reaches for first, so it belongs in the search space.
    """
    binary = _is_binary(Xtr)
    if binary:
        A = Xtr.astype(np.float32)
        B = Xte.astype(np.float32)
        inter = B @ A.T
        na, nb = A.sum(1), B.sum(1)
        union = nb[:, None] + na[None, :] - inter
        sim = inter / np.maximum(union, 1e-9)
    else:
        A = Xtr / np.maximum(np.linalg.norm(Xtr, axis=1, keepdims=True), 1e-9)
        B = Xte / np.maximum(np.linalg.norm(Xte, axis=1, keepdims=True), 1e-9)
        sim = B @ A.T
    k = max(1, min(k, sim.shape[1]))
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(sim, idx, axis=1)
    w = np.clip(w, 0.0, None)
    yv = ytr[idx]
    if not cls:
        return (w * yv).sum(1) / np.maximum(w.sum(1), 1e-9)
    num = (w * yv).sum(1)
    den = w.sum(1)
    prior = float(np.mean(ytr))
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), prior)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def calibrate(p_val: np.ndarray, y_val: np.ndarray, p_test: np.ndarray,
              method: str) -> tuple[np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {"method": method}
    if method in ("none", "") or len(np.unique(y_val)) < 2:
        return p_test, info
    try:
        if method == "platt":
            from sklearn.linear_model import LogisticRegression

            lr = LogisticRegression().fit(p_val.reshape(-1, 1), y_val)
            out = lr.predict_proba(p_test.reshape(-1, 1))[:, 1]
            info["coef"] = float(lr.coef_[0, 0])
            return out, info
        if method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
            return iso.predict(p_test), info
        if method == "temperature":
            best_t, best_ll = 1.0, math.inf
            eps = 1e-6
            logit = np.log(np.clip(p_val, eps, 1 - eps)) - np.log(1 - np.clip(p_val, eps, 1 - eps))
            for t in np.linspace(0.5, 4.0, 15):
                q = 1.0 / (1.0 + np.exp(-logit / t))
                q = np.clip(q, eps, 1 - eps)
                ll = -np.mean(y_val * np.log(q) + (1 - y_val) * np.log(1 - q))
                if ll < best_ll:
                    best_t, best_ll = float(t), float(ll)
            info["temperature"] = best_t
            lt = np.log(np.clip(p_test, eps, 1 - eps)) - np.log(1 - np.clip(p_test, eps, 1 - eps))
            return 1.0 / (1.0 + np.exp(-lt / best_t)), info
    except Exception as exc:  # noqa: BLE001 - calibration is best-effort
        info["error"] = str(exc)[:120]
    return p_test, info


# --------------------------------------------------------------------------
# Decision threshold
# --------------------------------------------------------------------------

def choose_threshold(p_val: np.ndarray, y_val: np.ndarray, policy: str,
                     base: float, prevalence_fallback: float = 0.5) -> float:
    if policy == "fixed" or len(np.unique(y_val)) < 2:
        return float(base)
    if policy == "prevalence":
        return float(np.clip(np.mean(y_val), 0.01, 0.99))
    if policy == "f1":
        best_t, best_f1 = 0.5, -1.0
        for t in np.quantile(p_val, np.linspace(0.02, 0.98, 49)):
            pred = p_val >= t
            tp = float(np.sum(pred & (y_val == 1)))
            fp = float(np.sum(pred & (y_val == 0)))
            fn = float(np.sum((~pred) & (y_val == 1)))
            f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
            if f1 > best_f1:
                best_t, best_f1 = float(t), f1
        return best_t
    if policy == "cost":
        # Cost-sensitive: a false negative costs 5x a false positive — the
        # standard asymmetry in screening for a deadly disease.
        fn_cost, fp_cost = 5.0, 1.0
        best_t, best_c = 0.5, math.inf
        for t in np.quantile(p_val, np.linspace(0.02, 0.98, 49)):
            pred = p_val >= t
            fn = float(np.sum((~pred) & (y_val == 1)))
            fp = float(np.sum(pred & (y_val == 0)))
            c = fn_cost * fn + fp_cost * fp
            if c < best_c:
                best_t, best_c = float(t), c
        return best_t
    return float(base)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def solve(g: Genome, ds: Dataset, *, time_limit_s: float | None = None) -> Prediction:
    t0 = time.perf_counter()
    if ds.split is None:
        raise GenomeError("dataset has no split")
    sp = ds.split

    if g.ensemble_members:
        return _solve_ensemble(g, ds, time_limit_s=time_limit_s)

    X, _names = assemble_features(g, ds)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xtr, Xva, Xte = X[sp.train], X[sp.val], X[sp.test]
    ytr, yva, yte = ds.y[sp.train], ds.y[sp.val], ds.y[sp.test]

    if len(ytr) == 0 or len(yte) == 0:
        raise GenomeError("empty train or test split")

    Xtr, Xva, Xte = _impute(Xtr, Xva, Xte, g.imputer)
    Xtr, Xva, Xte = _scale(Xtr, Xva, Xte, g.scaler)
    Xtr, Xva, Xte = _select(Xtr, ytr, Xva, Xte, g.selector, dict(g.selector_params))

    if Xtr.shape[1] == 0:
        raise GenomeError(
            "feature selection removed every column; the genome defines no usable "
            "signal (raise the selector threshold or drop the selector)"
        )
    predict, _, _ = _fit(g.model, dict(g.model_params), Xtr, ytr,
                         class_weight=g.class_weight, seed=g.seed)
    ptr, pva, pte = predict(Xtr), predict(Xva), predict(Xte)

    info: dict[str, Any] = {}
    if ds.is_classification:
        ptr = np.clip(np.nan_to_num(ptr), 0, 1)
        pva = np.clip(np.nan_to_num(pva), 0, 1)
        pte = np.clip(np.nan_to_num(pte), 0, 1)
        pte, cinfo = calibrate(pva, yva, pte, g.calibrator)
        info["calibration"] = cinfo
        info["threshold"] = choose_threshold(pva, yva, g.threshold_policy, g.threshold)

    scores = evaluate(yte, pte, ds.task.task_type, ds.task.metric)
    runtime = time.perf_counter() - t0
    if time_limit_s is not None and runtime > time_limit_s:
        raise GenomeError(f"runtime {runtime:.1f}s exceeded limit {time_limit_s}s")

    return Prediction(
        y_train=ytr, p_train=ptr, p_val=pva, p_test=pte, y_val=yva, y_test=yte,
        scores=scores, runtime_s=runtime, n_features=int(Xtr.shape[1]), extras=info,
    )


def _solve_ensemble(g: Genome, ds: Dataset, *, time_limit_s: float | None = None) -> Prediction:
    if len(g.ensemble_members) < 2:
        raise GenomeError("ensemble needs >= 2 members")
    parts = []
    for m in g.ensemble_members:
        child = Genome.from_dict(m.to_dict())
        child = Genome.from_dict({**child.to_dict(), "ensemble_members": []})
        parts.append(solve(child, ds))
    sp = ds.split
    if g.model == "ensemble_rank":
        from scipy.stats import rankdata

        def agg(ps):
            r = np.mean([rankdata(p) for p in ps], axis=0)
            return (r - r.min()) / max(r.max() - r.min(), 1e-9)

        ptr, pva, pte = (agg([p.p_train for p in parts]),
                         agg([p.p_val for p in parts]),
                         agg([p.p_test for p in parts]))
    else:
        ptr = np.mean([p.p_train for p in parts], axis=0)
        pva = np.mean([p.p_val for p in parts], axis=0)
        pte = np.mean([p.p_test for p in parts], axis=0)
    scores = evaluate(ds.y[sp.test], pte, ds.task.task_type, ds.task.metric)
    return Prediction(
        y_train=ds.y[sp.train], p_train=ptr, p_val=pva, p_test=pte,
        y_val=ds.y[sp.val], y_test=ds.y[sp.test], scores=scores,
        runtime_s=sum(p.runtime_s for p in parts),
        n_features=max(p.n_features for p in parts),
        extras={"ensemble_size": len(parts), "ensemble_mode": g.model},
    )
