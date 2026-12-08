"""Datasets, splits, and biomedical metrics.

Two design commitments:

1. **Splits are the scientific instrument.**  A molecular benchmark split at
   random overstates generalization because near-duplicate scaffolds leak
   across folds.  Every task therefore declares a split strategy, and
   ``scaffold`` (Bemis-Murcko) and ``cluster`` (identity/distance-based) are
   first-class citizens alongside ``random``.

2. **Metrics must be the ones a biologist acts on.**  ROC-AUC is reported, but
   for virtual screening we also report *enrichment factor* and *recall at a
   fixed assay budget* — the quantities that decide which compounds get made.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


# --------------------------------------------------------------------------
# Task + dataset
# --------------------------------------------------------------------------

SPLIT_STRATEGIES = ("random", "scaffold", "cluster", "time", "provided")


@dataclass
class Task:
    """A biomedical prediction task with an executable definition."""

    task_id: str
    name: str
    kind: str                      # molecular | protein | variant | tabular | text
    data_path: str | None = None
    target: str | None = None
    smiles_col: str | None = None
    sequence_col: str | None = None
    id_col: str | None = None
    metric: str = "auc"            # primary metric, higher-is-better
    task_type: str = "classification"  # classification | regression
    split: str = "random"
    test_frac: float = 0.2
    val_frac: float = 0.15
    group_col: str | None = None
    positive_label: Any = 1
    description: str = ""
    tags: list[str] = field(default_factory=list)
    source_url: str | None = None
    license: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        blob = json.dumps({
            "id": self.task_id, "data": self.data_path, "target": self.target,
            "split": self.split, "metric": self.metric, "type": self.task_type,
        }, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Task":
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in d.items() if k in known}
        extra = {k: v for k, v in d.items() if k not in known}
        t = cls(**kw)
        t.extra.update(extra)
        return t


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def sizes(self) -> dict[str, int]:
        return {"train": int(len(self.train)), "val": int(len(self.val)),
                "test": int(len(self.test))}


@dataclass
class Dataset:
    """In-memory view of one task's data plus metadata handed to solvers."""

    task: Task
    frame: Any                       # pandas.DataFrame
    y: np.ndarray
    smiles: list[str] | None = None
    groups: np.ndarray | None = None
    split: Split | None = None

    @property
    def n(self) -> int:
        return int(len(self.y))

    @property
    def is_classification(self) -> bool:
        return self.task.task_type == "classification"

    def feature_frame(self, cols: Sequence[str] | None = None):
        """Tabular design matrix: whatever the task declares as features."""
        import pandas as pd

        if cols is None:
            drop = {self.task.target, self.task.smiles_col, self.task.id_col,
                    self.task.group_col}
            # Row indices are *never* features.  Datasets routinely ship a
            # ``num``/``index`` column that correlates with ordering, which is a
            # perfect way to manufacture a spurious "association".
            index_like = {"num", "index", "idx", "id", "mol_id", "row", "row_id",
                          "unnamed: 0", "#"}
            cols = [
                c for c in self.frame.columns
                if c not in drop and str(c).strip().lower() not in index_like
                and not str(c).startswith("Unnamed")
            ]
        return self.frame[list(cols)].copy()

    def meta(self) -> dict[str, Any]:
        y = self.y
        base: dict[str, Any] = {
            "task_id": self.task.task_id,
            "kind": self.task.kind,
            "task_type": self.task.task_type,
            "n": self.n,
            "n_features": int(self.feature_frame().shape[1]),
            "has_smiles": self.smiles is not None,
            "split": self.split.sizes() if self.split else {},
        }
        if self.is_classification:
            pos = float(np.mean(y == 1)) if len(y) else 0.0
            base["prevalence"] = pos
            base["n_pos"] = int(np.sum(y == 1))
            base["imbalanced"] = bool(pos < 0.2 or pos > 0.8)
        else:
            base["y_mean"] = float(np.mean(y)) if len(y) else 0.0
            base["y_std"] = float(np.std(y)) if len(y) else 0.0
        return base


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_csv_task(task: Task, data_root: str | Path = "data") -> Dataset:
    path = Path(task.data_path or "")
    if not path.is_absolute():
        path = Path(data_root) / path

    from .readers import read_table

    # The reader handles CSV, TSV, Excel (with header detection) and encoding,
    # so a hospital export works without being converted first.  Because the
    # reader is also what inference used, the columns named in ``drop_columns``
    # are guaranteed to exist here.
    frame, _notes = read_table(path)
    import pandas as pd
    if task.target is None or task.target not in frame.columns:
        raise ValueError(f"target column {task.target!r} not in {path.name}")

    # Columns the caller excluded.  ``label_restatement`` tells the user which
    # columns to drop; this is how they do it without editing the file.
    drop = list(task.extra.get("drop_columns") or ())
    if drop:
        absent = [c for c in drop if c not in frame.columns]
        if absent:
            raise ValueError(f"drop_columns names columns not in {path.name}: {absent}")
        frame = frame.drop(columns=drop)

    if task.task_type == "classification":
        raw = frame[task.target]
        y = (raw == task.positive_label).astype(int).to_numpy()
        if y.sum() == 0:  # target already 0/1 but positive_label differs
            y = (raw.astype(float) > 0.5).astype(int).to_numpy()
    else:
        y = pd.to_numeric(frame[task.target], errors="coerce").to_numpy(dtype=float)

    smiles = None
    if task.smiles_col and task.smiles_col in frame.columns:
        smiles = frame[task.smiles_col].astype(str).tolist()

    groups = None
    if task.group_col and task.group_col in frame.columns:
        groups = frame[task.group_col].astype(str).to_numpy()

    ds = Dataset(task=task, frame=frame, y=y, smiles=smiles, groups=groups)
    ds.split = make_split(ds)
    return ds


def load_inline_task(task: Task, rows: list[dict[str, Any]]) -> Dataset:
    import pandas as pd

    frame = pd.DataFrame(rows)
    y = (frame[task.target] == task.positive_label).astype(int).to_numpy() \
        if task.task_type == "classification" else \
        pd.to_numeric(frame[task.target]).to_numpy(dtype=float)
    smiles = frame[task.smiles_col].astype(str).tolist() \
        if task.smiles_col and task.smiles_col in frame else None
    ds = Dataset(task=task, frame=frame, y=y, smiles=smiles)
    ds.split = make_split(ds)
    return ds


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------

def _scaffold_of(smiles: str) -> str:
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "INVALID:" + smiles[:24]
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "_"
    except Exception:  # noqa: BLE001
        return "INVALID:" + smiles[:24]


def make_split(ds: Dataset, seed: int = 0) -> Split:
    n = ds.n
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    strategy = ds.task.split

    if ds.split is not None:  # already assigned
        return ds.split

    n_test = max(1, int(round(n * ds.task.test_frac)))
    n_val = max(1, int(round(n * ds.task.val_frac))) if ds.task.val_frac > 0 else 0

    if strategy == "scaffold" and ds.smiles:
        tools: dict[str, list[int]] = {}
        for i, smi in enumerate(ds.smiles):
            sc = _scaffold_of(smi)
            # Acyclic / fragment-like molecules have an empty Murcko scaffold.
            # Lumping them into one group would dump most of a fragment-heavy
            # dataset (FreeSolv, ESOL) into test.  Give each its own group,
            # which is the standard remedy and keeps the split sane.
            if not sc or sc in ("_", ""):
                sc = f"@single_{i}"
            tools.setdefault(sc, []).append(i)
        # Largest scaffolds first (standard DeepChem practice): the test set's
        # scaffolds are then genuinely unseen.
        groups = sorted(tools.values(), key=len, reverse=True)
        rng.shuffle(groups)
        n_total = n
        target_test = min(n_test, max(1, int(0.4 * n_total)))
        target_val = min(n_val, max(0, int(0.25 * n_total)))
        test: list[int] = []
        val: list[int] = []
        rest: list[int] = []
        for g in groups:
            if len(test) < target_test:
                test.extend(g)
            elif len(val) < target_val:
                val.extend(g)
            else:
                rest.extend(g)
        return Split(np.array(sorted(rest)), np.array(sorted(val)), np.array(sorted(test)))

    if strategy == "cluster" and ds.groups is not None:
        uniq = np.unique(ds.groups)
        rng.shuffle(uniq)
        test_g = set(uniq[: max(1, int(len(uniq) * ds.task.test_frac))])
        val_g = set(uniq[len(test_g): len(test_g) + max(0, int(len(uniq) * ds.task.val_frac))])
        test = [i for i in idx if ds.groups[i] in test_g]
        val = [i for i in idx if ds.groups[i] in val_g]
        rest = [i for i in idx if i not in set(test) | set(val)]
        return Split(np.array(rest), np.array(val), np.array(test))

    if strategy == "time" and ds.frame is not None and "year" in ds.frame.columns:
        order = np.argsort(ds.frame["year"].to_numpy())
        cut_test = int(n * (1 - ds.task.test_frac))
        cut_val = int(cut_test * (1 - ds.task.val_frac))
        return Split(np.array(sorted(order[:cut_val])),
                     np.array(sorted(order[cut_val:cut_test])),
                     np.array(sorted(order[cut_test:])))

    if ds.is_classification and len(np.unique(ds.y)) > 1:
        # Stratify.  An unstratified split of an imbalanced endpoint regularly
        # produces a test set with zero positives; sklearn then returns NaN for
        # AUC and ``evaluate`` used to rewrite that to 0.0 — a wrong number that
        # looks like a broken model.  Stratifying removes the cause; the guard in
        # ``evaluate`` catches whatever remains.
        pos = rng.permutation(np.where(ds.y == 1)[0])
        neg = rng.permutation(np.where(ds.y != 1)[0])

        # Allocate each part by drawing a share of positives and of negatives,
        # so every part keeps roughly the global prevalence.
        p_rate = len(pos) / n
        n_pos_test = min(len(pos), max(1, int(round(n_test * p_rate))))
        n_neg_test = min(len(neg), max(1, n_test - n_pos_test))
        test = np.concatenate([pos[:n_pos_test], neg[:n_neg_test]])

        take_val = n_val if ds.task.val_frac > 0 else 0
        n_pos_val = min(len(pos) - n_pos_test, max(1, int(round(take_val * p_rate)))) \
            if take_val else 0
        n_neg_val = min(len(neg) - n_neg_test, max(1, take_val - n_pos_val)) \
            if take_val else 0
        val = np.concatenate([pos[n_pos_test:n_pos_test + n_pos_val],
                              neg[n_neg_test:n_neg_test + n_neg_val]])
        rest = np.concatenate([pos[n_pos_test + n_pos_val:],
                               neg[n_neg_test + n_neg_val:]])
        return Split(np.sort(rest), np.sort(val), np.sort(test))

    perm = rng.permutation(n)
    test = perm[:n_test]
    val = perm[n_test:n_test + n_val]
    train = perm[n_test + n_val:]
    return Split(np.sort(train), np.sort(val), np.sort(test))


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _safe(fn, *a, default: float = float("nan"), **kw) -> float:
    try:
        v = fn(*a, **kw)
        return float(v) if v is not None and math.isfinite(float(v)) else float(default)
    except Exception:  # noqa: BLE001
        return float(default)


def auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y_true)) < 2:
        return float("nan")
    return _safe(roc_auc_score, y_true, y_prob)


def auprc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    if len(np.unique(y_true)) < 2:
        return float("nan")
    return _safe(average_precision_score, y_true, y_prob)


def enrichment_factor(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.1) -> float:
    """EF@frac: hit rate in the top-frac ranked compounds / overall hit rate.

    The standard early-enrichment measure in virtual screening.  1.0 = random.
    """
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    if n == 0 or y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_prob)[:k]
    hit_rate_top = float(np.mean(y_true[order]))
    hit_rate_all = float(np.mean(y_true))
    return hit_rate_top / hit_rate_all if hit_rate_all > 0 else float("nan")


def recall_at_budget(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.05) -> float:
    """Fraction of all actives recovered inside the top-``frac`` ranked set."""
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_prob)[:k]
    return float(y_true[order].sum() / y_true.sum())


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error — how far stated confidence is from reality."""
    if len(y_true) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total, n = 0.0, len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y_prob >= lo) & (y_prob < hi if hi < 1 else y_prob <= hi)
        if not m.any():
            continue
        total += abs(float(y_true[m].mean()) - float(y_prob[m].mean())) * m.sum() / n
    return float(total)


def spearman_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(y_true) < 3:
        return float("nan")
    return _safe(lambda: spearmanr(y_true, y_pred).statistic)


def r2_score_(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import r2_score

    return _safe(r2_score, y_true, y_pred)


def rmse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return _safe(lambda: float(np.sqrt(np.mean((y_true - y_pred) ** 2))))


CLASSIFICATION_METRICS = {
    "auc": auc_score,
    "auprc": auprc_score,
    "ef10": lambda y, p: enrichment_factor(y, p, 0.10),
    "ef5": lambda y, p: enrichment_factor(y, p, 0.05),
    "recall5": lambda y, p: recall_at_budget(y, p, 0.05),
    "ece": ece_score,
}

REGRESSION_METRICS = {
    "rmse": rmse_score,
    "spearman": spearman_score,
    "r2": r2_score_,
}

#: Whether higher is better, per metric.
HIGHER_IS_BETTER = {
    "auc": True, "auprc": True, "ef10": True, "ef5": True, "recall5": True,
    "ece": False, "rmse": False, "spearman": True, "r2": True,
}


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, task_type: str,
             primary: str) -> dict[str, float]:
    """Full metric vector.  ``primary`` is the headline number.

    A metric that is undefined on this slice (AUC with one class, Spearman with
    constant predictions) returns NaN and stays NaN.  It used to be rewritten to
    0.0, which is a *wrong number* — it reads as "the model is terrible" when the
    truth is "this number has no meaning here".  Callers that need a scalar use
    :func:`objective`, which propagates NaN so the gate and the archive both
    refuse to rank a candidate on an undefined metric.
    """
    if task_type == "classification":
        scores = {k: f(y_true, y_prob) for k, f in CLASSIFICATION_METRICS.items()}
    else:
        scores = {k: f(y_true, y_prob) for k, f in REGRESSION_METRICS.items()}
    scores["primary"] = scores.get(primary, float("nan"))
    return scores


def objective(scores: dict[str, float], primary: str = "primary") -> float:
    """Scalar objective used by the evolutionary gate.

    NaN in, NaN out.  A candidate whose primary metric is undefined on this
    slice cannot be ranked against one whose metric is defined, and promoting it
    as "0.0" would put it *below* the seed and silently end the search.  Callers
    compare with ``math.isfinite`` before ranking.
    """
    v = scores.get(primary, scores.get("primary", float("nan")))
    return float(v) if v == v else float("nan")
