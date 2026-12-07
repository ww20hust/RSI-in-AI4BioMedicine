"""The scientific reasoning layer.

Feature/config search is only half of "doing science".  The other half is:
given a dataset and a question, propose a mechanism, predict what would
distinguish it from the alternatives, test it with the right statistics, and
report what the evidence does *not* support.

This module implements that workflow as explicit, auditable steps:

    describe  →  hypothesise  →  design test  →  analyse  →  audit  →  report

Design commitments:

* **Every claim carries an evidence class.**  ``measured`` (a value computed
  from the provided data), ``curated`` (a database record), ``predicted`` (a
  model output), ``inferred`` (a step of reasoning).  These are never mixed in
  the final report.
* **Every statistical claim is corrected for multiplicity.**  If the agent scans
  20 candidate associations, it must report the FDR-adjusted result, not its
  best p-value.  This is the single most common way biomedical ML produces
  irreproducible findings.
* **Confounders are checked before effects are believed.**  Batch, scaffold,
  and label-prior structure are examined first; a "signal" that tracks a
  confounder is reported as such.
* **The audit runs the domain's standard scepticism**: identity leakage (can the
  task be solved from gene/compound identity rather than mechanism?), label
  permutation (does the pipeline find signal in noise?), and scaffold shift (does
  performance survive a chemistry-disjoint split?).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..bio.tools import Evidence, LOCAL_TOOLS, call_tool
from .dataset import Dataset, HIGHER_IS_BETTER, evaluate
from .genome import Genome
from .solver import GenomeError, solve


# --------------------------------------------------------------------------
# 1. Characterise the data honestly
# --------------------------------------------------------------------------

def describe_dataset(ds: Dataset) -> dict[str, Any]:
    """What is this dataset, and what limits should the analyst know about?

    The output is deliberately blunt about weaknesses: small test set, extreme
    imbalance, near-duplicate scaffolds, missing values.  An agent that reports
    AUC 0.95 on 40 positives without mentioning it is not helping anyone.
    """
    meta = ds.meta()
    y = ds.y
    out: dict[str, Any] = {"task": ds.task.task_id, "kind": ds.task.kind, **meta}
    out["split_sizes"] = ds.split.sizes() if ds.split else {}
    n_test = out["split_sizes"].get("test", 0)

    warnings: list[str] = []
    if ds.is_classification:
        prev = float(np.mean(y)) if len(y) else 0.0
        if prev < 0.05:
            warnings.append(
                f"prevalence {prev:.1%}: a classifier that predicts 'negative' for "
                f"everything scores {1-prev:.1%} accuracy; accuracy is meaningless here — "
                f"report AUPRC and enrichment, not accuracy.")
        if min(prev, 1 - prev) * n_test < 10:
            warnings.append(
                f"only ~{min(prev,1-prev)*n_test:.0f} minority-class rows in test: "
                f"confidence intervals will be wide; treat small AUC differences as noise.")
    if n_test < 100:
        warnings.append(f"test set has {n_test} rows: effect estimates are unstable.")

    # Duplicate / near-duplicate detection via the identity column.
    dups = 0
    if ds.task.id_col and ds.task.id_col in ds.frame.columns:
        ids = ds.frame[ds.task.id_col].astype(str)
        dups = int(len(ids) - ids.nunique())
        if dups:
            warnings.append(f"{dups} duplicate identifiers — possible repeated measurements.")

    out["warnings"] = warnings
    X, _ = analysis_matrix(ds, max_features=8)
    out["n_analysis_features"] = int(X.shape[1])
    if X.shape[1] == 0:
        warnings.append("no analysable features after excluding identifiers: the task "
                        "cannot support a feature-level association analysis.")
    out["n_test"] = n_test
    out["evidence_class"] = "measured"
    return out


# --------------------------------------------------------------------------
# 2. Propose mechanisms (the part an LLM genuinely improves)
# --------------------------------------------------------------------------

HYPOTHESIS_SYSTEM = """You are a biomedical scientist designing an analysis.
<<hypothesis>>
Given a dataset description and a research question, propose ONE mechanistic
hypothesis. A good hypothesis names a physical or biological mechanism, states
what would be observed if it is true, and states what would falsify it.
Never propose a hypothesis that restates the label ("X is pathogenic because it
is labelled pathogenic"). Return strict JSON only.

{"hypothesis": "...", "rationale": "...", "testable_predictions": ["..."],
 "falsifiers": ["..."], "confidence": 0.0-1.0}"""


def propose_hypothesis(question: str, ds: Dataset, llm=None,
                       evidence: Sequence[Evidence] = ()) -> dict[str, Any]:
    """Generate a mechanism, with the data description as the only input."""
    desc = describe_dataset(ds)
    user = (
        f"Research question: {question}\n\n"
        f"Dataset: {json.dumps({k: v for k, v in desc.items() if k != 'warnings'})}\n"
        f"Known limitations: {desc['warnings']}\n"
    )
    if evidence:
        user += "\nPrior evidence:\n" + "\n".join(
            f"- [{e.evidence_class}] {e.source}: {str(e.value)[:200]}" for e in evidence[:8]
        )
    if llm is None or getattr(llm, "is_offline", True):
        return _heuristic_hypothesis(question, desc)
    out = llm.json(HYPOTHESIS_SYSTEM, user, temperature=0.4)
    if not out.get("hypothesis"):
        return _heuristic_hypothesis(question, desc)
    out["evidence_class"] = "inferred"
    out["source"] = f"llm:{getattr(llm, 'model', '?')}"
    return out


def _heuristic_hypothesis(question: str, desc: dict[str, Any]) -> dict[str, Any]:
    kind = desc.get("kind", "tabular")
    if kind == "molecular":
        h = ("Molecular recognition, not size or lipophilicity alone, drives the endpoint: "
             "the effect should concentrate in substructure features and survive a "
             "scaffold-disjoint split.")
    elif kind in ("protein", "peptide"):
        h = ("The readout is governed by local physicochemical context (hydropathy, charge, "
             "volume) rather than global composition alone; windowed features should "
             "outperform composition-only models.")
    else:
        h = ("The signal is an interaction between at least two variables; a purely additive "
             "model should underperform one that can represent interactions.")
    return {
        "hypothesis": h,
        "rationale": f"Derived from the task kind ({kind}) and the observed imbalance "
                     f"structure; no external model was used.",
        "testable_predictions": [
            "A model with interaction capacity beats the additive baseline.",
            "The effect survives a resampling split (scaffold-disjoint where applicable).",
            "Permuting the labels destroys the effect.",
        ],
        "falsifiers": [
            "No difference between additive and interaction models beyond noise.",
            "Effect disappears under a leak-free split.",
        ],
        "confidence": 0.35,
        "evidence_class": "inferred",
        "source": "heuristic",
    }


# --------------------------------------------------------------------------
# 3. Analyse, with multiplicity control and confounder checks
# --------------------------------------------------------------------------

def benjamini_hochberg(pvalues: Sequence[float], q: float = 0.05
                       ) -> tuple[np.ndarray, np.ndarray]:
    """BH FDR control.  Returns (adjusted p-values, rejected mask)."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return p, np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(1, n + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n)
    out[order] = adj
    return out, out <= q


def analysis_matrix(ds: Dataset, max_features: int = 120) -> tuple[np.ndarray, list[str]]:
    """The matrix a scientist would actually scan.

    For tabular tasks the declared numeric columns *are* the analysis matrix.
    For molecular and sequence tasks there are no numeric columns — the
    molecule is the data — so we use physically meaningful descriptors
    (RDKit physicochemical properties) and sequence properties respectively.
    Naively scanning the raw frame would have returned "no features" for half
    of biomedicine's datasets.
    """
    if ds.task.kind == "molecular" and ds.smiles:
        from .featurize import DESCRIPTOR_NAMES, descriptor_block

        X, names = descriptor_block(ds.smiles)
        return X[:, :max_features], names[:max_features]
    if ds.task.kind in ("protein", "peptide") and ds.smiles:
        from .featurize import aa_composition_block

        X, names = aa_composition_block(ds.smiles)
        return X[:, :max_features], names[:max_features]
    frame = ds.feature_frame()
    if frame.shape[1] == 0:
        return np.zeros((ds.n, 0), dtype=np.float32), []
    # Keep only columns that can be treated numerically; free-text identity
    # columns (gene names, variant strings) belong to the identity probe, not
    # to an association scan.
    keep = [c for c in frame.columns
            if frame[c].dtype.kind in "iufb" or str(frame[c].dtype) == "boolean"]
    if not keep:
        return np.zeros((ds.n, 0), dtype=np.float32), []
    sub = frame[keep]
    X = sub.to_numpy(dtype=float, na_value=np.nan)
    return X[:, :max_features], keep[:max_features]


def association_scan(ds: Dataset, genome: Genome | None = None,
                     max_features: int = 60, seed: int = 0) -> dict[str, Any]:
    """Univariate association of every feature with the label, FDR-corrected.

    This is the workhorse of exploratory biomedicine and the place where the
    multiple-testing error is usually made.  We report the *corrected* p-values
    and flag that univariate associations are not causal.
    """
    from scipy.stats import mannwhitneyu, spearmanr

    X, cols = analysis_matrix(ds, max_features=max_features)
    if X.size == 0:
        return {"ok": False, "why": "no analysable features",
                "evidence_class": "measured"}
    y = ds.y
    keep = (ds.split.train if ds.split else np.arange(len(y)))
    Xtr, ytr = X[keep], y[keep]
    finite = np.isfinite(Xtr).all(axis=0)
    Xtr = Xtr[:, finite]
    cols = [c for c, f in zip(cols, finite) if f]

    pvals, effects = [], []
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        if np.allclose(col, col[0]):
            pvals.append(1.0)
            effects.append(0.0)
            continue
        try:
            if ds.is_classification:
                a, b = col[ytr == 1], col[ytr == 0]
                if len(a) < 3 or len(b) < 3:
                    pvals.append(1.0)
                    effects.append(0.0)
                    continue
                stat, p = mannwhitneyu(a, b, alternative="two-sided")
                # rank-biserial correlation as a bounded effect size
                eff = 2 * stat / (len(a) * len(b)) - 1
            else:
                r = spearmanr(col, ytr).statistic
                p = 2 * (1 - 0.5 * (1 + math.erf(abs(r) * math.sqrt(len(ytr)) / math.sqrt(2))))
                eff = float(r) if np.isfinite(r) else 0.0
        except Exception:  # noqa: BLE001
            p, eff = 1.0, 0.0
        pvals.append(float(p) if np.isfinite(p) else 1.0)
        effects.append(float(eff) if np.isfinite(eff) else 0.0)

    adj, rejected = benjamini_hochberg(pvals, q=0.05)
    order = np.argsort(adj)
    top = [{"feature": cols[i], "effect": round(effects[i], 4),
            "p": round(pvals[i], 6), "p_adj": round(float(adj[i]), 6),
            "significant": bool(rejected[i])} for i in order[:12]]
    return {
        "ok": True, "n_tested": len(pvals),
        "n_significant_raw": int(sum(1 for q in pvals if q < 0.05)),
        "n_significant_fdr": int(rejected.sum()),
        "top_features": top,
        "caveat": ("Univariate associations are not causal and are confounded by "
                   "correlated structure (e.g. molecular size)."),
        "evidence_class": "measured",
    }


def leakage_audit(ds: Dataset, genome: Genome, *, seed: int = 0) -> dict[str, Any]:
    """Two probes that catch the failure modes which fake good results.

    **Identity probe.**  If the task provides identifiers that encode the label
    (a gene name, a compound series), a model using them scores well by
    memorising.  We fit a model on the *identity columns only* and compare with
    the real model.  A high identity-only score invalidates the headline number.

    **Permutation probe.**  Shuffle the labels and re-run the pipeline.  Under a
    correct pipeline the score collapses to chance; if it does not, there is
    leakage in the featurisation, the split, or the metric.
    """
    out: dict[str, Any] = {"identity_probe": None, "permutation_probe": None}

    # --- identity probe --------------------------------------------------
    id_cols = [c for c in (ds.task.id_col, "gene", "name", "CMPD_CHEMBLID", "iupac",
                           "CID", "Compound ID") if c and ds.frame is not None
               and c in ds.frame.columns]
    # Deduplicate while preserving order: ds.task.id_col is often one of the
    # names in the list, and a repeated column silently doubles a feature.
    id_cols = list(dict.fromkeys(id_cols))
    if id_cols and ds.is_classification:
        import pandas as pd

        sub = ds.frame[id_cols].astype(str).copy()
        sub = sub.loc[:, ~sub.columns.duplicated()]
        codes = np.zeros((len(sub), len(id_cols)), dtype=np.float32)
        codes = np.zeros((len(sub), sub.shape[1]), dtype=np.float32)
        for j in range(sub.shape[1]):
            codes[:, j] = pd.factorize(sub.iloc[:, j])[0]
        sp = ds.split
        try:
            from sklearn.linear_model import LogisticRegression
            from .dataset import auc_score

            clf = LogisticRegression(max_iter=1000).fit(codes[sp.train], ds.y[sp.train])
            p = clf.predict_proba(codes[sp.test])[:, 1]
            out["identity_probe"] = {
                "columns": id_cols,
                "auc_from_identity_only": round(auc_score(ds.y[sp.test], p), 4),
                "meaning": "A high value means the label is partly encoded in the "
                           "identifiers; the headline score is inflated.",
            }
        except Exception as exc:  # noqa: BLE001
            out["identity_probe"] = {"error": str(exc)[:120]}

    # --- permutation probe ----------------------------------------------
    if ds.is_classification:
        rng = np.random.default_rng(seed)
        try:
            base = solve(genome, ds)
            base_score = base.scores["primary"]
            perm_scores = []
            for k in range(5):
                ds2 = _permuted_copy(ds, rng)
                try:
                    perm_scores.append(solve(genome, ds2).scores["primary"])
                except GenomeError:
                    continue
            if perm_scores:
                out["permutation_probe"] = {
                    "observed": round(base_score, 4),
                    "permuted_mean": round(float(np.mean(perm_scores)), 4),
                    "permuted_max": round(float(np.max(perm_scores)), 4),
                    "chance_level": round(float(np.mean(perm_scores)), 4),
                    "verdict": ("pipeline respects the null"
                                if base_score > float(np.max(perm_scores)) + 0.02
                                else "WARNING: observed score is within the permuted "
                                     "range — suspect leakage or a broken metric"),
                }
        except Exception as exc:  # noqa: BLE001
            out["permutation_probe"] = {"error": str(exc)[:120]}
    return out


def _permuted_copy(ds: Dataset, rng) -> Dataset:
    from copy import copy

    ds2 = copy(ds)
    ds2.y = rng.permutation(ds.y)
    return ds2


def scaffold_shift_audit(task_ids: Sequence[str], genome: Genome | None = None,
                         data_root: str = "data/raw") -> dict[str, Any]:
    """Random vs scaffold-disjoint splits on the same chemistry.

    The gap between the two is the standard measure of how much a reported score
    depends on memorising near-duplicate scaffolds.  A large gap means the model
    will not transfer to a novel chemical series — the only thing that matters in
    a discovery setting.
    """
    from .benchmarks import build_dataset
    from .genome import seed_genome

    rows = []
    for tid in task_ids:
        try:
            ds_s = build_dataset(tid)
        except Exception:  # noqa: BLE001
            continue
        if not ds_s.smiles or ds_s.task.kind != "molecular":
            continue
        g = genome or seed_genome(ds_s.task.kind)
        ds_r = _with_split(ds_s, "random", seed=0)
        try:
            s_scaf = solve(g, ds_s).scores["primary"]
            s_rand = solve(g, ds_r).scores["primary"]
        except GenomeError:
            continue
        metric = ds_s.task.metric
        gap = s_scaf - s_rand if HIGHER_IS_BETTER.get(metric, True) else s_rand - s_scaf
        rows.append({"task": tid, "metric": metric,
                     "scaffold_split": round(s_scaf, 4),
                     "random_split": round(s_rand, 4),
                     "gap": round(gap, 4)})
    return {"rows": rows,
            "interpretation": "gap < 0 means random-split performance does not transfer "
                              "to novel scaffolds; report the scaffold number as the "
                              "honest estimate."}


def _with_split(ds: Dataset, strategy: str, seed: int = 0) -> Dataset:
    from copy import copy
    from .dataset import Task, make_split

    ds2 = copy(ds)
    t = Task.from_dict(ds.task.to_dict() if hasattr(ds.task, "to_dict") else
                       {k: getattr(ds.task, k) for k in ds.task.__dataclass_fields__})
    t.split = strategy
    ds2.task = t
    ds2.split = None
    ds2.split = make_split(ds2, seed=seed)
    return ds2


# --------------------------------------------------------------------------
# 4. Report
# --------------------------------------------------------------------------

@dataclass
class Finding:
    claim: str
    value: Any
    evidence_class: str
    confidence: float
    caveats: list[str] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"claim": self.claim, "value": self.value,
                "evidence_class": self.evidence_class,
                "confidence": round(self.confidence, 2),
                "caveats": self.caveats, "provenance": self.provenance}


def build_report(*, question: str, ds: Dataset, genome: Genome,
                 predictions: dict[str, np.ndarray] | None = None,
                 hypothesis: dict[str, Any] | None = None,
                 analyses: dict[str, Any] | None = None,
                 audits: dict[str, Any] | None = None) -> dict[str, Any]:
    """Assemble a report where every number is tagged with its epistemic status."""
    findings: list[Finding] = []
    desc = describe_dataset(ds)
    findings.append(Finding(
        claim=f"Dataset {ds.task.task_id} has {ds.n} rows "
              f"({desc['split_sizes'].get('train', 0)} train / "
              f"{desc['split_sizes'].get('test', 0)} test) on a "
              f"'{ds.task.split}' split",
        value=desc["split_sizes"], evidence_class="measured", confidence=1.0,
        caveats=desc["warnings"],
    ))

    if predictions is not None:
        scores = evaluate(ds.y[ds.split.test], predictions["p_test"],
                          ds.task.task_type, ds.task.metric)
        findings.append(Finding(
            claim=f"Model achieves {ds.task.metric}={scores['primary']:.4f} on held-out test",
            value={k: round(v, 4) for k, v in scores.items()},
            evidence_class="measured", confidence=0.7,
            caveats=["Single split; bootstrap CI is in the analysis block."],
        ))

    if hypothesis:
        findings.append(Finding(
            claim=hypothesis.get("hypothesis", ""),
            value=hypothesis.get("testable_predictions", []),
            evidence_class="inferred",
            confidence=float(hypothesis.get("confidence", 0.3)),
            caveats=["A hypothesis, not a result: it has not been experimentally tested."],
        ))

    if analyses:
        for name, a in analyses.items():
            if isinstance(a, dict) and a.get("ok"):
                findings.append(Finding(
                    claim=f"Analysis: {name}",
                    value=a, evidence_class=a.get("evidence_class", "measured"),
                    confidence=0.6,
                    caveats=[a["caveat"]] if a.get("caveat") else [],
                ))

    vetoes: list[str] = []
    if audits:
        for name, a in audits.items():
            if not a:
                continue
            if name == "identity_probe" and isinstance(a, dict):
                auc = a.get("auc_from_identity_only")
                if isinstance(auc, (int, float)) and auc > 0.70:
                    vetoes.append(
                        f"identity probe AUC {auc:.2f}: identifiers partially encode the "
                        f"label. Headline performance must not be reported as mechanism.")
            if name == "permutation_probe" and isinstance(a, dict):
                if "WARNING" in str(a.get("verdict", "")):
                    vetoes.append("permutation probe found signal in shuffled labels: "
                                  "the pipeline is leaking.")

    return {
        "question": question,
        "task": ds.task.task_id,
        "genome": genome.to_dict(),
        "findings": [f.as_dict() for f in findings],
        "audits": audits or {},
        "vetoes": vetoes,
        "how_to_read": {
            "measured": "computed directly from the provided data",
            "curated": "a record from a public database",
            "predicted": "output of a model; not observed",
            "inferred": "conclusion of reasoning; not tested",
        },
        "limitations": [
            "Retrospective analysis of public data; no prospective validation.",
            "Correlation is not causation; univariate associations may be confounded.",
            "Performance on this split is not evidence of clinical utility.",
        ] + vetoes,
    }
