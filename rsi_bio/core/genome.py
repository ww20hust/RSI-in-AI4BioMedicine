"""The agent genome: a typed, executable description of how the agent solves a task.

Why a genome rather than free-form code?

The literature on self-modifying agents has a recurring failure: an agent that
can rewrite arbitrary code produces diffs that are hard to validate, hard to
attribute, and frequently broken in ways that only show up downstream.  The
Gödel Machine solved this with proof; DGM solved it with a benchmark gate and a
sandbox.  For a *domain* system we can do better than both: constrain the
mutation space to a typed genome whose every element has an executable
contract, so that

* every child is syntactically valid by construction,
* the search space is large enough to matter (feature blocks, models,
  preprocessing, calibration, ensembling, decision rules, active-learning
  policy, retrieval budget),
* a diff is human-readable and attributable, and
* an accepted mutation can be re-applied to a different task.

Free-form code generation still happens — but only *inside* a block, where a
contract test bounds the blast radius (see ``rsi_bio.core.sandbox``).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

BlockName = Literal[
    "morgan", "atom_pair", "descriptors", "charges", "scaffold",
    "aa_composition", "kmer", "physchem_window", "tabular", "external",
]

MODELS = Literal[
    "logreg", "ridge", "random_forest", "extra_trees", "gradient_boosting",
    "hist_gradient_boosting", "knn_tanimoto", "naive_bayes", "svm_rbf",
    "mlp", "constant", "ensemble_mean", "ensemble_rank",
]

CALIBRATORS = Literal["none", "platt", "isotonic", "temperature"]
IMPUTERS = Literal["median", "mean", "zero", "most_frequent"]
SCALERS = Literal["none", "standard", "robust", "minmax"]
SELECTORS = Literal["none", "variance", "univariate", "model"]

#: Genome schema version.  Bumped when a field's semantics change, so the
#: archive can still be read and old elites can be replayed.
GENOME_VERSION = 3


@dataclass(frozen=True)
class FeatureSpec:
    block: str
    params: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0

    def key(self) -> str:
        return self.block + "|" + json.dumps(self.params, sort_keys=True)

    def to_dict(self) -> dict[str, Any]:
        return {"block": self.block, "params": dict(self.params), "weight": self.weight}


@dataclass(frozen=True)
class Genome:
    """A complete, executable solution strategy.

    ``Genome`` is immutable; mutation returns a new instance.  This makes the
    archive cheap (structural sharing) and makes lineage auditing exact.
    """

    name: str = "seed"
    features: tuple[FeatureSpec, ...] = ()
    model: str = "logreg"
    model_params: dict[str, Any] = field(default_factory=dict)
    imputer: str = "median"
    scaler: str = "standard"
    selector: str = "none"
    selector_params: dict[str, Any] = field(default_factory=dict)
    calibrator: str = "none"
    class_weight: str | None = "balanced"
    threshold: float = 0.5
    threshold_policy: str = "fixed"       # fixed | f1 | prevalence | cost
    ensemble_members: tuple["Genome", ...] = ()
    seed: int = 0
    # -- analysis-side knobs: how the agent reasons about a *dataset* --
    reasoning: dict[str, Any] = field(default_factory=lambda: {
        "describe_data": True,
        "leakage_check": True,
        "report_calibration": True,
        "domain_prior": "auto",
    })
    notes: str = ""
    version: int = GENOME_VERSION

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "features": [f.to_dict() for f in self.features],
            "model": self.model,
            "model_params": dict(self.model_params),
            "imputer": self.imputer,
            "scaler": self.scaler,
            "selector": self.selector,
            "selector_params": dict(self.selector_params),
            "calibrator": self.calibrator,
            "class_weight": self.class_weight,
            "threshold": self.threshold,
            "threshold_policy": self.threshold_policy,
            "seed": self.seed,
            "reasoning": dict(self.reasoning),
            "notes": self.notes,
            "version": self.version,
        }
        if self.ensemble_members:
            d["ensemble_members"] = [m.to_dict() for m in self.ensemble_members]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Genome":
        feats = tuple(
            FeatureSpec(block=f["block"], params=dict(f.get("params", {})),
                        weight=float(f.get("weight", 1.0)))
            for f in d.get("features", [])
        )
        members = tuple(cls.from_dict(m) for m in d.get("ensemble_members", []))
        return cls(
            name=d.get("name", "unnamed"),
            features=feats,
            model=d.get("model", "logreg"),
            model_params=dict(d.get("model_params", {})),
            imputer=d.get("imputer", "median"),
            scaler=d.get("scaler", "standard"),
            selector=d.get("selector", "none"),
            selector_params=dict(d.get("selector_params", {})),
            calibrator=d.get("calibrator", "none"),
            class_weight=d.get("class_weight", "balanced"),
            threshold=float(d.get("threshold", 0.5)),
            threshold_policy=d.get("threshold_policy", "fixed"),
            ensemble_members=members,
            seed=int(d.get("seed", 0)),
            reasoning=dict(d.get("reasoning", {})),
            notes=d.get("notes", ""),
            version=int(d.get("version", GENOME_VERSION)),
        )

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode()
        ).hexdigest()[:16]

    def short(self) -> str:
        blocks = "+".join(f.block for f in self.features) or "none"
        return f"{self.name}[{blocks}→{self.model}]"

    # ---- behaviour descriptors (archive axes) ---------------------------
    def base_model(self) -> str:
        """The estimator to instantiate — never an ensemble pseudo-model.

        An ensemble genome stores its members and uses ``ensemble_mean``/
        ``ensemble_rank`` as a *mode*.  Any structural mutation that keeps the
        members must therefore read the estimator through this accessor, or it
        will try to instantiate a model called "ensemble_mean" (which does not
        exist) and fail at execution time.
        """
        if self.ensemble_members and self.model in ("ensemble_mean", "ensemble_rank"):
            return self.ensemble_members[0].model
        return self.model

    def is_ensemble(self) -> bool:
        return bool(self.ensemble_members)

    def descriptors(self) -> dict[str, float]:
        """Coordinates in the MAP-Elites archive.

        These are *behavioural*, not quality, axes: two genomes with the same
        descriptors compete for the same cell regardless of score, which is
        what keeps the search from collapsing onto one strategy.
        """
        n_blocks = len(self.features)
        block_families = len({f.block for f in self.features})
        width = sum(int(f.params.get("n_bits", 0) or f.params.get("n_windows", 8) or 0)
                    for f in self.features)
        model_cost = {
            "constant": 0, "naive_bayes": 1, "logreg": 1, "ridge": 1,
            "knn_tanimoto": 2, "svm_rbf": 3, "mlp": 4, "random_forest": 3,
            "extra_trees": 3, "gradient_boosting": 5, "hist_gradient_boosting": 5,
            "ensemble_mean": 6, "ensemble_rank": 6,
        }.get(self.model, 3)
        return {
            "n_blocks": float(n_blocks),
            "families": float(block_families),
            "width_bucket": float(min(8, int(width / 512))),
            "model_cost": float(model_cost),
            "has_calibration": float(self.calibrator != "none"),
            "is_ensemble": float(bool(self.ensemble_members)),
        }

    def complexity(self) -> float:
        d = self.descriptors()
        return (
            1.0
            + 0.8 * d["n_blocks"]
            + 0.5 * d["model_cost"]
            + 0.4 * d["width_bucket"]
            + 1.0 * d["is_ensemble"]
        )


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

def default_blocks(kind: str) -> list[FeatureSpec]:
    """The domain-informed starting point for each task family.

    These are *priors*, not magic: they encode what a medicinal chemist or a
    protein engineer would try first, and the loop is free to delete them.
    """
    if kind == "molecular":
        return [
            FeatureSpec("morgan", {"radius": 2, "n_bits": 2048}),
            FeatureSpec("descriptors", {}),
        ]
    if kind == "protein":
        return [
            FeatureSpec("aa_composition", {}),
            FeatureSpec("kmer", {"k": 3, "n_bits": 1024}),
        ]
    if kind == "peptide":
        return [
            FeatureSpec("aa_composition", {}),
            FeatureSpec("physchem_window", {"n_windows": 16}),
        ]
    return [FeatureSpec("tabular", {})]


def seed_genome(kind: str = "molecular", name: str = "seed") -> Genome:
    kind = kind.lower()
    if kind in ("molecular", "small_molecule", "compound"):
        return Genome(
            name=name,
            features=tuple(default_blocks("molecular")),
            model="logreg",
            scaler="standard",
            selector="variance",
            notes="domain prior: substructure + physicochemical, linear baseline",
        )
    if kind in ("protein", "sequence", "dms"):
        return Genome(
            name=name,
            features=tuple(default_blocks("protein")),
            model="ridge",
            scaler="standard",
            notes="domain prior: composition + 3-mer, linear baseline",
        )
    if kind == "peptide":
        return Genome(
            name=name,
            features=tuple(default_blocks("peptide")),
            model="random_forest",
            scaler="none",
            notes="domain prior: composition + hydropathy windows",
        )
    # A linear baseline, deliberately not the best model: the loop should have
    # somewhere to climb to.  Starting from the strongest model would make every
    # mutation look like noise — an easy way to fake a null result.
    return Genome(name=name, features=tuple(default_blocks("tabular")),
                  model="logreg", scaler="standard", selector="variance",
                  notes="generic tabular prior: linear baseline")


# --------------------------------------------------------------------------
# Genome -> human-readable diff  (for lineage auditing and the gate report)
# --------------------------------------------------------------------------

MUTABLE_FIELDS = (
    "model", "imputer", "scaler", "selector", "calibrator", "class_weight",
    "threshold", "threshold_policy", "model_params", "selector_params",
    "features", "ensemble_members", "reasoning", "notes",
)


def diff(parent: Genome, child: Genome) -> str:
    """A compact unified-ish diff restricted to mutated fields."""
    lines: list[str] = []
    pf, cf = parent.to_dict(), child.to_dict()
    for f in MUTABLE_FIELDS:
        if pf.get(f) == cf.get(f):
            continue
        if f == "features":
            pb = [x["block"] + json.dumps(x.get("params", {}), sort_keys=True)
                  for x in pf.get("features", [])]
            cb = [x["block"] + json.dumps(x.get("params", {}), sort_keys=True)
                  for x in cf.get("features", [])]
            for b in cb:
                if b not in pb:
                    lines.append(f"+feature {b}")
            for b in pb:
                if b not in cb:
                    lines.append(f"-feature {b}")
            continue
        lines.append(f"~{f}: {_brief(pf.get(f))} -> {_brief(cf.get(f))}")
    return "\n".join(lines) or "(no structural change)"


def _brief(v: Any, n: int = 90) -> str:
    s = json.dumps(v, sort_keys=True) if not isinstance(v, str) else v
    return s if len(s) <= n else s[: n - 1] + "…"


def clone(g: Genome, **changes: Any) -> Genome:
    return replace(g, **changes)


def deep_clone(g: Genome) -> Genome:
    return Genome.from_dict(copy.deepcopy(g.to_dict()))


# --------------------------------------------------------------------------
# Registry of legal values — the mutation operator samples from these
# --------------------------------------------------------------------------

VALID_VALUES: dict[str, list[Any]] = {
    "model": ["logreg", "ridge", "random_forest", "extra_trees",
              "gradient_boosting", "hist_gradient_boosting", "knn_tanimoto",
              "naive_bayes", "svm_rbf", "mlp"],
    "imputer": ["median", "mean", "zero", "most_frequent"],
    "scaler": ["none", "standard", "robust", "minmax"],
    "selector": ["none", "variance", "univariate", "model"],
    "calibrator": ["none", "platt", "isotonic", "temperature"],
    "class_weight": ["balanced", None],
    "threshold_policy": ["fixed", "f1", "prevalence", "cost"],
}

#: Parameter grids per model — deliberately coarse so a mutation is a
#: *hypothesis*, not hyperparameter noise.
MODEL_PARAM_GRID: dict[str, list[dict[str, Any]]] = {
    "logreg": [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}, {"C": 10.0},
               {"penalty": "l1", "solver": "liblinear", "C": 0.1}],
    "ridge": [{"alpha": 1e-3}, {"alpha": 0.1}, {"alpha": 1.0}, {"alpha": 10.0}],
    "random_forest": [{"n_estimators": 200, "max_depth": None},
                      {"n_estimators": 400, "max_depth": 12, "min_samples_leaf": 2},
                      {"n_estimators": 500, "max_depth": 8, "max_features": "sqrt"}],
    "extra_trees": [{"n_estimators": 300, "max_depth": None},
                    {"n_estimators": 500, "max_depth": 16, "min_samples_leaf": 1}],
    "gradient_boosting": [{"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
                          {"n_estimators": 400, "learning_rate": 0.02, "max_depth": 4}],
    "hist_gradient_boosting": [{"max_iter": 200, "learning_rate": 0.06},
                               {"max_iter": 400, "learning_rate": 0.03,
                                "max_leaf_nodes": 31}],
    "knn_tanimoto": [{"k": 3}, {"k": 5}, {"k": 10}],
    "svm_rbf": [{"C": 1.0, "gamma": "scale"}, {"C": 10.0, "gamma": 0.001}],
    "mlp": [{"hidden": (128,), "alpha": 1e-4}, {"hidden": (256, 64), "alpha": 1e-3}],
    "naive_bayes": [{}],
}
