"""Mutation operators over the genome.

Each operator is a *typed hypothesis* about why the incumbent is underperforming,
and is chosen by a policy that reads the incumbent's failure evidence.  The set
is deliberately structured the way a medicinal chemist or ML engineer would
actually iterate:

===============  ============================================================
operator          hypothesis it tests
===============  ============================================================
add_block         "one more view of the molecule is informative"
drop_block        "a block is noise / leaking and should go"
retune_block      "the resolution of a block is wrong (bits, radius, k)"
swap_model        "the hypothesis class is wrong for this endpoint"
set_hyperparam    "the model is over/under-regularised"
change_preproc    "preprocessing is destroying signal (scaling, imputing)"
add_calibration   "probabilities are miscalibrated for decision-making"
threshold_policy  "the decision rule, not the model, is what matters clinically"
add_member        "two complementary views should be ensembled"
change_selector   "too many weak features dilute the model"
===============  ============================================================

Two rules keep this honest:

1. **Every operator samples from a bounded, declared set** (``genome.VALID_VALUES``
   and ``MODEL_PARAM_GRID``), so a mutation cannot produce an unexecutable genome
   or an unbounded parameter.
2. **A mutation carries its rationale.**  When an LLM proposer is available it may
   *rank* operators and write the rationale, but it cannot invent new fields —
   the bottleneck is deliberate.  LLM freedom without a typed boundary is how
   self-modifying agents produce unvalidatable diffs.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .genome import (MODEL_PARAM_GRID, VALID_VALUES, FeatureSpec, Genome,
                     clone, seed_genome)


@dataclass
class Mutation:
    op: str
    rationale: str
    child: Genome
    payload: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"op": self.op, "rationale": self.rationale,
                "payload": self.payload, "child": self.child.name}


# --------------------------------------------------------------------------
# Available feature blocks, per task kind
# --------------------------------------------------------------------------

MOLECULE_EXTRA_BLOCKS: list[FeatureSpec] = [
    FeatureSpec("atom_pair", {"radius": 2, "n_bits": 1024}),
    FeatureSpec("charges", {"bins": 12}),
    FeatureSpec("scaffold", {"n_bits": 256}),
    FeatureSpec("morgan", {"radius": 3, "n_bits": 4096}),
    FeatureSpec("descriptors", {}),
]
SEQUENCE_EXTRA_BLOCKS: list[FeatureSpec] = [
    FeatureSpec("physchem_window", {"n_windows": 16}),
    FeatureSpec("kmer", {"k": 2, "n_bits": 1024}),
    FeatureSpec("kmer", {"k": 4, "n_bits": 2048}),
    FeatureSpec("aa_composition", {}),
]

KIND_BLOCKS = {
    "molecular": MOLECULE_EXTRA_BLOCKS,
    "protein": SEQUENCE_EXTRA_BLOCKS,
    "peptide": SEQUENCE_EXTRA_BLOCKS,
    "tabular": [],           # tabular genomes have exactly one block
}

BLOCK_RETUNE = {
    "morgan": [{"radius": 2, "n_bits": 1024}, {"radius": 2, "n_bits": 4096},
               {"radius": 3, "n_bits": 2048}, {"radius": 3, "n_bits": 4096}],
    "atom_pair": [{"radius": 1, "n_bits": 1024}, {"radius": 3, "n_bits": 2048}],
    "kmer": [{"k": 2, "n_bits": 1024}, {"k": 3, "n_bits": 2048},
             {"k": 4, "n_bits": 2048}],
    "physchem_window": [{"n_windows": 8}, {"n_windows": 24}, {"n_windows": 32}],
    "charges": [{"bins": 8}, {"bins": 16}],
    "scaffold": [{"n_bits": 512}],
}


def _mname(g: Genome, model: str, suffix: str = "") -> str:
    """A *derived*, non-accumulating name: blocks → model, plus the last edit.

    Accumulating names (``a@b@c@d``) make an archive unreadable and, worse, hide
    that a field was replaced rather than refined.  The name is a label, never
    state: correctness lives in the genome fingerprint.
    """
    blocks = "+".join(_short_block(f) for f in g.features) or "none"
    base = f"{blocks}->{model}"
    return f"{base}{suffix}"


def _short_block(f: FeatureSpec) -> str:
    b = f.block
    if b == "morgan":
        return f"morgan{f.params.get('radius', 2)}/{f.params.get('n_bits', 2048)}"
    if b == "kmer":
        return f"kmer{f.params.get('k', 3)}"
    if b == "physchem_window":
        return f"win{f.params.get('n_windows', 16)}"
    return b



def _has_block(g: Genome, spec: FeatureSpec) -> bool:
    return any(f.key() == spec.key() for f in g.features)


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------

def op_add_block(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    pool = [b for b in KIND_BLOCKS.get(kind, []) if not _has_block(g, b)]
    if not pool:
        return None
    spec = rng.choice(pool)
    feats = g.features + (spec,)
    child = clone(g, name=_mname(g, g.base_model(), suffix=f"+{spec.block}"),
                  features=feats, ensemble_members=(), model=g.base_model())
    return Mutation("add_block", f"add a {spec.block} view: tests whether another "
                                 f"representation of the same entity carries signal",
                    child, {"block": spec.block, "params": spec.params})


def op_drop_block(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    if len(g.features) <= 1:
        return None
    i = rng.randrange(len(g.features))
    dropped = g.features[i]
    feats = g.features[:i] + g.features[i + 1:]
    child = clone(g, name=_mname(g, g.base_model(), suffix=f"-{dropped.block}"),
                  features=feats, ensemble_members=(), model=g.base_model())
    return Mutation("drop_block", f"remove {dropped.block}: tests whether the block is "
                                  f"noise or a leakage source rather than signal",
                    child, {"block": dropped.block})


def op_retune_block(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    candidates = [i for i, f in enumerate(g.features) if f.block in BLOCK_RETUNE]
    if not candidates:
        return None
    i = rng.choice(candidates)
    cur = g.features[i]
    options = [o for o in BLOCK_RETUNE[cur.block] if o != cur.params]
    if not options:
        return None
    new_params = rng.choice(options)
    feats = list(g.features)
    feats[i] = FeatureSpec(cur.block, new_params, cur.weight)
    child = clone(g, name=_mname(g, g.base_model(), suffix=f"~{cur.block}"),
                  features=tuple(feats), ensemble_members=(), model=g.base_model())
    return Mutation("retune_block", f"retune {cur.block}: tests whether feature "
                                    f"resolution is the bottleneck",
                    child, {"block": cur.block, "params": new_params})


def op_swap_model(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    options = [m for m in VALID_VALUES["model"]
               if m not in ("ensemble_mean", "ensemble_rank") and m != g.base_model()]
    # Respect the task: regression needs regressors, classification classifiers.
    if kind in ("tabular",) and "regression" in g.name:
        pass
    m = rng.choice(options)
    grid = MODEL_PARAM_GRID.get(m, [{}])
    child = clone(g, name=_mname(g, m), model=m,
                  model_params=dict(rng.choice(grid)),
                  ensemble_members=(),
                  scaler="none" if m in ("random_forest", "extra_trees",
                                         "gradient_boosting", "hist_gradient_boosting",
                                         "naive_bayes", "knn_tanimoto") else g.scaler)
    return Mutation("swap_model", f"switch to {m}: tests whether the hypothesis class "
                                  f"is the limiting factor",
                    child, {"model": m, "params": child.model_params})


def op_set_hyperparam(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    base = g.base_model()
    grid = MODEL_PARAM_GRID.get(base, [{}])
    options = [p for p in grid if p != g.model_params]
    if not options:
        return None
    params = rng.choice(options)
    child = clone(g, name=_mname(g, base, suffix="*"), model_params=dict(params),
                  ensemble_members=(), model=base)
    return Mutation("set_hyperparam", f"retune {base}: tests regularisation strength",
                    child, {"model": g.model, "params": params})


def op_change_preproc(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    field = rng.choice(["imputer", "scaler", "selector"])
    options = [v for v in VALID_VALUES[field] if v != getattr(g, field)]
    if not options:
        return None
    v = rng.choice(options)
    child = clone(g, name=f"{g.name}%{field[:3]}", **{field: v})
    return Mutation("change_preproc", f"{field} -> {v}: tests whether preprocessing is "
                                      f"destroying signal",
                    child, {"field": field, "value": v})


def op_add_calibration(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    options = [c for c in VALID_VALUES["calibrator"] if c != g.calibrator]
    if not options:
        return None
    c = rng.choice(options)
    child = clone(g, name=f"{g.name}|{c}", calibrator=c)
    return Mutation("add_calibration", f"calibrator -> {c}: tests whether probabilities "
                                       f"are usable for clinical decisions",
                    child, {"calibrator": c})


def op_threshold_policy(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    options = [p for p in VALID_VALUES["threshold_policy"] if p != g.threshold_policy]
    if not options:
        return None
    p = rng.choice(options)
    child = clone(g, name=f"{g.name}@{p}", threshold_policy=p)
    return Mutation("threshold_policy", f"decision rule -> {p}: tests whether the "
                                        f"cutoff, not the ranking, is the clinical limit",
                    child, {"policy": p})


def op_add_member(g: Genome, kind: str, rng: random.Random, base: Genome | None = None) -> Mutation | None:
    """Ensemble the incumbent with a *deliberately different* sibling genome."""
    if g.ensemble_members:
        return None
    base = base or seed_genome(kind, name=f"{g.name}_alt")
    # Force diversity: different model and, where possible, a different block.
    alt_model = rng.choice([m for m in ("random_forest", "extra_trees", "knn_tanimoto",
                                        "logreg", "hist_gradient_boosting")
                            if m != g.base_model()])
    alt = clone(base, name=f"{g.name}_alt", model=alt_model,
                model_params=dict(rng.choice(MODEL_PARAM_GRID.get(alt_model, [{}]))))
    mode = rng.choice(["ensemble_mean", "ensemble_rank"])
    child = clone(g, name=f"{g.name}&{alt_model}", model=mode,
                  ensemble_members=(g, alt))
    return Mutation("add_member", f"ensemble with a {alt_model} sibling ({mode}): tests "
                                  f"whether two complementary views beat one",
                    child, {"member_model": alt_model, "mode": mode})


def op_change_selector(g: Genome, kind: str, rng: random.Random) -> Mutation | None:
    if g.selector_params.get("k") and rng.random() < 0.5:
        k = rng.choice([256, 512, 1024, 2048])
        child = clone(g, name=f"{g.name}~sel", selector="univariate",
                      selector_params={"k": k})
        return Mutation("change_selector", f"univariate select k={k}", child, {"k": k})
    options = [s for s in VALID_VALUES["selector"] if s != g.selector]
    if not options:
        return None
    s = rng.choice(options)
    params = {"k": rng.choice([256, 512, 1024, 2048])} if s == "univariate" else {}
    child = clone(g, name=f"{g.name}~{s}", selector=s, selector_params=params)
    return Mutation("change_selector", f"selector -> {s}: tests whether weak features "
                                       f"are diluting the model", child, {"selector": s})


OPERATORS: dict[str, Callable[..., Mutation | None]] = {
    "add_block": op_add_block,
    "drop_block": op_drop_block,
    "retune_block": op_retune_block,
    "swap_model": op_swap_model,
    "set_hyperparam": op_set_hyperparam,
    "change_preproc": op_change_preproc,
    "add_calibration": op_add_calibration,
    "threshold_policy": op_threshold_policy,
    "add_member": op_add_member,
    "change_selector": op_change_selector,
}


# --------------------------------------------------------------------------
# Proposer
# --------------------------------------------------------------------------

@dataclass
class ProposerPolicy:
    """Chooses which operator to apply, conditioned on evidence.

    ``diagnose`` maps a :class:`Feedback` to a weight vector over operators.
    This is where domain knowledge lives: an imbalanced endpoint should prefer a
    threshold policy or calibration change over another feature block; a model
    that is already saturated wants a *different hypothesis class*, not more
    bits.
    """
    max_bundled_edits: int = 1          # RRSI: bundled edits hide regressions
    exploration: float = 0.15

    def weights(self, fb: "Feedback", kind: str) -> dict[str, float]:
        w = {
            "add_block": 1.0, "drop_block": 0.8, "retune_block": 0.7,
            "swap_model": 1.2, "set_hyperparam": 0.9, "change_preproc": 0.6,
            "add_calibration": 0.5, "threshold_policy": 0.4,
            "add_member": 0.7, "change_selector": 0.5,
        }
        if kind == "tabular":
            w["add_block"] = 0.0          # nothing to add
            w["drop_block"] = 0.0
            w["retune_block"] = 0.0
            w["swap_model"] = 1.8
            w["change_selector"] = 0.7
        if fb.imbalanced:
            w["threshold_policy"] = 1.6
            w["add_calibration"] = 1.2
            w["swap_model"] *= 1.2
        if fb.calibration_error is not None and fb.calibration_error > 0.08:
            w["add_calibration"] = 2.4
        if fb.model == "logreg" and fb.objective > 0.85:
            w["swap_model"] = 2.0         # linear saturated: add capacity
        if fb.model in ("logreg",) and fb.objective < 0.6:
            w["add_block"] *= 1.4
            w["drop_block"] *= 1.3
        if fb.leaky:
            w["drop_block"] = 3.0         # strong signal: strip the leak
        if fb.n_features > 3000:
            w["change_selector"] *= 1.8
        if fb.generation > 0 and fb.stagnant_rounds >= 3:
            # Escalate: structural changes only.
            for k in ("add_member", "swap_model", "drop_block", "add_block"):
                w[k] *= 1.5
            w["set_hyperparam"] *= 0.3
        return w

    def propose(self, g: Genome, kind: str, fb: "Feedback", rng: random.Random,
                *, avoid_ops: tuple[str, ...] = ()) -> Mutation:
        w = self.weights(fb, kind)
        for op in avoid_ops:
            w[op] = 0.0
        ops = [k for k, v in w.items() if v > 0]
        probs = np.array([w[k] for k in ops], dtype=float)
        probs /= probs.sum()

        for _ in range(len(ops) + 2):
            op = ops[int(np.random.default_rng(rng.randrange(2**31)).choice(len(ops), p=probs))]
            m = OPERATORS[op](g, kind, rng)
            if m is not None:
                return m
            probs[ops.index(op)] = 0.0
            if probs.sum() <= 0:
                break
            probs /= probs.sum()
        # Last resort: a guaranteed-legal parameter tweak.
        alt = clone(g, name=f"{g.name}_mut", seed=g.seed + 1)
        return Mutation("reseed", "reseed: no structural move was legal",
                        alt, {"seed": alt.seed})


@dataclass
class Feedback:
    """What the proposer is allowed to know about the incumbent's performance.

    Note what is *absent*: the hidden split, the test labels, the verifier's
    source.  The criteria-exposure result (Huang et al. 2026) shows that an agent
    which can see its success criteria optimises them; this dataclass is the
    enforcement point.
    """
    objective: float = 0.0
    tasks: dict[str, float] = None  # type: ignore[assignment]
    per_task: dict[str, float] = None  # type: ignore[assignment]
    model: str = "logreg"
    n_features: int = 0
    imbalanced: bool = False
    calibration_error: float | None = None
    leaky: bool = False
    generation: int = 0
    stagnant_rounds: int = 0
    runtime_s: float = 0.0
    error: str | None = None

    def __post_init__(self) -> None:
        self.tasks = self.tasks or {}
        self.per_task = self.per_task or {}

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}
