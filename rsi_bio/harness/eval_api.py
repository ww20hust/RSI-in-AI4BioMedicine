"""The evaluation API: score *one* candidate, fast, and hand the search to the agent.

Why this exists — the central design fork
-----------------------------------------
There are two ways to run self-improvement:

**Service mode.** The tool owns the loop. It proposes, evaluates, and selects
itself. That is what ``rsi_run`` does, and it is right when nobody is watching.

**Harness mode.** The *agent* proposes; the tool only scores. The agent sees
``{score, feedback}`` and decides the next candidate with the model it is already
paying for, using context it already has. The tool becomes a **verification
service**, not an agent.

Harness mode matters because:
  * it adds **no credentials** — no second API key inside the sandbox,
  * it uses the harness's own reasoning, which is better at tool use than any
    loop this repository could ship,
  * it is **composable**: nine harnesses can drive it with one function,
  * the evaluation is the part that must be trustworthy, and that is the part
    this repository actually has (real data, real graders, real leakage probes).

So the interface is deliberately tiny:

    rsi_eval(candidate, data=...) -> {"score": float, "feedback": {...}, ...}
    rsi_proposals(data=..., k=6) -> [{"candidate": {...}, "why": "..."}]

``rsi_proposals`` is a *starting point*, not a search: it returns the axes an
expert would try first, so an agent with a small context budget does not have to
invent them. The agent then iterates with ``rsi_eval``.

The candidate format is the genome dict (see ``rsi_bio.core.genome``). It is
plain JSON: an agent can write it, a human can read it, and a diff is meaningful.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

#: Hard cap on the feedback payload. An agent that receives 50k tokens of
#: evaluation log has lost the ability to reason about it, and most harnesses
#: truncate anyway. Written to a file instead, with the path returned.
MAX_FEEDBACK_CHARS = 4000


def _load_dataset(data: str | Path, *, target: str | None,
                  split: str | None, metric: str | None,
                  kind: str | None, task_type: str | None,
                  smiles_col: str | None = None,
                  exclude: list[str] | None = None):
    from ..core.dataset import load_csv_task
    from ..core.task_rsi import infer_task

    inf = infer_task(data, target=target, kind=kind, task_type=task_type,
                     metric=metric, split=split, smiles_col=smiles_col,
                     exclude=exclude)
    ds = load_csv_task(inf.task, data_root="/")
    return inf, ds


def _cache_key(ds, candidate: dict[str, Any]) -> str:
    import hashlib

    payload = json.dumps({"task": ds.task.fingerprint(), "genome": candidate},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def rsi_eval(candidate: dict[str, Any] | str, *, data: str | Path,
             target: str | None = None, split: str | None = None,
             metric: str | None = None, kind: str | None = None,
             task_type: str | None = None, smiles_col: str | None = None,
             exclude: list[str] | None = None,
             feedback: bool = True) -> dict[str, Any]:
    """Score one candidate genome on one dataset.

    ``candidate`` is a genome dict, or a JSON string. An empty dict means "the
    domain prior" — the honest starting point.

    Returns::

        {"ok": true,
         "score": 0.9054,
         "metric": "auc",
         "delta_vs_baseline": +0.0633,
         "scores": {...all metrics...},
         "feedback": {"weak_metric": ..., "suggestion": ..., ...},
         "genome": {...},
         "elapsed_s": 1.2}

    The ``feedback`` block is what makes the loop closed: it says what failed and
    why, in terms the *next* candidate can act on.
    """
    from ..core.genome import Genome, seed_genome
    from ..core.probes import run_all_probes
    from ..core.solver import GenomeError, solve

    t0 = time.perf_counter()
    inf, ds = _load_dataset(data, target=target, split=split, metric=metric,
                            kind=kind, task_type=task_type, smiles_col=smiles_col,
                            exclude=exclude)

    if isinstance(candidate, str):
        try:
            candidate = json.loads(candidate) if candidate.strip() else {}
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"candidate is not valid JSON: {exc}"}
    if not candidate:
        genome = seed_genome(ds.task.kind)
    else:
        try:
            genome = Genome.from_dict(candidate)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"candidate is not a valid genome: {exc}"}

    baseline = seed_genome(ds.task.kind)
    try:
        pred = solve(genome, ds)
    except GenomeError as exc:
        return {"ok": False, "error": f"genome could not execute: {exc}",
                "feedback": {"diagnosis": _diagnose_failure(str(exc), genome)}}
    except Exception as exc:  # noqa: BLE001 - never crash the agent's turn
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        base_pred = solve(baseline, ds)
        base_score = float(base_pred.scores["primary"])
    except Exception:  # noqa: BLE001
        base_pred, base_score = None, None

    out: dict[str, Any] = {
        "ok": True,
        "score": round(float(pred.scores["primary"]), 5),
        "metric": ds.task.metric,
        "higher_is_better": ds.task.metric not in ("rmse", "ece"),
        "baseline_score": round(base_score, 5) if base_score is not None else None,
        "delta_vs_baseline": round(float(pred.scores["primary"]) - base_score, 5)
        if base_score is not None else None,
        "scores": {k: round(float(v), 5) for k, v in pred.scores.items()},
        "genome": genome.to_dict(),
        "n_features": pred.n_features,
        "runtime_s": round(pred.runtime_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "task": inf.as_dict(),
    }

    # The same promotion probes service mode runs.  An agent that iterates by
    # hand is *more* likely to chase a leaky score than the autonomous loop is,
    # because nothing else in its context disagrees with it.  A candidate that
    # does not clear the probes is returned with ``ok: false`` and the score
    # withheld: there is no honest way to hand an agent a number it must not
    # optimise.
    probes = run_all_probes(ds, genome, score=float(pred.scores["primary"]))
    blocking = [v for v in probes["verdicts"].values()
                if v["severity"] == "veto" and not v["passed"]]
    if blocking:
        out["ok"] = False
        out["score_withheld"] = round(float(pred.scores["primary"]), 5)
        del out["score"]
        out["vetoes"] = [v["statement"] for v in blocking]
        out["probes"] = probes["verdicts"]
        out["feedback"] = {
            "diagnosis": ("this candidate's score is not reportable: "
                          + " ".join(v["statement"] for v in blocking)),
            "what_to_do": ("change the hypothesis, not the number. If the veto is "
                           "identity leakage, the model is reading the identifier "
                           "column — drop the `tabular` block or use a "
                           "structure-based block instead."),
        }
        return _bounded(out, ds, genome)

    out["probes"] = {k: v for k, v in probes["verdicts"].items() if not v["passed"]}
    out["vetoes"] = []

    if feedback:
        out["feedback"] = _feedback(pred, base_pred, genome, ds)
        out["next_moves"] = _next_moves(pred, base_pred, genome, ds)

    return _bounded(out, ds, genome)


def _bounded(out: dict[str, Any], ds, genome) -> dict[str, Any]:
    """Clip an oversized result to a file and keep the decision-relevant fields."""
    text = json.dumps(out, default=str)
    if len(text) > MAX_FEEDBACK_CHARS:
        p = Path(".rsi") / "evals"
        p.mkdir(parents=True, exist_ok=True)
        f = p / f"{_cache_key(ds, genome.to_dict())}.json"
        f.write_text(text)
        out["full_result_path"] = str(f)
        for k in ("scores", "task"):
            out.pop(k, None)
        out["truncated"] = ("full result written to full_result_path; the fields most "
                            "useful for choosing the next candidate are kept here")
    return out


# --------------------------------------------------------------------------
# Feedback: what to do next, derived from the numbers
# --------------------------------------------------------------------------

def _feedback(pred, base_pred, genome, ds) -> dict[str, Any]:
    """A short, actionable diagnosis. Never longer than a few lines."""
    s = pred.scores
    fb: dict[str, Any] = {"task_kind": ds.task.kind, "model": genome.base_model()}

    if ds.is_classification:
        if s.get("ece", 0) > 0.10:
            fb["calibration"] = (
                f"ECE {s['ece']:.3f} is high: probabilities are not usable for a "
                f"decision. Try a calibrator (platt / isotonic / temperature)."
            )
        prev = float(ds.meta().get("prevalence", 0.5))
        if prev < 0.15 and s.get("auc", 0) > 0.70 and s.get("auprc", 1) < 0.30:
            fb["ranking"] = (
                f"AUROC {s['auc']:.3f} but AUPRC {s['auprc']:.3f} at "
                f"{prev:.1%} prevalence: the model ranks well overall but is weak "
                f"exactly where it matters (the actives). Optimise AUPRC, consider "
                f"class_weight and a threshold policy."
            )
        if s.get("ef10", 1.0) < 1.2:
            fb["enrichment"] = (
                f"EF@10% is {s['ef10']:.2f}: barely better than random selection at "
                f"the top of the ranking, which is what a screening campaign uses."
            )
    else:
        if s.get("spearman", 1.0) < 0.5:
            fb["ranking"] = (
                f"Spearman {s['spearman']:.3f}: the model gets magnitudes roughly "
                f"right but orders variants poorly."
            )

    if base_pred is not None:
        d = float(pred.scores["primary"]) - float(base_pred.scores["primary"])
        fb["vs_baseline"] = round(d, 5)
        if d < -0.005:
            fb["regression"] = (f"worse than the domain prior by {d:.4f}: this "
                                f"candidate should be discarded.")
        elif abs(d) < 0.002:
            fb["plateau"] = ("indistinguishable from the baseline: change the "
                             "hypothesis class rather than a parameter.")

    fb["complexity"] = round(genome.complexity(), 2)
    return fb


def _next_moves(pred, base_pred, genome, ds) -> list[dict[str, Any]]:
    """Concrete candidate edits, ordered by expected value.

    This is the part that makes harness mode efficient: instead of the agent
    guessing what to change, the tool proposes two or three *typed* edits it can
    apply or reject. Each one is a hypothesis, not a hyperparameter jiggle.
    """
    from ..core.genome import MODEL_PARAM_GRID, VALID_VALUES, clone

    moves: list[dict[str, Any]] = []
    s = pred.scores

    def add(label: str, child, why: str) -> None:
        moves.append({"label": label, "why": why, "candidate": child.to_dict()})

    # 1. hypothesis class — but only when this one looks saturated.
    #
    # Proposing "try a different model" unconditionally is how a naive loop
    # proposes a downgrade: on Lipophilicity the forest scores 0.761 and the
    # gradient-boosted model 0.762, and "change model" as the top move costs the
    # agent a turn to lose 0.001.  A tree ensemble that is already strong on a
    # tabular task has nowhere to go by swapping class; feature work is the
    # better axis then.
    trees = {"random_forest", "extra_trees", "gradient_boosting",
             "hist_gradient_boosting"}
    strong_tree = genome.base_model() in trees and s.get("primary", 0) > 0.75
    if not strong_tree:
        alt = [m for m in ("random_forest", "hist_gradient_boosting", "extra_trees",
                           "gradient_boosting", "logreg")
               if m != genome.base_model()]
        if alt:
            m = alt[0]
            add(f"model={m}",
                clone(genome, model=m, ensemble_members=(),
                      model_params=dict((MODEL_PARAM_GRID.get(m) or [{}])[0]),
                      scaler="standard" if m == "logreg" else "none"),
                f"a different hypothesis class is the highest-value single change "
                f"from {genome.base_model()}, which has not saturated this task")

    # 2. calibration, when it is the actual problem
    if ds.is_classification and s.get("ece", 0) > 0.08 and genome.calibrator == "none":
        add("calibrate", clone(genome, calibrator="platt", ensemble_members=()),
            f"ECE {s['ece']:.3f}: calibration is a separate, cheap fix")

    # 3. decision rule, when ranking is fine but the cutoff is wrong
    if ds.is_classification and s.get("auc", 0) > 0.75 and genome.threshold_policy == "fixed":
        add("threshold=prevalence",
            clone(genome, threshold_policy="prevalence", ensemble_members=()),
            "the ranking is fine; the 0.5 cutoff is not appropriate for an "
            "imbalanced endpoint")

    # 4. feature view
    if ds.task.kind == "molecular":
        from ..core.genome import FeatureSpec

        present = {f.block for f in genome.features}
        if "atom_pair" not in present:
            add("+atom_pair",
                clone(genome, ensemble_members=(),
                      features=genome.features
                      + (FeatureSpec("atom_pair", {"radius": 2, "n_bits": 1024}),)),
                "a scaffold-robust view of the same molecules")
        if "charges" not in present:
            add("+charges",
                clone(genome, ensemble_members=(),
                      features=genome.features + (FeatureSpec("charges", {"bins": 12}),)),
                "electrostatics are often what distinguishes a binder from a decoy")

    # 5. ensembling, when a single model has plateaued
    if not genome.ensemble_members and base_pred is not None:
        # The sibling must carry *its own* hyperparameters.  Cloning the parent
        # keeps `model_params`, and a grid entry for one estimator is often
        # invalid for another (``max_iter`` belongs to hist_gradient_boosting,
        # not RandomForest).  Every structural mutation has to clear parameters
        # that belong to the estimator it replaces.
        sib_model = ("random_forest" if genome.base_model() != "random_forest"
                     else "extra_trees")
        sibling = clone(
            genome, model=sib_model, scaler="none", ensemble_members=(),
            model_params=dict((MODEL_PARAM_GRID.get(sib_model) or [{}])[0]),
        )
        add("ensemble",
            clone(genome, model="ensemble_mean",
                  ensemble_members=(genome, sibling)),
            "two complementary views usually beat one, at the same inference cost "
            "as the better member")

    return moves[:4]


def _diagnose_failure(error: str, genome) -> str:
    if "requires SMILES" in error or "requires sequences" in error:
        return ("this genome uses a molecular feature block but the task has no "
                "molecule column; pass smiles_col= or use tabular blocks only.")
    if "removed every column" in error:
        return ("feature selection dropped everything: raise the selector "
                "threshold or set selector='none'.")
    if "unknown model" in error:
        return "unsupported model name for this task type."
    return "the candidate could not be executed; see error."


# --------------------------------------------------------------------------
# Starting points
# --------------------------------------------------------------------------

def rsi_proposals(data: str | Path, *, target: str | None = None,
                  k: int = 6, split: str | None = None,
                  kind: str | None = None,
                  exclude: list[str] | None = None) -> dict[str, Any]:
    """The axes an expert would try first, scored, so an agent can start anywhere.

    This is a *sweep*, not a search: it costs k evaluations and returns them
    ranked. An agent with a small context budget can pick one and iterate, or
    apply the best directly.
    """
    from ..core.genome import MODEL_PARAM_GRID, FeatureSpec, clone, seed_genome
    from ..core.probes import run_all_probes
    from ..core.solver import GenomeError, solve

    inf, ds = _load_dataset(data, target=target, split=split, kind=kind,
                            metric=None, task_type=None, exclude=exclude)
    seed = seed_genome(ds.task.kind)
    cands: list[tuple[str, str, Any]] = []

    for m in ("random_forest", "hist_gradient_boosting", "extra_trees",
              "gradient_boosting", "logreg"):
        if m == seed.model:
            continue
        cands.append((f"model={m}", "hypothesis class",
                      clone(seed, model=m, ensemble_members=(),
                            model_params=dict((MODEL_PARAM_GRID.get(m) or [{}])[0]),
                            scaler="standard" if m == "logreg" else "none")))

    if ds.task.kind == "molecular":
        for block, params in (("atom_pair", {"radius": 2, "n_bits": 1024}),
                              ("charges", {"bins": 12})):
            cands.append((f"+{block}", "feature view",
                          clone(seed, ensemble_members=(),
                                features=seed.features + (FeatureSpec(block, params),))))

    scored = []
    for label, axis, g in cands:
        try:
            p = solve(g, ds)
        except (GenomeError, ValueError, TypeError):
            continue
        scored.append({
            "label": label, "axis": axis,
            "score": round(float(p.scores["primary"]), 5),
            "metric": ds.task.metric,
            "candidate": g.to_dict(),
        })
    scored.sort(key=lambda d: -d["score"])
    base = solve(seed, ds)

    # Proposals are only useful if the *starting frame* is honest.  Running the
    # dataset-level probes here means an agent learns about a leak before it
    # spends its context climbing toward one.
    dataset_probes = run_all_probes(ds, seed, identity_check=True)
    out: dict[str, Any] = {
        "ok": True,
        "baseline": round(float(base.scores["primary"]), 5),
        "metric": ds.task.metric,
        "proposals": scored[:k],
        "next": "call rsi_eval(candidate) with any proposal, or edit one and "
                "call rsi_eval again.",
    }
    if dataset_probes["blocked"]:
        out["ok"] = False
        out["vetoes"] = dataset_probes["vetoes"]
        out["feedback"] = {
            "diagnosis": ("this dataset cannot produce a trustworthy score yet: "
                          + " ".join(dataset_probes["vetoes"])),
            "what_to_do": ("fix the data before searching: drop the named columns "
                           "with `exclude=[...]` (CLI: `--exclude COL`) and call "
                           "rsi_proposals again."),
        }
    elif dataset_probes["warnings"]:
        out["warnings"] = dataset_probes["warnings"]
    return out
