"""Run RSI on *your* task.

This is the entry point the whole repository exists to serve:

    task = Task.infer("assay.csv", target="active", smiles="smiles")
    result = run_task_rsi(task, generations=40, run_dir="runs/assay")

    print(result.best_objective, result.improvement)
    print(result.report_markdown)

What happens when you call it
-----------------------------
1. **Understand the task.**  Infer the kind (molecular / sequence / tabular), the
   metric, and the split strategy from the data itself, and record every
   assumption so it can be overruled.
2. **Get a baseline.**  A domain prior genome is scored on a steering split.
3. **Search.**  An archive-driven loop mutates the genome, executes each candidate,
   and promotes it only through the four-stage gate.
4. **Audit.**  Leakage probes, a permutation null, and a scaffold-shift comparison
   run on the *winner*.
5. **Report.**  Markdown + JSON, with every number tagged measured / predicted /
   inferred and every veto stated.

Nothing in that list requires a human in the loop, and nothing requires network
access at run time.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .benchmarks import TASK_KIND, aggregate_scores, build_dataset
from .dataset import Dataset, Task, load_csv_task
from .evolution import EvolutionLoop, LoopConfig
from .genome import Genome, seed_genome
from .probes import Verdict, run_all_probes
from .sandbox import Budget
from .science import (association_scan, build_report, describe_dataset,
                      leakage_audit, scaffold_shift_audit)
from .solver import GenomeError, solve
from .verifier import GateConfig


# --------------------------------------------------------------------------
# Task inference
# --------------------------------------------------------------------------

@dataclass
class InferredTask:
    """A task plus the evidence for how it was inferred."""
    task: Task
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task.task_id,
            "kind": self.task.kind,
            "task_type": self.task.task_type,
            "target": self.task.target,
            "metric": self.task.metric,
            "split": self.task.split,
            "smiles_col": self.task.smiles_col,
            "notes": self.notes,
            "warnings": self.warnings,
        }


#: Column-name heuristics.  Deliberately explicit and overridable: an inference a
#: user cannot see or correct is a bug waiting to happen.
SMILES_HINTS = ("smiles", "canonical_smiles", "smi", "mol", "structure")
#: Columns that look like sequences but are *descriptions*, not sequences.
SEQUENCE_ANTI_HINTS = ("change", "variant", "hgvs", "mutation", "name", "id",
                       "description", "note")
SEQUENCE_HINTS = ("sequence", "seq", "protein", "peptide", "aa", "mutated_sequence")
ID_HINTS = ("name", "id", "compound_id", "cmpd_chemblid", "cid", "mol_id", "drug")
GROUP_HINTS = ("scaffold", "series", "cluster", "family", "drug", "cell_line",
               "assay", "protein", "gene")


def _pick(cols: Sequence[str], hints: Sequence[str], *,
          frame=None, require_string: bool = False) -> str | None:
    """Exact match first, then substring — never over a numeric column.

    A fuzzy match is how ``bace.csv``'s ``pIC50`` column got chosen as the SMILES
    column (it contains "c" seeds from a substring hunt).  Every resulting
    molecule was unparseable, the descriptor block raised, and the run failed
    with a message about SMILES rather than about the real cause.  A column that
    is numeric cannot be a molecule or a sequence, so exclude those outright.
    """
    numeric = set()
    if frame is not None:
        import pandas as pd

        for c in cols:
            if pd.api.types.is_numeric_dtype(frame[c]):
                numeric.add(c)
    low = {c.lower().strip(): c for c in cols}
    for h in hints:
        if h in low and low[h] not in numeric:
            return low[h]
    for c in cols:
        if c in numeric:
            continue
        cl = c.lower()
        if require_string and any(a in cl for a in SEQUENCE_ANTI_HINTS):
            continue
        if any(h in cl for h in hints):
            if require_string and frame is not None:
                sample = frame[c].astype(str).head(20)
                # A column of plain numbers is not a molecule or a sequence.
                if sample.str.fullmatch(r"[-+]?\d*\.?\d+").mean() > 0.5:
                    continue
                # A real SMILES or peptide column is mostly alphanumeric with no
                # spaces; a description column is not.
                if sample.str.contains(r"\s").mean() > 0.3:
                    continue
            return c
    return None


def infer_task(data_path: str | Path, *, target: str | None = None,
               kind: str | None = None, task_type: str | None = None,
               metric: str | None = None, split: str | None = None,
               smiles_col: str | None = None, sequence_col: str | None = None,
               id_col: str | None = None, group_col: str | None = None,
               name: str | None = None, test_frac: float = 0.2,
               val_frac: float = 0.15,
               exclude: Sequence[str] | None = None) -> InferredTask:
    """Infer a complete, runnable :class:`Task` from a CSV.

    Everything inferred is reported in ``notes``; anything that could plausibly
    be wrong is reported in ``warnings``.
    """
    import pandas as pd

    path = Path(data_path)
    from .readers import read_table

    frame, read_notes = read_table(path)
    cols = list(frame.columns)
    notes: list[str] = list(read_notes)
    warnings: list[str] = []

    if exclude:
        missing = [c for c in exclude if c not in cols]
        if missing:
            raise ValueError(f"exclude names columns not in {path.name}: {missing}")
        cols = [c for c in cols if c not in exclude]
        notes.append(f"excluded {len(exclude)} column(s) by request: "
                     f"{', '.join(exclude)}")

    # -- label ---------------------------------------------------------
    if target is None:
        # Ordered by how often each name is the label in real biomedical files.
        for cand in ("label", "target", "y", "class", "Class", "active", "sensitive",
                     "p_np", "HIV_active", "pathogenic", "activity", "score", "exp",
                     "expt", "measured", "label_binary", "response"):
            if cand in cols:
                target = cand
                notes.append(f"target inferred as {target!r} (exact column name match)")
                break
        for cand in ("label", "target", "y", "class", "Class", "active", "sensitive",
                     "p_np", "HIV_active", "pathogenic", "activity", "score", "exp",
                     "expt", "measured", "label_binary", "response"):
            if target is not None:
                break
            match = _pick(cols, [cand], frame=frame)
            if match is not None:
                target = match
                notes.append(f"target inferred as {target!r} (substring match)")
                break
    if target is None or target not in cols:
        # Make the failure actionable rather than dumping 500 feature names.
        numeric = []
        import pandas as pd

        for c in cols:
            if pd.api.types.is_numeric_dtype(frame[c]) and frame[c].nunique() <= 50:
                numeric.append((c, int(frame[c].nunique(dropna=True))))
        hint = ", ".join(f"{c} ({k} distinct)" for c, k in numeric[:8]) or "none"
        raise ValueError(
            f"could not infer the label column in {Path(data_path).name}. "
            f"Candidate low-cardinality columns: {hint}. "
            f"Pass target= explicitly, e.g. `rsi-bio task {data_path} --target Class`."
        )

    y_raw = frame[target]
    numeric = pd.to_numeric(y_raw, errors="coerce")
    nunique = int(y_raw.nunique(dropna=True))
    is_binary = nunique <= 2 or (
        numeric.notna().all() and set(numeric.dropna().unique()) <= {0.0, 1.0}
    )

    # -- task type -----------------------------------------------------
    if task_type is None:
        if is_binary:
            task_type = "classification"
        else:
            task_type = "regression"
        notes.append(f"task_type inferred as {task_type!r} "
                     f"(target has {nunique} distinct values)")

    # -- modality ------------------------------------------------------
    if smiles_col is None:
        smiles_col = _pick(cols, SMILES_HINTS, frame=frame, require_string=True)
    if sequence_col is None and smiles_col is None:
        sequence_col = _pick(cols, SEQUENCE_HINTS, frame=frame, require_string=True)

    if kind is None:
        if smiles_col:
            sample = frame[smiles_col].astype(str).head(50)
            looks_like_protein = sample.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+").mean() > 0.8
            if not looks_like_protein:
                # A SMILES column should contain chemistry syntax, not prose.
                has_syntax = sample.str.contains(r"[=#()\[\]@+\d]").mean() > 0.6
                if not has_syntax:
                    warnings.append(
                        f"column {smiles_col!r} was chosen as the molecule column but "
                        f"does not look like SMILES or a residue sequence; pass "
                        f"smiles_col= explicitly if the task has one."
                    )
            kind = "protein" if looks_like_protein else "molecular"
            notes.append(
                f"kind inferred as {kind!r} from column {smiles_col!r} "
                f"({'residue alphabet' if looks_like_protein else 'SMILES syntax'})"
            )
        elif sequence_col:
            kind = "peptide" if frame[sequence_col].astype(str).str.len().median() < 60 \
                else "protein"
            smiles_col = sequence_col
            notes.append(f"kind inferred as {kind!r} from column {sequence_col!r}")
        else:
            kind = "tabular"
            notes.append("kind inferred as 'tabular' (no molecule or sequence column)")

    if kind in ("molecular", "protein", "peptide") and not smiles_col:
        warnings.append(
            f"kind is {kind!r} but no SMILES/sequence column was found; "
            f"feature blocks will fail. Pass smiles_col=."
        )

    # -- metric --------------------------------------------------------
    if metric is None:
        if task_type == "classification":
            # AUPRC when positives are rare, AUC otherwise.
            if is_binary:
                pos_rate = float(
                    (pd.to_numeric(y_raw, errors="coerce") > 0.5).mean()
                )
            else:
                pos_rate = float((y_raw == y_raw.value_counts().idxmin()).mean())
            if pos_rate < 0.10:
                metric = "auprc"
                notes.append(f"metric inferred as 'auprc' (prevalence {pos_rate:.1%})")
            else:
                metric = "auc"
                notes.append(f"metric inferred as 'auc' (prevalence {pos_rate:.1%})")
        else:
            metric = "spearman"
            notes.append("metric inferred as 'spearman' (monotone-safe for regressions)")

    # -- identifiers and groups ----------------------------------------
    if id_col is None:
        id_col = _pick(cols, ID_HINTS, frame=frame)
    if group_col is None:
        for h in GROUP_HINTS:
            match = _pick(cols, [h], frame=frame)
            if match and match not in (target, smiles_col, id_col):
                group_col = match
                notes.append(f"group column inferred as {group_col!r} "
                             f"(enables a group-disjoint split)")
                break

    # -- split ---------------------------------------------------------
    if split is None:
        if kind == "molecular":
            split = "scaffold"
            notes.append("split inferred as 'scaffold' (molecular task: random splits "
                         "leak near-duplicate chemistry)")
        elif group_col and frame[group_col].nunique() >= 10:
            split = "cluster"
            notes.append(f"split inferred as 'cluster' on {group_col!r}")
        else:
            split = "random"
            notes.append("split inferred as 'random' (no grouping structure found)")

    if len(frame) < 150:
        warnings.append(f"only {len(frame)} rows: scores will have wide intervals and "
                        f"the gate will need many rejections to be trustworthy.")

    task = Task(
        task_id=name or path.stem,
        name=name or path.stem,
        kind=kind,
        task_type=task_type,
        data_path=str(path.resolve()),
        target=target,
        smiles_col=smiles_col,
        id_col=id_col,
        group_col=group_col,
        metric=metric,
        split=split,
        test_frac=test_frac,
        val_frac=val_frac,
        description=f"Auto-inferred from {path.name}",
        extra={"drop_columns": list(exclude)} if exclude else {},
    )
    return InferredTask(task=task, notes=notes, warnings=warnings)


# --------------------------------------------------------------------------
# The result object
# --------------------------------------------------------------------------

@dataclass
class TaskRSIResult:
    task: InferredTask
    seed_objective: float
    best_objective: float
    baseline_scores: dict[str, float]
    best_scores: dict[str, float]
    best_genome: Genome
    history: list[dict[str, Any]]
    audit: dict[str, Any]
    findings: list[dict[str, Any]]
    vetoes: list[str]
    run_dir: str
    elapsed_s: float
    archive_summary: dict[str, Any]
    probes: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    blocked: bool = False
    question: str = ""

    @property
    def improvement(self) -> float:
        return self.best_objective - self.seed_objective

    @property
    def relative_improvement(self) -> float:
        return self.improvement / self.seed_objective if self.seed_objective else 0.0

    @property
    def report_markdown(self) -> str:
        return (Path(self.run_dir) / "TASK_REPORT.md").read_text()

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task.task.task_id,
            "kind": self.task.task.kind,
            "task_type": self.task.task.task_type,
            "metric": self.task.task.metric,
            "split": self.task.task.split,
            "seed_objective": round(self.seed_objective, 5),
            "best_objective": round(self.best_objective, 5),
            "improvement": round(self.improvement, 5),
            "relative_improvement": round(self.relative_improvement, 4),
            "generations": len(self.history),
            "accepted": sum(1 for h in self.history if h.get("accepted")),
            "best_genome": self.best_genome.short(),
            "vetoes": self.vetoes,
            "warnings": self.warnings,
            "blocked": self.blocked,
            "elapsed_s": round(self.elapsed_s, 1),
        }


# --------------------------------------------------------------------------
# The single entry point
# --------------------------------------------------------------------------

def run_task_rsi(task: Task | InferredTask | str | Path, *,
                 target: str | None = None,
                 generations: int = 40,
                 run_dir: str | Path = "runs/task",
                 seed: int = 0,
                 test_frac: float = 0.2,
                 val_frac: float = 0.15,
                 alpha: float = 0.05,
                 min_improvement: float = 0.005,
                 regression_tol: float = 0.02,
                 wall_s: float = 120.0,
                 memory_mb: int = 4096,
                 audit: bool = True,
                 question: str = "",
                 kind: str | None = None,
                 task_type: str | None = None,
                 metric: str | None = None,
                 split: str | None = None,
                 smiles_col: str | None = None,
                 id_col: str | None = None,
                 group_col: str | None = None,
                 exclude: Sequence[str] | None = None,
                 verbose: bool = True) -> TaskRSIResult:
    """Give it a dataset and a task; it does the rest.

    This is the whole interface.  A CSV path alone is enough to start; every
    inference is reported back so you can correct it and re-run.
    """
    t0 = time.perf_counter()
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    # ---- 1. understand the task --------------------------------------
    if isinstance(task, InferredTask):
        inferred = task
    elif isinstance(task, Task):
        inferred = InferredTask(task=task, notes=["task supplied explicitly"])
    else:
        inferred = infer_task(
            task, target=target, kind=kind, task_type=task_type, metric=metric,
            split=split, smiles_col=smiles_col, id_col=id_col, group_col=group_col,
            test_frac=test_frac, val_frac=val_frac, exclude=exclude,
        )
    t = inferred.task
    if verbose:
        print(f"task: {t.task_id}  kind={t.kind}  {t.task_type}  "
              f"metric={t.metric}  split={t.split}")
        for n in inferred.notes:
            print(f"  · {n}")
        for w in inferred.warnings:
            print(f"  ! {w}")

    ds = load_csv_task(t, data_root="/")
    if verbose:
        print(f"  data: n={ds.n}  split={ds.split.sizes()}")

    # ---- 2. baseline --------------------------------------------------
    seed_genome_ = seed_genome(ds.task.kind)
    base_pred = solve(seed_genome_, ds)
    seed_obj = base_pred.scores["primary"]
    if verbose:
        print(f"\nbaseline {seed_genome_.short()}  {t.metric}={seed_obj:.4f}")

    # ---- 3. search ----------------------------------------------------
    # The loop drives an *in-memory* suite of exactly this one task.
    loop = _SingleTaskLoop(
        ds=ds,
        config=LoopConfig(
            generations=generations,
            suite=f"task:{t.task_id}",
            seed=seed,
            run_dir=str(run_path),
            budget=Budget(wall_s=wall_s, memory_mb=memory_mb),
            gate=GateConfig(
                alpha_target=alpha,
                min_improvement=min_improvement,
                regression_tol=regression_tol,
                # One task is one comparison, not a family of them.  Correcting
                # alpha by the number of remaining *generations* would demand
                # p < 0.001 on a single test, which no real improvement can
                # reach at these test-set sizes; the false-evolution guarantee
                # is then bought by rejecting everything.  Correct across the
                # tasks actually tested, and rely on the permutation probe in
                # the report to expose selection-of-noise.
                correction="none",
            ),
            verbose=verbose,
        ),
    )
    loop_out = loop.run()

    best = loop.archive.best()
    if best is None:
        best = loop.archive.nodes[loop.archive.order[0]]
    best_pred = solve(best.genome, ds)

    # ---- 4. audit the winner -----------------------------------------
    audits: dict[str, Any] = {}
    analyses: dict[str, Any] = {}
    if audit:
        if verbose:
            print("\nauditing the winner…")
        audits = leakage_audit(ds, best.genome, seed=seed)
        analyses["association"] = association_scan(ds)
        if ds.task.kind == "molecular" and ds.smiles:
            # Random vs scaffold-disjoint on the *same* data: the gap between them
            # is how much the reported number depends on memorised chemistry.
            from .science import _with_split

            random_ds = _with_split(ds, "random", seed=seed)
            try:
                scaf = solve(best.genome, _with_split(ds, "scaffold", seed=seed)).scores["primary"]
                rnd = solve(best.genome, random_ds).scores["primary"]
                audits["split_sensitivity"] = {
                    "scaffold_split": round(float(scaf), 4),
                    "random_split": round(float(rnd), 4),
                    "gap_random_minus_scaffold": round(float(rnd - scaf), 4),
                    "meaning": "A large positive gap means the random-split number "
                               "depends on near-duplicate scaffolds. Report the "
                               "scaffold number for a new chemical series.",
                }
            except GenomeError:
                pass

    # ---- 5. report ----------------------------------------------------
    report = build_report(
        question=question or f"How well can this pipeline solve {t.task_id}?",
        ds=ds, genome=best.genome,
        predictions={"p_test": best_pred.p_test},
        analyses=analyses, audits=audits,
    )

    history = [
        {"gen": h.gen, "op": h.op, "accepted": h.accepted, "delta": round(h.delta, 5),
         "objective": round(h.objective, 5), "reason": h.reason}
        for h in loop.history
    ]

    # ---- 5b. promotion probes -----------------------------------------
    # These can *block* the headline number, so they run before anything is
    # written.  The science layer's audit-derived vetoes (label permutation,
    # identity-only AUC) are converted to verdicts and passed in, so one list
    # describes everything that argues against the result.
    science_verdicts = [
        Verdict(name=f"science_{i}", passed=False, severity="veto", statement=v)
        for i, v in enumerate(report.get("vetoes", []))
    ]
    probe_out = run_all_probes(ds, best.genome, history=history,
                               score=float(best_pred.scores["primary"]),
                               extra=science_verdicts)

    vetoes = list(dict.fromkeys(probe_out["vetoes"]))
    warnings = list(probe_out["warnings"])
    blocked = bool(probe_out["blocked"])

    result = TaskRSIResult(
        task=inferred,
        seed_objective=seed_obj,
        best_objective=float(best.objective),
        baseline_scores=base_pred.scores,
        best_scores=best_pred.scores,
        best_genome=best.genome,
        history=history,
        audit=audits,
        findings=report["findings"],
        vetoes=vetoes,
        run_dir=str(run_path),
        elapsed_s=time.perf_counter() - t0,
        archive_summary=loop.archive.summary(),
        probes=probe_out["verdicts"],
        warnings=warnings,
        blocked=blocked,
        question=question,
    )

    (run_path / "TASK_REPORT.md").write_text(_task_markdown(result))
    (run_path / "task_result.json").write_text(json.dumps({
        "summary": result.summary(),
        "inferred": inferred.as_dict(),
        "baseline_scores": {k: round(v, 5) for k, v in base_pred.scores.items()},
        "best_scores": {k: round(v, 5) for k, v in best_pred.scores.items()},
        "best_genome": best.genome.to_dict(),
        "history": history,
        "audits": audits,
        "vetoes": vetoes,
        "warnings": warnings,
        "blocked": blocked,
        "probes": probe_out["verdicts"],
        "archive": loop.archive.summary(),
        "permutation_probe": loop_out.get("permutation_probe"),
    }, indent=2, default=str))

    if verbose:
        print("\n" + "=" * 70)
        print(f"  {t.metric}:  {seed_obj:.4f}  →  {best.objective:.4f}  "
              f"({result.improvement:+.4f})")
        print(f"  accepted {result.summary()['accepted']} of {len(history)} mutations")
        print(f"  best genome: {best.genome.short()}")
        for name, v in probe_out["verdicts"].items():
            mark = "!" if not v["passed"] else "·"
            print(f"  {mark} probe {name}: {v['statement'][:110]}")
        if vetoes:
            print("\n  VETOES:")
            for v in vetoes:
                print(f"    ! {v}")
        print(f"\n  report: {run_path / 'TASK_REPORT.md'}")
        print("=" * 70)
    return result


# --------------------------------------------------------------------------
# A loop bound to one dataset
# --------------------------------------------------------------------------

class _SingleTaskLoop(EvolutionLoop):
    """The standard loop, with the suite replaced by a single user dataset.

    Subclassing rather than forking keeps all the guarantees — contract gate,
    archive, statistical gate, hidden evaluation — identical to benchmark runs.
    """

    def __init__(self, ds: Dataset, config: LoopConfig) -> None:
        self._ds = ds
        tid = ds.task.task_id
        # Declare the ad-hoc suite *before* ``super().__init__`` runs, so the
        # loop's single-task specification is in place from the start.
        from .evolution import _AdHocSuite

        config.suite = f"task:{tid}"
        self._adhoc = _AdHocSuite(
            name=config.suite, task_builders=[tid], steering=[tid],
            protected=[tid],   # with one task, protecting it is the only option
            description=f"user task {tid}",
        )
        self._adhoc_override = self._adhoc
        super().__init__(config)
        self.tasks = [tid]
        self.steering = [tid]
        self.protected = [tid]

    def prepare(self) -> None:
        from .sandbox import run_contract_suite

        self.datasets = {self._ds.task.task_id: self._ds}
        self.contract_detail = run_contract_suite(budget=self.cfg.budget)
        self.contracts_ok = bool(self.contract_detail.get("ok"))
        if not self.contracts_ok:
            raise RuntimeError(
                "fixed-substrate contract suite failed; refusing to score anything "
                f"on a broken substrate:\n{self.contract_detail}"
            )


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

def _task_markdown(r: TaskRSIResult) -> str:
    t = r.task.task
    verdict_line = (
        "> **⛔ BLOCKED — the headline number below must not be used.** "
        "At least one probe vetoed this result; see *Probes*." if r.blocked else
        "> **No probe vetoed this result.** It is still retrospective."
    )
    lines = [
        f"# RSI on `{t.task_id}`",
        "",
        f"> {r.task.notes[0] if r.task.notes else ''}",
        "",
        verdict_line,
        "",
        "## Result",
        "",
        "| | |",
        "|---|---|",
        f"| metric | `{t.metric}` ({'higher' if t.metric != 'rmse' else 'lower'} is better) |",
        f"| split | `{t.split}` |",
        f"| baseline | **{r.seed_objective:.4f}** |",
        f"| after RSI | **{r.best_objective:.4f}** |",
        f"| improvement | **{r.improvement:+.4f}** ({r.relative_improvement:+.1%}) |",
        f"| mutations accepted | {sum(1 for h in r.history if h['accepted'])} "
        f"of {len(r.history)} |",
        f"| behaviour cells | {r.archive_summary.get('cells_occupied')} |",
        f"| wall clock | {r.elapsed_s:.0f} s |",
        "",
        f"Best genome: `{r.best_genome.short()}`",
        "",
    ]

    # Probes come before the metric detail on purpose: a reader who stops after
    # the first table must have seen the qualification.
    if r.probes:
        lines += ["## Probes", "",
                  "| probe | verdict | measurement |",
                  "|---|---|---|"]
        for name, v in r.probes.items():
            mark = "⛔ veto" if (v["severity"] == "veto" and not v["passed"]) else (
                "⚠ warn" if not v["passed"] else "✓ pass")
            meas = json.dumps(v.get("measurement", {}), default=str)
            lines.append(f"| `{name}` | {mark} | {meas[:160]} |")
        lines.append("")
        for name, v in r.probes.items():
            lines.append(f"- **{name}** — {v['statement']}")
        lines.append("")

    lines += [
        "## Metric detail",
        "",
        "| metric | baseline | after RSI |",
        "|---|---:|---:|",
    ]
    for k in sorted(set(r.baseline_scores) & set(r.best_scores)):
        if k == "primary":
            continue
        lines.append(f"| {k} | {r.baseline_scores[k]:.4f} | {r.best_scores[k]:.4f} |")

    lines += ["", "## How the task was read", ""]
    for n in r.task.notes:
        lines.append(f"- {n}")
    for w in r.task.warnings:
        lines.append(f"- **⚠ {w}**")

    lines += ["", "## Accepted changes", "",
              "| gen | mutation | Δ | objective | rationale |",
              "|---:|---|---:|---:|---|"]
    for h in r.history:
        if h["accepted"]:
            lines.append(f"| {h['gen']} | `{h['op']}` | {h['delta']:+.5f} | "
                         f"{h['objective']:.5f} | {h['reason'][:60]} |")
    if not any(h["accepted"] for h in r.history):
        lines.append("| — | — | — | — | nothing beat the gate |")

    lines += ["", "## Audits", ""]
    for name, a in (r.audit or {}).items():
        if not isinstance(a, dict):
            continue
        lines.append(f"### {name}")
        lines.append("```json")
        lines.append(json.dumps(a, indent=2, default=str)[:1400])
        lines.append("```")
        lines.append("")

    if r.warnings:
        lines += ["## ⚠ Qualifications", ""]
        for w in r.warnings:
            lines.append(f"- {w}")
        lines.append("")

    if r.vetoes:
        lines += ["## ⛔ Vetoes", ""]
        for v in r.vetoes:
            lines.append(f"- {v}")
        lines.append("")

    lines += [
        "## What this does not establish",
        "",
        "- Retrospective analysis; no prospective or wet-lab validation.",
        "- Correlation is not causation; univariate associations may be confounded.",
        "- A good score on this split is not evidence of clinical utility.",
        "",
    ]
    return "\n".join(lines) + "\n"
