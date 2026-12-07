"""The recursive self-improvement loop.

Structure of one generation
---------------------------
::

    parent  ──propose──▶  candidate ──execute (sandboxed, budgeted)──▶ predictions
                            │                                          │
                            │                                          ▼
                            │                                   steering score
                            ▼                                          │
                     contract suite ────────────────┬─────────────────▶│
                                                    ▼                  ▼
                                                 GATE (4 checks) ──▶ accept / reject
                                                    │                  │
                                                    └──▶ archive ──────┘ (lineage + cell)

Guarantees the loop maintains
-----------------------------
* The incumbent is monotone: an accepted genome's *steering* objective never
  decreases (the gate requires a positive, significant delta).
* Every node, accepted or not, is retained with its evidence, so the report can
  distinguish "the loop improved" from "the loop selected noise".
* The hidden split is evaluated only when a node is accepted and only for
  reporting, so gate-time selection cannot see it.
* Error nodes are kept as *negative knowledge*: the proposer reads the last few
  errors and suppresses the operators that produced them.
"""

from __future__ import annotations

import json
import math
import random
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .archive import Archive, Node
from .benchmarks import (SUITES, TASK_KIND, TaskResult, aggregate_scores,
                         build_dataset, suite_summary)
from .genome import (MODEL_PARAM_GRID, FeatureSpec, Genome, clone,
                     diff as genome_diff, seed_genome)
from .mutation import Feedback, Mutation, ProposerPolicy
from .sandbox import Budget, run_contract_suite
from .solver import GenomeError, Prediction, solve
from .verifier import GateConfig, decide


@dataclass
class LoopConfig:
    generations: int = 20
    suite: str = "admet_core"
    kind: str | None = None
    seed: int = 0
    budget: Budget = field(default_factory=lambda: Budget(wall_s=90.0, memory_mb=4096))
    gate: GateConfig = field(default_factory=GateConfig)
    proposer: ProposerPolicy = field(default_factory=ProposerPolicy)
    run_dir: str = "runs/default"
    contract_every: int = 10
    screen: bool = True
    verbose: bool = True
    max_errors: int = 6
    record_hidden: bool = True
    eval_all_tasks_with_predictions: bool = True


class _AdHocSuite:
    """A suite defined at call time (a single user dataset).

    Implements the same surface as :class:`SuiteSpec` so every downstream
    guarantee — steering split, protected tasks, weights — behaves identically.
    """

    def __init__(self, name: str, task_builders: list[str],
                 steering: list[str] | None = None,
                 protected: list[str] | None = None,
                 description: str = "", weights: dict[str, float] | None = None
                 ) -> None:
        self.name = name
        self.task_builders = list(task_builders)
        self._steering = list(steering or [])
        self.protected = list(protected or [])
        self.description = description
        self.weights = dict(weights or {})

    def steering_tasks(self) -> list[str]:
        if self._steering:
            return list(self._steering)
        return [t for t in self.task_builders if t not in self.protected]


@dataclass
class GenerationRecord:
    gen: int
    parent: str
    child: str
    op: str
    accepted: bool
    reason: str
    objective: float
    incumbent: float
    wall_s: float
    delta: float = 0.0
    genome_short: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {k: (round(v, 5) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


class EvolutionLoop:
    def __init__(self, config: LoopConfig, *, llm: Any | None = None) -> None:
        self.cfg = config
        self.rng = random.Random(config.seed)
        self.run_dir = Path(config.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.archive = Archive(self.run_dir / "archive")
        self.llm = llm
        # A suite may be a registered name (benchmarks) or supplied directly by a
        # caller with one ad-hoc task (see ``rsi_bio.core.task_rsi``).
        self.spec = getattr(self, "_adhoc_override", None) or SUITES.get(
            config.suite
        ) or _AdHocSuite(name=config.suite, task_builders=[])
        self.tasks = list(self.spec.task_builders)
        self.steering = self.spec.steering_tasks()
        self.protected = [t for t in self.spec.protected if t in self.tasks]
        self.datasets = {}
        self._pred_cache: dict[str, dict[str, np.ndarray]] = {}
        self.history: list[GenerationRecord] = []
        self.contracts_ok = True
        self.contract_detail: dict[str, Any] = {}
        self.errors_since_last_accept = 0
        self.stagnant_rounds = 0
        self.best_objective = -math.inf
        self.incumbent_id: str | None = None
        self.suppressed_ops: list[str] = []
        self.t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def prepare(self) -> None:
        missing = []
        for t in self.tasks:
            try:
                self.datasets[t] = build_dataset(t)
            except Exception as exc:  # noqa: BLE001
                missing.append((t, str(exc)[:120]))
        if missing:
            for t, e in missing:
                self._log(f"  ! task {t} unavailable: {e}")
        self.tasks = [t for t in self.tasks if t in self.datasets]
        self.steering = [t for t in self.spec.steering_tasks() if t in self.datasets] \
            or self.tasks
        if not self.tasks:
            raise RuntimeError("no tasks could be loaded for this suite")

        # Contract gate once at the start; a broken substrate invalidates
        # every subsequent measurement, so we refuse rather than report.
        if self.cfg.gate.require_contracts:
            self.contract_detail = run_contract_suite(budget=self.cfg.budget)
            self.contracts_ok = bool(self.contract_detail.get("ok"))
            self._log(f"contracts: {'PASS' if self.contracts_ok else 'FAIL'} "
                      f"({len(self.contract_detail.get('results', {}))} checks)")
            if not self.contracts_ok:
                raise RuntimeError(
                    "fixed-substrate contract suite failed; refusing to run an "
                    f"evaluation on a broken substrate:\n{self.contract_detail}"
                )

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    def evaluate(self, genome: Genome, tasks: Sequence[str] | None = None,
                 *, keep_predictions: bool = False) -> dict[str, Any]:
        tasks = list(tasks or self.tasks)
        per: dict[str, TaskResult] = {}
        preds: dict[str, dict[str, np.ndarray]] = {}
        runtime = 0.0
        for t in tasks:
            ds = self.datasets[t]
            t0 = time.perf_counter()
            try:
                pred = solve(genome, ds, time_limit_s=self.cfg.budget.wall_s)
                per[t] = TaskResult(t, pred.scores, ok=True,
                                    runtime_s=time.perf_counter() - t0,
                                    meta={"metric": ds.task.metric})
                if keep_predictions:
                    preds[t] = {"y": pred.y_test, "p_cand": pred.p_test}
            except GenomeError as exc:
                per[t] = TaskResult(t, {}, ok=False, error=str(exc)[:200],
                                    runtime_s=time.perf_counter() - t0,
                                    meta={"metric": ds.task.metric})
            except Exception as exc:  # noqa: BLE001
                per[t] = TaskResult(t, {}, ok=False,
                                    error=f"{type(exc).__name__}: {exc}"[:200],
                                    runtime_s=time.perf_counter() - t0,
                                    meta={"metric": ds.task.metric})
            runtime += time.perf_counter() - t0
        ok_results = {k: v for k, v in per.items() if v.ok}
        objective = aggregate_scores(ok_results.values(), self.spec.weights)
        return {
            "objective": objective,
            "per_task": {k: v.primary for k, v in per.items()},
            "results": per,
            "predictions": preds,
            "errors": sum(1 for v in per.values() if not v.ok),
            "runtime_s": runtime,
        }

    def _feedback(self, genome: Genome, ev: dict[str, Any], gen: int) -> Feedback:
        ds0 = self.datasets[self.steering[0]]
        scores = ev["per_task"]
        err = None
        for r in ev["results"].values():
            if not r.ok:
                err = r.error
                break
        return Feedback(
            objective=ev["objective"],
            tasks=scores,
            per_task=dict(scores),
            model=genome.model,
            n_features=int(ds0.feature_frame().shape[1]),
            imbalanced=bool(ds0.meta().get("imbalanced")),
            calibration_error=None,
            leaky=self._looks_leaky(genome),
            generation=gen,
            stagnant_rounds=self.stagnant_rounds,
            runtime_s=ev["runtime_s"],
            error=err,
        )

    @staticmethod
    def _looks_leaky(g: Genome) -> bool:
        blocks = {f.block for f in g.features}
        return "scaffold" in blocks or "external" in blocks

    # ------------------------------------------------------------------
    # the loop
    # ------------------------------------------------------------------
    def _screen(self, kind: str, top_k: int = 6) -> list[tuple[str, float, Genome]]:
        """Systematically sweep single-axis variants of the seed.

        Why this exists
        ---------------
        Random mutation is a *weak* search. On BBBP the gap from the baseline to a
        forest is 0.06 AUC, and the probability that uniform operator sampling hits
        `swap_model → random_forest` in 25 generations is well under 50%. A human
        does not work that way either: they try the obvious axes first, then refine.

        So the loop opens with a cheap, exhaustive screening pass over the axes a
        domain expert would consider — hypothesis class, fingerprint radius, and
        the complementary feature blocks — and uses the *result* to seed the
        archive. It is not an extra evaluation budget: the screens are recorded as
        ordinary archive nodes, so the gate and the lineage see them.

        Screening uses the same steering split as everything else, so it cannot
        leak the hidden evaluation.
        """
        seed = seed_genome(kind, name="seed")
        candidates: list[tuple[str, Genome]] = []

        models = ["random_forest", "extra_trees", "hist_gradient_boosting",
                  "gradient_boosting", "knn_tanimoto", "mlp", "logreg"]
        for m in models:
            if m == seed.model:
                continue
            # Trees do not need scaling; distance-based models do not need it scaled
            # away either. Match each family's conventional preprocessing so the
            # screen tests the *hypothesis class*, not a preprocessing artefact.
            scaler = "standard" if m in ("logreg", "mlp") else "none"
            candidates.append((f"screen:model={m}", clone(
                seed, name=f"screen_{m}", model=m, scaler=scaler,
                ensemble_members=(),
                model_params=dict((MODEL_PARAM_GRID.get(m) or [{}])[0]),
            )))

        if kind == "molecular":
            for radius, bits in ((2, 4096), (3, 2048)):
                feats = tuple(
                    FeatureSpec(f.block, {"radius": radius, "n_bits": bits})
                    if f.block == "morgan" else f for f in seed.features
                )
                candidates.append((f"screen:morgan_r{radius}_{bits}",
                                   clone(seed, name=f"screen_mr{radius}", features=feats)))
            for extra in (FeatureSpec("atom_pair", {"radius": 2, "n_bits": 1024}),
                          FeatureSpec("charges", {"bins": 12})):
                candidates.append((f"screen:+{extra.block}", clone(
                    seed, name=f"screen_{extra.block}", features=seed.features + (extra,)))
                )
        elif kind in ("protein", "peptide"):
            for extra in (FeatureSpec("physchem_window", {"n_windows": 24}),
                          FeatureSpec("kmer", {"k": 2, "n_bits": 1024}),
                          FeatureSpec("kmer", {"k": 4, "n_bits": 2048})):
                candidates.append((f"screen:+{extra.block}", clone(
                    seed, name=f"screen_{extra.block}", features=seed.features + (extra,)))
                )

        scored: list[tuple[str, float, Genome]] = []
        for label, g in candidates:
            if g.fingerprint() in {n.genome.fingerprint() for n in self.archive.nodes.values()}:
                continue
            ev = self.evaluate(g, self.steering)
            if ev["errors"] == len(self.steering):
                continue
            self.archive.add(Node(
                node_id=self.archive.next_id(), genome=g,
                parent_id=self.incumbent_id, generation=0, status="screened",
                reason=label, scores=ev["per_task"], per_task=ev["per_task"],
                objective=ev["objective"], descript=g.descriptors(),
                mutation={"op": "screen", "rationale": label, "payload": {}},
                cost={"wall_s": ev["runtime_s"]},
            ))
            scored.append((label, ev["objective"], g))

        scored.sort(key=lambda t: -t[1])
        if scored and self.cfg.verbose:
            self._log(f"  screening {len(scored)} single-axis variants "
                      f"(no gate; ranking only):")
            for label, obj, _ in scored[:3]:
                self._log(f"    {label:28s} {obj:.5f}")
        return scored[:top_k]

    def run(self) -> dict[str, Any]:
        self.prepare()
        # Prefer the dataset's own declared kind: a lookup table keyed by task id
        # only knows the shipped benchmarks, and a user task would silently fall
        # back to "tabular" — which has no molecule blocks, so every candidate
        # would fail to featurise.
        kind = self.cfg.kind or getattr(
            self.datasets.get(self.steering[0]), "task", None
        ).kind or TASK_KIND.get(self.steering[0], "tabular")
        seed = seed_genome(kind, name="seed")
        self._log("=" * 78)
        self._log(f"RSI-Bio run  suite={self.cfg.suite}  generations={self.cfg.generations}")
        self._log(f"  tasks={self.tasks}")
        self._log(f"  steering={self.steering}  protected={self.protected}")
        self._log(f"  llm={getattr(self.llm, 'name', 'none')}  archive={self.run_dir}")
        self._log("=" * 78)

        # --- seed -------------------------------------------------------
        seed_ev = self.evaluate(seed, self.steering, keep_predictions=True)
        seed_node = self.archive.add(Node(
            node_id=self.archive.next_id(), genome=seed, generation=0,
            status="accepted", reason="seed",
            scores=seed_ev["per_task"], per_task=seed_ev["per_task"],
            objective=seed_ev["objective"],
            descript=seed.descriptors(),
            cost={"wall_s": seed_ev["runtime_s"]},
            mutation={"op": "seed", "rationale": "domain-informed starting point"},
        ))
        self.incumbent_id = seed_node.node_id
        self.best_objective = seed_node.objective
        self._cache_predictions(seed_node.node_id, seed_ev["predictions"])
        self._log(f"\n[gen 0] seed {seed.short()} objective={seed_node.objective:.5f}")
        for t, v in sorted(seed_ev["per_task"].items()):
            self._log(f"          {t:22s} {v:.5f}")

        # Opening screening pass: cheap, exhaustive, un-gated. It seeds the archive
        # with the axes an expert would try first, so mutation search starts from a
        # sensible frontier instead of hoping to stumble onto one.
        if self.cfg.screen:
            screened = self._screen(kind)
            # Anything already better than the incumbent becomes the incumbent so
            # the first generation climbs from a real platform.
            for label, obj, g in screened:
                if obj > self.best_objective + 1e-9:
                    self.best_objective = obj
                    self.incumbent_id = max(
                        (n for n in self.archive.nodes.values()
                         if n.genome.fingerprint() == g.fingerprint()),
                        key=lambda n: n.objective,
                    ).node_id
                    self._log(f"  incumbent -> {label} ({obj:.5f})")
                    break
            if self.incumbent_id:
                inc = self.archive.nodes[self.incumbent_id]
                inc_ev = self.evaluate(inc.genome, self.steering, keep_predictions=True)
                self._cache_predictions(inc.node_id, inc_ev["predictions"])

        # --- generations ------------------------------------------------
        for gen in range(1, self.cfg.generations + 1):
            rec = self._one_generation(gen, kind)
            self.history.append(rec)
            status = "ACCEPT" if rec.accepted else "reject "
            self._log(f"[gen {gen:3d}] {status} {rec.op:16s} {rec.genome_short:42s} "
                      f"obj={rec.objective:.5f} ({rec.delta:+.5f})  {rec.reason[:60]}")
            self._write_state()

            if self.cfg.contract_every and gen % self.cfg.contract_every == 0:
                check = run_contract_suite(budget=self.cfg.budget)
                if not check.get("ok"):
                    self.contracts_ok = False
                    self._log("  !! contract suite regressed mid-run; halting")
                    break

        summary = self._final_report()
        self._log("\n" + "=" * 78)
        self._log("SUMMARY")
        for k, v in summary["summary"].items():
            self._log(f"  {k:22s} {v}")
        self._log("=" * 78)
        return summary

    def _one_generation(self, gen: int, kind: str) -> GenerationRecord:
        t0 = time.perf_counter()
        parent = self.archive.sample_parent(
            self.rng, explore=self.cfg.proposer.exploration,
            avoid=[self.incumbent_id] if self.rng.random() < 0.4 and self.incumbent_id else [],
        )
        incumbent = self.archive.nodes[self.incumbent_id] if self.incumbent_id else parent
        fb = self._feedback(parent.genome, self._ev_from_node(parent), gen)

        mutation = self.cfg.proposer.propose(
            parent.genome, kind, fb, self.rng,
            avoid_ops=tuple(self.suppressed_ops[-2:]),
        )
        child = mutation.child
        if child.fingerprint() in {n.genome.fingerprint() for n in self.archive.nodes.values()}:
            child = Genome.from_dict({**child.to_dict(),
                                      "seed": child.seed + gen + 1,
                                      "name": child.name + f"_{gen}"})
            mutation = Mutation(mutation.op, mutation.rationale + " (reseeded)", child,
                                mutation.payload)

        node = self.archive.add(Node(
            node_id=self.archive.next_id(), genome=child,
            parent_id=parent.node_id, generation=gen,
            mutation={"op": mutation.op, "rationale": mutation.rationale,
                      "payload": mutation.payload},
            descript=child.descriptors(),
            status="candidate",
        ))

        ev = self.evaluate(child, self.steering,
                           keep_predictions=self.cfg.eval_all_tasks_with_predictions)
        node = self.archive.update(node.node_id, scores=ev["per_task"],
                                   per_task=ev["per_task"],
                                   objective=ev["objective"])

        if ev["errors"] == len(self.steering):
            self.archive.update(node.node_id, status="error",
                                reason="all tasks failed: " +
                                       next(r.error or "" for r in ev["results"].values()))
            self.errors_since_last_accept += 1
            self.suppressed_ops.append(mutation.op)
            return GenerationRecord(gen, parent.node_id, node.node_id, mutation.op,
                                    False, "error: " + (next(
                                        r.error or "" for r in ev["results"].values()) or "")[:70],
                                    ev["objective"], incumbent.objective,
                                    time.perf_counter() - t0,
                                    ev["objective"] - incumbent.objective, child.short())

        # ---- gate ------------------------------------------------------
        tests_remaining = max(1, self.cfg.generations - gen)
        preds = None
        if self.cfg.eval_all_tasks_with_predictions and self.incumbent_id:
            preds = self._paired_predictions(self.incumbent_id, ev["predictions"])
        # The gate compares *steering* scores only.
        inc_scores = {t: incumbent.scores.get(t, float("nan"))
                      for t in self.steering if t in incumbent.scores}
        cand_scores = {t: ev["per_task"].get(t, float("nan")) for t in self.steering}
        task_type = "classification" if any(
            self.datasets[t].is_classification for t in self.steering) else "regression"

        decision = decide(
            task_type=task_type,
            primary_metric=self.datasets[self.steering[0]].task.metric,
            incumbent=inc_scores, candidate=cand_scores,
            protected=self.protected, config=self.cfg.gate,
            tests_remaining=tests_remaining,
            contracts_ok=self.contracts_ok,
            predictions=preds, seed=self.cfg.seed + gen,
        )

        status = "accepted" if decision.accepted else "rejected"
        self.archive.update(node.node_id, status=status, reason=decision.reason)

        if decision.accepted:
            self.incumbent_id = node.node_id
            self.best_objective = max(self.best_objective, node.objective)
            self.stagnant_rounds = 0
            self.errors_since_last_accept = 0
            self.suppressed_ops.clear()
            self._cache_predictions(node.node_id, ev["predictions"])
            if self.cfg.record_hidden:
                hidden = self.evaluate(child, self.tasks)
                self.archive.update(node.node_id, hidden_scores=hidden["per_task"])
        else:
            self.stagnant_rounds += 1
            if decision.reason.startswith("error"):
                self.errors_since_last_accept += 1

        return GenerationRecord(
            gen, parent.node_id, node.node_id, mutation.op, decision.accepted,
            decision.reason, ev["objective"], incumbent.objective,
            time.perf_counter() - t0, decision.delta, child.short(),
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _ev_from_node(n: Node) -> dict[str, Any]:
        return {"objective": n.objective, "per_task": n.per_task,
                "results": {}, "predictions": {}, "errors": 0,
                "runtime_s": n.cost.get("wall_s", 0.0)}

    def _cache_predictions(self, node_id: str, preds: dict[str, dict[str, np.ndarray]]) -> None:
        self._pred_cache[node_id] = preds

    def _paired_predictions(self, incumbent_id: str,
                            cand_preds: dict[str, dict[str, np.ndarray]]
                            ) -> dict[str, dict[str, np.ndarray]] | None:
        inc = self._pred_cache.get(incumbent_id)
        if not inc:
            return None
        out: dict[str, dict[str, np.ndarray]] = {}
        for t, cp in cand_preds.items():
            ip = inc.get(t)
            if ip is None or len(ip["p_cand"]) != len(cp["p_cand"]):
                continue
            out[t] = {"y": cp["y"], "p_cand": cp["p_cand"], "p_inc": ip["p_cand"]}
        return out or None

    def _write_state(self) -> None:
        state = {
            "suite": self.cfg.suite,
            "generation": len(self.history),
            "incumbent": self.incumbent_id,
            "best_objective": round(self.best_objective, 6),
            "stagnant_rounds": self.stagnant_rounds,
            "contracts_ok": self.contracts_ok,
            "elapsed_s": round(time.perf_counter() - self.t0, 1),
            "history": [r.as_dict() for r in self.history],
        }
        (self.run_dir / "state.json").write_text(json.dumps(state, indent=2))
        if self.history:
            with (self.run_dir / "history.jsonl").open("a") as fh:
                fh.write(json.dumps(self.history[-1].as_dict()) + "\n")

    def _final_report(self) -> dict[str, Any]:
        best = self.archive.best()
        hidden = {}
        if best is not None and self.cfg.record_hidden:
            hidden = best.hidden_scores or {}
        accepted = self.archive.accepted()
        gains = [r.delta for r in self.history if r.accepted]
        false_accept_probe = self._permutation_probe()
        payload = {
            "config": {
                "suite": self.cfg.suite, "generations": self.cfg.generations,
                "seed": self.cfg.seed, "gate": self.cfg.gate.__dict__,
                "budget": self.cfg.budget.__dict__,
                "llm": getattr(self.llm, "name", "none"),
            },
            "summary": self.archive.summary(),
            "steering_objective": round(best.objective, 5) if best else None,
            "hidden_objective": round(aggregate_scores(
                [TaskResult(k, {"primary": v}, meta={"metric": self.datasets[k].task.metric})
                 for k, v in hidden.items()]
            ), 5) if hidden else None,
            "hidden_per_task": {k: round(v, 5) for k, v in hidden.items()},
            "accepted_gains": [round(g, 5) for g in gains],
            "accepted_count": len(accepted),
            "permutation_probe": false_accept_probe,
            "elapsed_s": round(time.perf_counter() - self.t0, 1),
        }
        self.archive.write_report(self.run_dir / "report.json", payload)
        (self.run_dir / "REPORT.md").write_text(self._markdown_report(payload))
        return payload

    def _permutation_probe(self) -> dict[str, Any]:
        """Did the gate accept changes it should not have?

        The archive contains every candidate, accepted or not.  Under a true null
        (no real improvement), the fraction of accepted nodes is an empirical
        false-acceptance estimate.  We report it alongside the headline gain so a
        reader can judge whether the loop improved or merely selected noise — the
        2026 literature's central methodological demand.
        """
        ev = self.archive.evaluated()
        if not ev:
            return {"n": 0}
        acc = sum(1 for n in ev if n.status == "accepted")
        gated = [n for n in ev if n.status in ("accepted", "rejected")]
        deltas = [n.objective - self.archive.nodes[n.parent_id].objective
                  for n in gated if n.parent_id and n.parent_id in self.archive.nodes]
        deltas = [d for d in deltas if math.isfinite(d)]
        arr = np.array(deltas) if deltas else np.array([0.0])
        return {
            "n_evaluated": len(gated), "n_screened": len(ev) - len(gated),
            "n_accepted": acc,
            "acceptance_rate": round(acc / max(1, len(gated)), 4),
            "mean_candidate_delta": round(float(arr.mean()), 5),
            "median_candidate_delta": round(float(np.median(arr)), 5),
            "frac_positive": round(float(np.mean(arr > 0)), 4),
            "note": "under a true null, frac_positive should be ~0.5",
        }

    def _markdown_report(self, p: dict[str, Any]) -> str:
        s = p["summary"]
        lines = [
            f"# RSI-Bio run report — `{self.cfg.suite}`",
            "",
            f"* generations: **{self.cfg.generations}**  ",
            f"* archive nodes: **{s['nodes']}** (accepted {s['accepted']}, "
            f"rejected {s['rejected']}, errors {s['errors']})  ",
            f"* behaviour cells occupied: **{s['cells_occupied']}**  "
            f"(diversity of the search)",
            f"* seed objective: **{s['seed_objective']}** → best: **{s['best_objective']}** "
            f"(Δ {s['improvement']})",
            f"* steering → hidden generalisation: **{p['steering_objective']}** → "
            f"**{p['hidden_objective']}**",
            f"* wall clock: {p['elapsed_s']} s, LLM calls: {s['total_llm_calls']}",
            "",
            "## Did the loop improve, or select noise?",
            "",
            "```json",
            json.dumps(p["permutation_probe"], indent=2),
            "```",
            "",
            "## Accepted lineage",
            "",
            "| gen | node | objective | Δ | mutation | diff |",
            "|----:|------|----------:|--:|----------|------|",
        ]
        best = self.archive.best()
        if best:
            for n in self.archive.lineage(best.node_id):
                par = self.archive.nodes.get(n.parent_id) if n.parent_id else None
                d = genome_diff(par.genome, n.genome).replace("\n", "<br>") if par else "—"
                lines.append(f"| {n.generation} | {n.node_id} | {n.objective:.5f} | "
                             f"{n.objective - (par.objective if par else n.objective):+.5f} | "
                             f"`{n.mutation.get('op','')}` | {d[:120]} |")
        lines += ["", "## Elite frontier (one per behaviour cell)", "",
                  "| objective | genome | cell |", "|----------:|--------|------|"]
        for k, v in sorted(self.archive.elites().items(), key=lambda kv: -kv[1].objective)[:12]:
            lines.append(f"| {v.objective:.5f} | `{v.genome.short()}` | `{k}` |")
        lines += ["", "## All generations", "",
                  "| gen | op | accepted | Δ | objective | reason |",
                  "|----:|----|:--------:|--:|----------:|--------|"]
        for r in self.history:
            lines.append(f"| {r.gen} | `{r.op}` | {'✓' if r.accepted else '✗'} | "
                         f"{r.delta:+.5f} | {r.objective:.5f} | {r.reason[:70]} |")
        return "\n".join(lines) + "\n"

    def _log(self, msg: str) -> None:
        if self.cfg.verbose:
            print(msg)
        with (self.run_dir / "run.log").open("a") as fh:
            fh.write(msg + "\n")
