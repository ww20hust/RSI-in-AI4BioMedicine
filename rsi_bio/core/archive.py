"""The archive: an append-only lineage DAG with behaviour-space elites.

This is the component most directly responsible for *open-ended* improvement,
and it is where most naive implementations lose their gains.

What the archive stores
-----------------------
Every evaluated genome becomes a :class:`Node` with

* its genome (full, so it can be re-executed),
* the eval vector (per-task scores, steering and hidden separately),
* behaviour descriptors (which drive the MAP-Elites grid),
* cost (wall-clock and LLM calls),
* its parent, its mutation, and its acceptance decision *with the evidence*.

Why MAP-Elites rather than "keep the best"
------------------------------------------
Pure hill-climbing on a single scalar collapses: once one pipeline wins, every
mutation is a small perturbation of it, and the search stops exploring the
feature/model combinations that would have compounded.  Elitism *per behaviour
cell* keeps a diverse frontier (a sparse linear model, a scaffold-aware
ensemble, a model with heavy calibration) and samples parents across it.  Both
DGM and ADAS report this as central; the 2026 negative result — self-modifying
editors are often no better than their seed — makes diversity the cheapest
defence against a deceptive regress.

Why lineages, not just nodes
----------------------------
An accepted node's *own* score is a biased estimate of its quality as a parent,
because it was selected partly on noise.  ``descendant_quality`` implements the
Huxley-Gödel Machine idea (Wang et al. 2025): a parent's value is estimated from
its *surviving descendants*, which is a much better proxy for "is this genome
worth building on".

Persistence
-----------
The archive is a single JSONL file plus one JSON per genome, so a run can be
inspected, diffed, resumed, and published as an artefact.  No database.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .genome import Genome, diff as genome_diff


@dataclass
class Node:
    node_id: str
    genome: Genome
    parent_id: str | None = None
    generation: int = 0
    mutation: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)      # steering suite
    hidden_scores: dict[str, float] = field(default_factory=dict)
    per_task: dict[str, float] = field(default_factory=dict)
    objective: float = 0.0
    status: str = "candidate"        # candidate | accepted | rejected | error
    reason: str = ""
    descript: dict[str, float] = field(default_factory=dict)
    cost: dict[str, float] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                  time.gmtime()))
    notes: str = ""

    @property
    def cell_key(self) -> str:
        return "|".join(f"{k}={int(round(v))}" for k, v in sorted(self.descript.items()))

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["genome"] = self.genome.to_dict()
        d["diff"] = None  # filled by the archive when read with history
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Node":
        known = set(cls.__dataclass_fields__)
        kw = {k: v for k, v in d.items() if k in known}
        kw["genome"] = Genome.from_dict(d["genome"])
        return cls(**kw)


class Archive:
    """MAP-Elites grid + full lineage DAG."""

    def __init__(self, root: str | Path = "runs/archive", *, persist: bool = True) -> None:
        self.root = Path(root)
        self.persist = persist
        self.nodes: dict[str, Node] = {}
        self.children: dict[str, list[str]] = {}
        self.order: list[str] = []
        if persist:
            (self.root / "genomes").mkdir(parents=True, exist_ok=True)
        self.log_path = self.root / "nodes.jsonl"

    # ---------------- writing ----------------

    def next_id(self) -> str:
        return f"n{len(self.order):05d}"

    def add(self, node: Node) -> Node:
        if node.node_id in self.nodes:
            raise KeyError(f"duplicate node id {node.node_id}")
        self.nodes[node.node_id] = node
        self.order.append(node.node_id)
        if node.parent_id:
            self.children.setdefault(node.parent_id, []).append(node.node_id)
        if self.persist:
            gp = self.root / "genomes" / f"{node.node_id}.json"
            gp.write_text(json.dumps(node.genome.to_dict(), indent=2))
            with self.log_path.open("a") as fh:
                fh.write(json.dumps(node.as_dict()) + "\n")
        return node

    def update(self, node_id: str, **changes: Any) -> Node:
        node = self.nodes[node_id]
        for k, v in changes.items():
            setattr(node, k, v)
        if self.persist:
            # Rewrite the snapshot atomically; the JSONL keeps the history.
            snap = self.root / "snapshots"
            snap.mkdir(exist_ok=True)
            (snap / f"{node_id}.json").write_text(json.dumps(node.as_dict()))
            with self.log_path.open("a") as fh:
                fh.write(json.dumps({"event": "update", **node.as_dict()}) + "\n")
        return node

    # ---------------- reading ----------------

    def accepted(self) -> list[Node]:
        return [self.nodes[i] for i in self.order if self.nodes[i].status == "accepted"]

    def platforms(self) -> list[Node]:
        """Accepted *or* screened nodes — the set a genome can be reported from."""
        return [self.nodes[i] for i in self.order
                if self.nodes[i].status in ("accepted", "screened")]

    def evaluated(self) -> list[Node]:
        # ``screened`` nodes come from the opening exhaustive sweep: they were
        # executed and scored exactly like a mutation, they simply were not put
        # through the gate (there is no parent to compare against for a sweep).
        # They must count for the frontier and for parent sampling, or the loop
        # would ignore the best platform it has found.
        return [self.nodes[i] for i in self.order
                if self.nodes[i].status in ("accepted", "rejected", "screened")]

    def best(self) -> Node | None:
        acc = [n for n in self.platforms() if math.isfinite(n.objective)]
        return max(acc, key=lambda n: n.objective) if acc else None

    def elites(self) -> dict[str, Node]:
        """One elite per behaviour cell — the MAP-Elites grid."""
        grid: dict[str, Node] = {}
        for n in self.evaluated():
            if not math.isfinite(n.objective):
                continue
            cur = grid.get(n.cell_key)
            if cur is None or n.objective > cur.objective:
                grid[n.cell_key] = n
        return grid

    def lineage(self, node_id: str) -> list[Node]:
        chain: list[Node] = []
        cur = self.nodes.get(node_id)
        while cur is not None:
            chain.append(cur)
            cur = self.nodes.get(cur.parent_id) if cur.parent_id else None
        return list(reversed(chain))

    def descendants(self, node_id: str) -> list[Node]:
        out: list[Node] = []
        stack = list(self.children.get(node_id, []))
        while stack:
            cid = stack.pop()
            out.append(self.nodes[cid])
            stack.extend(self.children.get(cid, []))
        return out

    def descendant_quality(self, node_id: str, quantile: float = 0.75) -> float:
        """Estimate a genome's quality as a *parent* (Huxley-GM style).

        Returns the ``quantile`` of its surviving descendants' objectives, or
        its own objective when it has no evaluated descendants.  Using a
        high quantile rather than the mean rewards lineages that occasionally
        produce breakthrough children, which is what compounds.
        """
        node = self.nodes[node_id]
        vals = [d.objective for d in self.descendants(node_id)
                if d.status in ("accepted", "rejected") and math.isfinite(d.objective)]
        if not vals:
            return node.objective
        vals.sort()
        k = min(len(vals) - 1, max(0, int(round(quantile * (len(vals) - 1)))))
        return float(vals[k])

    # ---------------- parent sampling ----------------

    def sample_parent(self, rng, *, temperature: float = 1.0,
                      explore: float = 0.25,
                      avoid: Iterable[str] = ()) -> Node:
        """Thompson-ish sampling over elites, with an exploration floor.

        ``explore`` is the probability of picking a *cell* uniformly rather than
        by quality, which keeps the search from freezing on whichever cell got
        lucky early.
        """
        avoid_set = set(avoid)
        grid = {k: v for k, v in self.elites().items() if v.node_id not in avoid_set}
        if not grid:
            cands = [n for n in self.evaluated() if n.node_id not in avoid_set]
            if not cands:
                cands = self.accepted() or list(self.nodes.values())
            if not cands:
                raise RuntimeError("archive is empty: add a seed node first")
            return cands[rng.randrange(len(cands))]

        cells = list(grid.values())
        if rng.random() < explore:
            return cells[rng.randrange(len(cells))]

        # Softmax over descendant quality, restricted to elites.
        q = [self.descendant_quality(n.node_id) for n in cells]
        lo = min(q)
        w = [math.exp((v - lo) / max(1e-6, temperature)) for v in q]
        total = sum(w)
        r = rng.random() * total
        acc = 0.0
        for n, wi in zip(cells, w):
            acc += wi
            if acc >= r:
                return n
        return cells[-1]

    # ---------------- reporting ----------------

    def summary(self) -> dict[str, Any]:
        acc = self.accepted()
        ev = self.evaluated()
        grid = self.elites()
        best = self.best()
        first = self.nodes[self.order[0]] if self.order else None
        return {
            "nodes": len(self.nodes),
            "accepted": len(acc),
            "rejected": len(ev) - len(acc),
            "errors": sum(1 for n in self.nodes.values() if n.status == "error"),
            "cells_occupied": len(grid),
            "best_objective": round(best.objective, 5) if best else None,
            "best_node": best.node_id if best else None,
            "seed_objective": round(first.objective, 5) if first else None,
            "improvement": round(best.objective - first.objective, 5)
            if (best and first) else None,
            "total_wall_s": round(sum(n.cost.get("wall_s", 0.0)
                                      for n in self.nodes.values()), 1),
            "total_llm_calls": int(sum(n.cost.get("llm_calls", 0)
                                       for n in self.nodes.values())),
        }

    def top(self, k: int = 5) -> list[dict[str, Any]]:
        acc = sorted(self.accepted(), key=lambda n: -n.objective)[:k]
        return [{
            "node": n.node_id, "gen": n.generation, "objective": round(n.objective, 5),
            "genome": n.genome.short(), "cell": n.cell_key,
            "descendants": len(self.descendants(n.node_id)),
            "mutation": n.mutation.get("op", ""),
        } for n in acc]

    def write_report(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        best = self.best()
        payload = {
            "summary": self.summary(),
            "top": self.top(10),
            "best_genome": best.genome.to_dict() if best else None,
            "best_lineage": [
                {"node": n.node_id, "gen": n.generation, "objective": round(n.objective, 5),
                 "status": n.status, "mutation": n.mutation.get("op", ""),
                 "diff": genome_diff(self.nodes[n.parent_id].genome, n.genome)
                 if n.parent_id and n.parent_id in self.nodes else ""}
                for n in (self.lineage(best.node_id) if best else [])
            ],
            "cells": [
                {"cell": k, "node": v.node_id, "objective": round(v.objective, 5),
                 "genome": v.genome.short()}
                for k, v in sorted(self.elites().items(), key=lambda kv: -kv[1].objective)
            ],
            **(extra or {}),
        }
        p.write_text(json.dumps(payload, indent=2))
        return p

    @classmethod
    def load(cls, root: str | Path) -> "Archive":
        a = cls(root, persist=True)
        log = a.log_path
        if not log.exists():
            return a
        for line in log.read_text().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = d.pop("event", "add")
            nid = d.get("node_id")
            if not nid:
                continue
            if ev == "add" or nid not in a.nodes:
                node = Node.from_dict(d)
                if nid not in a.nodes:
                    a.nodes[nid] = node
                    a.order.append(nid)
                    if node.parent_id:
                        a.children.setdefault(node.parent_id, []).append(nid)
            else:
                for k, v in d.items():
                    if k in Node.__dataclass_fields__ and k != "genome":
                        setattr(a.nodes[nid], k, v)
        return a
