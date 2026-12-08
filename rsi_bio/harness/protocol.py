"""Agent-facing protocol: how any harness drives this tool.

The problem this solves
-----------------------
An agentic harness (Claude Code, Codex, Cursor, Aider, …) drives tools through
*turns*: it calls something, gets text back, decides what to do next.  A
self-improvement run takes minutes to hours and must not block the turn.

So the tool is deliberately split into two halves:

**Phase 1 — plan (fast, < 1 s).**  ``rsi_plan`` reads the data and returns an
assessment: what task it thinks this is, what is achievable, what the risks are,
and a concrete command to run.  No computation is spent.  The agent shows this to
the user and gets a decision.

**Phase 2 — run (long, backgroundable).**  ``rsi_run`` executes the loop and
writes a receipt.  It can be launched in the background by the harness, and
polled with ``rsi_status``.

**Phase 3 — read (fast).**  ``rsi_result`` returns a *compact, token-bounded*
summary designed for an agent's context window, plus a path to the full report.

Why not just one long command?
------------------------------
Because an agent that blocks for 20 minutes fails in most harnesses: turn
timeouts, context eviction, lost work.  And because the *decision* at phase 1 is
where a human adds most value — "yes, scaffold split is right for this assay".

Why not an MCP server only?
---------------------------
MCP is not universal, and a server adds a process to manage.  The CLI is the
lowest common denominator that every harness can invoke through its shell tool.
``rsi_bio/harness/mcp_server.py`` wraps the same functions for harnesses that
support MCP, and ``rsi_bio/harness/skills.py`` emits SKILL.md/AGENTS.md content
for harnesses that prefer declarative instructions.

The contract
------------
Every function here returns a plain ``dict`` that is JSON-serialisable and
bounded in size (``settings.max_output_chars``).  That is the whole interface an
agent needs to know about.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_STATE_DIR = Path(".rsi")


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

@dataclass
class Settings:
    """Everything a harness may tune, in one place, with safe defaults."""
    state_dir: str = str(DEFAULT_STATE_DIR)
    max_output_chars: int = 6000          # keep tool output inside a context window
    default_generations: int = 40
    default_wall_s: float = 60.0          # per-candidate budget
    default_alpha: float = 0.05
    background: bool = True

    @classmethod
    def load(cls, path: str | Path = ".rsi/settings.json") -> "Settings":
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            d = json.loads(p.read_text())
            known = {f for f in cls.__dataclass_fields__}
            return cls(**{k: v for k, v in d.items() if k in known})
        except Exception:  # noqa: BLE001
            return cls()


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.75)
    tail = limit - head - 120
    return (text[:head]
            + f"\n\n… [{len(text) - head - tail} characters elided; full text at the "
              f"report path in this result] …\n\n"
            + text[-tail:])


# --------------------------------------------------------------------------
# Phase 1: plan
# --------------------------------------------------------------------------

def rsi_plan(data: str | Path, *, target: str | None = None,
             question: str = "", settings: Settings | None = None) -> dict[str, Any]:
    """Assess a dataset and return a plan.  Fast, read-only, safe to call often.

    Returns a dict with:
      ``assessment``  what the task is, and how each decision was made
      ``feasibility`` rough headroom estimate from two cheap baselines
      ``risks``       specific, actionable warnings (leakage, imbalance, n)
      ``command``     the exact shell command to run the improvement loop
      ``questions``   what the agent should ask the user before spending time
    """
    s = settings or Settings.load()
    from ..core.dataset import load_csv_task
    from ..core.genome import seed_genome
    from ..core.probes import run_all_probes
    from ..core.solver import GenomeError, solve
    from ..core.task_rsi import infer_task
    from ..core.science import describe_dataset

    inf = infer_task(data, target=target)
    t = inf.task
    try:
        ds = load_csv_task(t, data_root="/")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"could not load data: {exc}", "assessment": inf.as_dict()}

    desc = describe_dataset(ds)

    # Two cheap baselines bound the improvement that is even available.
    baselines: dict[str, float | None] = {}
    seed = seed_genome(t.kind)
    for label, genome in (("domain_prior", seed),):
        try:
            baselines[label] = round(float(solve(genome, ds).scores["primary"]), 4)
        except (GenomeError, ValueError, TypeError):
            baselines[label] = None

    # Dataset-level probes.  This is the cheapest place to surface a leak: the
    # agent has not spent a single generation yet, and fixing the data here is a
    # one-line change rather than a wasted search.
    ds_probes = run_all_probes(ds, seed, score=baselines.get("domain_prior"))
    risks: list[str] = list(inf.warnings) + list(desc.get("warnings", []))
    risks.extend(ds_probes["vetoes"])
    risks.extend(ds_probes["warnings"])
    if desc.get("n_test", 0) < 100:
        risks.append(
            f"test set has only {desc.get('n_test')} rows: a 0.01 metric difference is "
            f"not distinguishable from noise here. Prefer more data or a different split."
        )
    if t.kind == "molecular" and t.split != "scaffold":
        risks.append("molecular task on a non-scaffold split: reported scores will "
                     "overstate generalisation to novel chemistry.")

    questions: list[str] = []
    if t.split == "scaffold" and t.kind == "molecular":
        # This is the decision a chemist should make, not a pipeline.
        questions.append("Is generalising to a *novel chemical series* the goal? "
                         "If the use case only ever sees analogues of known compounds, "
                         "a random split is more representative.")
    if desc.get("imbalanced"):
        questions.append("Is the minority class the one that matters (e.g. actives), "
                         "so AUPRC rather than AUC is the right target?")

    cmd = (f"python -m rsi_bio.cli task {Path(data).as_posix()} "
           f"--generations {s.default_generations} --run-dir runs/{t.task_id}")
    if t.task_type == "classification" and t.metric:
        cmd += f" --metric {t.metric}"
    if t.split:
        cmd += f" --split {t.split}"
    if target:
        cmd += f" --target {target}"
    # A veto that names the offending column is only useful if the command the
    # agent is about to run honours it; otherwise the plan says "drop X" and
    # hands over a command that keeps X.
    restated = (ds_probes["verdicts"].get("label_restatement") or {})
    cols = list(((restated.get("measurement") or {}).get("columns") or {}).keys())
    if cols:
        cmd += " --exclude " + " ".join(cols)

    return {
        "ok": True,
        "assessment": inf.as_dict(),
        "data": {k: v for k, v in desc.items() if k not in ("task",)},
        "feasibility": {
            "baselines": baselines,
            "note": "headroom exists if a stronger hypothesis class beats this baseline; "
                    "the loop will test that automatically.",
        },
        "risks": risks[:8],
        "blocked": ds_probes["blocked"],
        "questions": questions[:3],
        "command": cmd,
        "next": "Run the command (or call rsi_run). It writes a receipt you can read "
                "with rsi_result.",
    }


# --------------------------------------------------------------------------
# Phase 2: run
# --------------------------------------------------------------------------

def rsi_run(data: str | Path, *, target: str | None = None,
            generations: int | None = None, run_dir: str | None = None,
            metric: str | None = None, split: str | None = None,
            kind: str | None = None, task_type: str | None = None,
            alpha: float | None = None, background: bool | None = None,
            settings: Settings | None = None) -> dict[str, Any]:
    """Launch the improvement loop.

    With ``background=True`` (the default) this returns immediately with the pid
    and the receipt path, so a harness turn is never blocked.  Poll with
    ``rsi_status``.
    """
    s = settings or Settings.load()
    run_dir = run_dir or f"runs/{Path(data).stem}"
    gens = generations or s.default_generations
    bg = s.background if background is None else background

    argv = [sys.executable, "-m", "rsi_bio.cli", "task", str(data),
            "--generations", str(gens), "--run-dir", run_dir]
    for flag, val in (("--target", target), ("--metric", metric),
                      ("--split", split), ("--kind", kind),
                      ("--task-type", task_type)):
        if val:
            argv += [flag, str(val)]
    if alpha is not None:
        argv += ["--alpha", str(alpha)]

    state = Path(s.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    receipt = Path(run_dir) / "task_result.json"

    if not bg:
        proc = subprocess.run(argv, capture_output=True, text=True)
        return {
            "ok": proc.returncode == 0,
            "mode": "foreground",
            "receipt": str(receipt) if receipt.exists() else None,
            "stdout_tail": _clip(proc.stdout[-3000:], 2000),
            "stderr_tail": proc.stderr[-1500:] if proc.returncode else "",
        }

    log = state / f"{Path(run_dir).name}.log"
    with log.open("ab") as fh:
        proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=True, cwd=os.getcwd())
    (state / "jobs").mkdir(exist_ok=True)
    (state / "jobs" / f"{proc.pid}.json").write_text(json.dumps({
        "pid": proc.pid, "run_dir": run_dir, "receipt": str(receipt),
        "log": str(log), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": argv,
    }))
    return {
        "ok": True,
        "mode": "background",
        "pid": proc.pid,
        "run_dir": run_dir,
        "receipt": str(receipt),
        "log": str(log),
        "next": f"Call rsi_status(run_dir='{run_dir}') to check progress, then "
                f"rsi_result(run_dir='{run_dir}') when it finishes.",
    }


def rsi_wait(run_dir: str, *, timeout_s: float = 45.0,
             settings: Settings | None = None) -> dict[str, Any]:
    """Block up to ``timeout_s`` and return whatever state we reached.

    Harnesses impose their own tool-call timeouts (often 30-60 s), so a "wait for
    the run" call must always return before that, with an honest state rather
    than an error. 45 s is under every timeout I know of.
    """
    import time as _t

    deadline = _t.perf_counter() + max(1.0, timeout_s)
    while True:
        st = rsi_status(run_dir, settings=settings)
        if st.get("state") == "done" or _t.perf_counter() >= deadline:
            return st
        _t.sleep(2.0)


def rsi_status(run_dir: str, settings: Settings | None = None) -> dict[str, Any]:
    """Cheap progress check, safe to poll."""
    s = settings or Settings.load()
    p = Path(run_dir)
    state = p / "state.json"
    receipt = p / "task_result.json"
    if receipt.exists():
        try:
            d = json.loads(receipt.read_text())
            return {"state": "done", "summary": d.get("summary", {}),
                    "next": f"Call rsi_result(run_dir='{run_dir}')"}
        except json.JSONDecodeError:
            pass
    if not state.exists():
        return {"state": "unknown",
                "hint": f"no state.json in {run_dir}; has the run started?"}
    try:
        d = json.loads(state.read_text())
    except json.JSONDecodeError:
        return {"state": "starting"}
    hist = d.get("history", [])
    # The loop finishes before the audits run, and audits on real data take
    # ~100 s.  Reporting "running" after the search has finished is misleading:
    # an agent will keep polling without knowing the wait is post-processing.
    log = p / "run.log"
    auditing = False
    if log.exists():
        try:
            auditing = "auditing the winner" in log.read_text()[-4000:]
        except OSError:
            auditing = False
    return {
        "state": "auditing" if auditing else "running",
        "generation": d.get("generation"),
        "best_objective": d.get("best_objective"),
        "incumbent": d.get("incumbent"),
        "elapsed_s": d.get("elapsed_s"),
        "last_events": hist[-3:],
        "note": "loop finished; leakage and permutation audits are running "
                "(~1-3 min on real data), then task_result.json is written."
        if auditing else "",
    }


# --------------------------------------------------------------------------
# Phase 3: read
# --------------------------------------------------------------------------

def rsi_result(run_dir: str, *, include_markdown: bool = False,
               settings: Settings | None = None) -> dict[str, Any]:
    """A context-window-sized summary of a finished run."""
    s = settings or Settings.load()
    p = Path(run_dir)
    receipt = p / "task_result.json"
    if not receipt.exists():
        return {"ok": False, "error": f"no receipt at {receipt}",
                "next": f"rsi_status(run_dir='{run_dir}')"}
    d = json.loads(receipt.read_text())
    out: dict[str, Any] = {
        "ok": True,
        "summary": d.get("summary", {}),
        "inferred": d.get("inferred", {}),
        "scores": {"baseline": d.get("baseline_scores"), "after": d.get("best_scores")},
        "accepted_changes": [
            h for h in d.get("history", []) if h.get("accepted")
        ],
        "vetoes": d.get("vetoes", []),
        "audits": {
            k: (v if not isinstance(v, dict) else
                {kk: vv for kk, vv in v.items() if kk in
                 ("verdict", "auc_from_identity_only", "gap_random_minus_scaffold",
                  "n_significant_fdr", "n_tested")})
            for k, v in (d.get("audits") or {}).items()
        },
        "report_markdown": str(p / "TASK_REPORT.md"),
        "full_json": str(receipt),
        "how_to_cite": (
            f"{d.get('summary', {}).get('metric', 'score')}: "
            f"{d.get('summary', {}).get('seed_objective')} -> "
            f"{d.get('summary', {}).get('best_objective')} on a "
            f"{d.get('summary', {}).get('split')} split "
            f"({d.get('summary', {}).get('accepted')} accepted changes); "
            "see vetoes before quoting the number."
        ),
    }
    if include_markdown:
        md = p / "TASK_REPORT.md"
        if md.exists():
            out["markdown"] = _clip(md.read_text(), s.max_output_chars)
    return out


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

def rsi_capabilities() -> dict[str, Any]:
    """What this tool can do right now — for a harness to decide whether to use it."""
    from ..core.benchmarks import SUITES, protein_gym_tasks
    from ..bio.sources import CATALOGUE

    return {
        "tool": "rsi-bio",
        "version": "0.2.0",
        "modes": {
            "harness": {
                "summary": "the agent proposes, the tool verifies — no API key needed",
                "calls": ["rsi_proposals(data, k)", "rsi_eval(candidate, data)"],
                "cost": "~1 s per evaluation, honest feedback after each",
            },
            "service": {
                "summary": "the tool owns the search loop and reports a receipt",
                "calls": ["rsi_plan(data)", "rsi_run(data)", "rsi_wait(run_dir)",
                          "rsi_result(run_dir)"],
                "cost": "minutes; runs in the background",
            },
            "clinician": {
                "summary": "a non-programmer hands over a file and gets a readable "
                           "report; the agent should use this when the user is a "
                           "clinician or student rather than an ML engineer",
                "calls": ["rsi-bio check-data FILE",
                          "rsi-bio beginner FILE --target COL --question '...'"],
                "reads": [".xlsx", ".xls", ".csv", ".tsv", "GBK-encoded Chinese CSV"],
                "writes": ["总结.md / SUMMARY.md", "报告.html / report.html"],
                "cost": "1-5 minutes",
            },
        },
        "task_kinds": ["molecular", "protein", "peptide", "tabular"],
        "metrics": ["auc", "auprc", "ef10", "spearman", "rmse", "r2"],
        "splits": ["random", "scaffold", "cluster"],
        "benchmark_suites": list(SUITES),
        "protein_gym_tasks": len(protein_gym_tasks()),
        "datasets_available": len(CATALOGUE),
        "requires_network": False,
        "requires_api_key": False,
        "deterministic": True,
    }
