"""The guided entry point: one command, a few questions, a readable report.

This is the surface for a clinician or medical student. The technical CLI
(``rsi-bio task``) already works; what it demands is a vocabulary this audience
does not have — ``--split``, ``--metric``, ``--kind``, ``--exclude``, and knowing
that the label must be binary. Asking those questions as flags is the barrier,
not the modelling.

The design here follows three rules:

**Ask only what the user can answer.** Which column is the outcome, and what is
the question. Everything else — the task kind, the metric, the split, the
validation scheme — is inferred and *shown back in plain language*, because the
user can recognise a wrong inference even if they could not have chosen right.

**Show the data before spending minutes on it.** Reading the file, listing
plausible outcome columns and reporting the size are instant. Discovering the
issue after a five-minute run is what makes people give up.

**End in a file they can send.** The loop writes the technical report; this
writes a two-page summary and a self-contained HTML page.

Non-interactive use is a first-class path, not an afterthought: ``--yes`` and a
``--target`` skip every prompt, so the same command works in a script, in a
teaching notebook, and in an agent harness that can only call a tool.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .core.plain import normalize_language, t


@dataclass
class Plan:
    """What the user decided, and the inferred settings shown back to them."""
    data: Path
    target: str = ""
    question: str = ""
    lang: str = "zh"
    exclude: list[str] = field(default_factory=list)
    kind: str | None = None
    split: str | None = None
    metric: str | None = None
    generations: int = 25
    run_dir: Path | None = None
    interactions: list[dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------
# Console helpers
# --------------------------------------------------------------------------

def _say(msg: str = "") -> None:
    print(msg, flush=True)


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{prompt}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        _say()
        return default
    return answer or default


def _choose(prompt: str, options: list[str], *, other_label: str,
            default: int = 1) -> int:
    """A numbered menu. Returns a 1-based index; ``0`` means 'none of these'."""
    _say()
    for i, opt in enumerate(options, 1):
        _say(f"   {i}. {opt}")
    _say(f"   0. {other_label}")
    while True:
        raw = _ask(prompt, str(default))
        try:
            n = int(raw)
        except ValueError:
            _say("   请输入数字 / please enter a number")
            continue
        if 0 <= n <= len(options):
            return n
        _say("   编号超出范围 / out of range")


# --------------------------------------------------------------------------
# Interactive planning
# --------------------------------------------------------------------------

def plan_interactively(data: str | Path, *, lang: str | None = None,
                       target: str | None = None, question: str | None = None,
                       exclude: list[str] | None = None,
                       generations: int = 25,
                       assume_yes: bool = False) -> Plan:
    """Read the file, ask the two questions a clinician can answer, confirm."""
    from .core.readers import ReadError, read_table, suggest_target

    language = normalize_language(lang)
    plan = Plan(data=Path(data), lang=language, generations=generations,
                exclude=list(exclude or []))

    _say(t("title", language))
    _say("─" * 60)
    _say(t("step_read", language))

    try:
        frame, notes = read_table(plan.data)
    except ReadError as exc:
        _say("")
        _say(str(exc))
        raise SystemExit(2)

    n_rows, n_cols = frame.shape
    _say("")
    _say(t("data_summary", language, rows=n_rows, cols=n_cols))
    for n in notes:
        _say(f"  · {n}")

    n_missing = int((frame.isna().any()).sum())
    if n_missing:
        _say(f"  · " + t("data_missing", language, n=n_missing))
    if n_rows < 100:
        _say(f"  · " + t("data_small", language, rows=n_rows))

    # --- outcome column -------------------------------------------
    if target:
        plan.target = target
    elif assume_yes or not sys.stdin.isatty():
        # Non-interactive: take the best guess and say what was taken.
        cands = suggest_target(frame)
        if not cands:
            _say("")
            _say(t("err_no_target", language))
            raise SystemExit(2)
        plan.target = cands[0]["column"]
        _say("")
        _say(f"自动选择 / inferred outcome column: {plan.target!r}  "
             f"({cands[0]['note']})")
    else:
        _say("")
        _say(t("step_ask_target", language))
        cands = suggest_target(frame)
        options = [f"{c['column']}  —  {c['note']}" for c in cands]
        other = t("q_target_other", language)
        idx = _choose(t("q_target_prompt", language), options,
                      other_label=other, default=1)
        if 1 <= idx <= len(cands):
            plan.target = cands[idx - 1]["column"]
        else:
            plan.target = _ask("列名 / column name")
        plan.interactions.append({"step": "target", "chosen": plan.target,
                                  "shown": options})

    if plan.target not in frame.columns:
        _say("")
        _say(f"列 {plan.target!r} 不存在 / no such column. "
             f"可选: {', '.join(map(str, frame.columns[:15]))}")
        raise SystemExit(2)

    # Show the outcome's balance in plain terms — this decides the metric.
    col = frame[plan.target]
    if col.nunique() == 2:
        counts = col.value_counts()
        share = float(counts.iloc[0]) / len(col)
        minority = min(share, 1 - share)
        plan.interactions.append({"step": "balance", "minority": round(minority, 4)})
        if minority < 0.20:
            _say(f"  · " + t("data_imbalance", language, pct=minority))

    # --- the question ---------------------------------------------
    if question:
        plan.question = question
    elif assume_yes or not sys.stdin.isatty():
        plan.question = ""
    else:
        _say("")
        _say(t("step_ask_question", language))
        _say(t("q_question_skip", language))
        plan.question = _ask("> ")

    # --- confirm --------------------------------------------------
    if not assume_yes and sys.stdin.isatty():
        _say("")
        summary = (f"目标列 / outcome: {plan.target}   "
                   f"样本 / rows: {n_rows}   "
                   f"尝试方案 / trials: {plan.generations}")
        _say(summary)
        ans = _ask(t("q_confirm", language), "y")
        if ans.lower() not in ("y", "yes", "是", ""):
            _say("已取消 / cancelled.")
            raise SystemExit(0)

    plan.run_dir = Path("runs") / _safe_stem(plan.data)
    return plan


def _safe_stem(p: Path) -> str:
    stem = p.stem
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in stem]
    out = "".join(keep).strip("_")
    return out or "analysis"


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------

def run(plan: Plan) -> dict[str, Any]:
    """Run the analysis and write every report. Returns a summary for the caller."""
    from .core.plainreport import write_plain_reports
    from .core.task_rsi import run_task_rsi

    lang = plan.lang
    _say("")
    _say(t("step_job", lang))

    result = run_task_rsi(
        plan.data,
        target=plan.target or None,
        question=plan.question,
        generations=plan.generations,
        run_dir=str(plan.run_dir),
        exclude=plan.exclude or None,
        kind=plan.kind,
        split=plan.split,
        metric=plan.metric,
        verbose=False,
    )

    _say(t("step_report", lang))
    paths = write_plain_reports(result, result.run_dir, lang=lang)

    from .core.plainreport import summarise

    s = summarise(result, lang)
    out = {
        "ok": True,
        "blocked": bool(result.blocked),
        "run_dir": result.run_dir,
        "summary_md": paths["summary_md"],
        "report_html": paths["report_html"],
        "technical_report": str(Path(result.run_dir) / "TASK_REPORT.md"),
        "metric": result.task.task.metric,
        "baseline": round(result.seed_objective, 4),
        "best": round(result.best_objective, 4),
        # Plain-language reasons first: the terminal output is read by the same
        # person the report is written for.  The technical statements stay in
        # ``technical_vetoes`` for whoever fixes the data.
        "vetoes": [v["plain"] for v in s["vetoes"]],
        "technical_vetoes": result.vetoes,
        "warnings": [w["plain"] for w in s["warnings"]],
    }
    return out


def announce(out: dict[str, Any], lang: str = "zh") -> None:
    """Print the closing message: the number, the trust line, and the files."""
    _say("")
    _say("─" * 60)
    _say(f"  {out['metric'].upper()}:  {out['baseline']:.4f}  →  {out['best']:.4f}")
    if out["blocked"]:
        _say(f"  " + t("trust_blocked", lang, n=len(out["vetoes"])))
        for v in out["vetoes"][:3]:
            _say(f"    - {v}")
    elif out["warnings"]:
        _say(f"  " + t("trust_warn", lang, n=len(out["warnings"])))
    else:
        _say(f"  " + t("trust_ok", lang))
    _say("")
    _say(t("next_report", lang, path=out["summary_md"]))
    _say(t("next_html", lang, path=out["report_html"]))
    _say(t("next_report", lang, path=out["technical_report"]))
    _say("─" * 60)
