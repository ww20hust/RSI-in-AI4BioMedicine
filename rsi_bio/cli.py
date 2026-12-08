"""Command line interface.

The CLI is the contract with a user who has a dataset and a question.  Every
subcommand is designed to answer one of:

    ``rsi-bio beginner``    give it a file and a question; no flags required
    ``rsi-bio check-data``  does this file read, and what does the tool see?
    ``rsi-bio doctor``      is this machine ready, and what can it reach?
    ``rsi-bio fetch``       get the public data, with provenance
    ``rsi-bio bench``       score a genome (or the whole archive) on a suite
    ``rsi-bio evolve``      run the self-improvement loop
    ``rsi-bio solve``       solve *your* task, with a chosen or evolved genome
    ``rsi-bio science``     describe / hypothesise / audit a dataset
    ``rsi-bio report``      turn a run directory into a readable report
    ``rsi-bio tasks``       list the shipped benchmarks
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _print(obj) -> None:
    if isinstance(obj, str):
        print(obj)
    else:
        print(json.dumps(obj, indent=2, default=str))


# --------------------------------------------------------------------------

def cmd_doctor(args: argparse.Namespace) -> int:
    import importlib

    print("RSI-Bio environment\n" + "-" * 60)
    checks = {}
    for mod in ("numpy", "scipy", "pandas", "sklearn", "rdkit",
                "openpyxl", "xlrd"):
        try:
            m = importlib.import_module(mod)
            checks[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:  # noqa: BLE001
            checks[mod] = f"MISSING ({exc.__class__.__name__})"
    for k, v in checks.items():
        note = ""
        if str(v).startswith("MISSING"):
            if k == "openpyxl":
                note = "  ← 读取 .xlsx 需要 / needed for .xlsx"
            elif k == "xlrd":
                note = "  ← 仅旧版 .xls 需要 / only for legacy .xls"
        print(f"  {k:10s} {v}{note}")

    print("\nProviders")
    from .llm import make_client
    try:
        c = make_client()
        print(f"  llm: {c.name} ({c.model})"
              + ("  [offline: heuristic proposer, no API key needed]" if c.is_offline else ""))
    except Exception as exc:  # noqa: BLE001
        print(f"  llm: ERROR {exc}")

    print("\nData")
    man = Path("data/raw/MANIFEST.json")
    if man.exists():
        d = json.loads(man.read_text())
        ok = sum(1 for v in d.values() if v)
        print(f"  manifest: {ok}/{len(d)} datasets present")
        for k, v in sorted(d.items()):
            print(f"    {k:16s} {'ok' if v else 'MISSING':8s} "
                  f"{(v or {}).get('bytes', '')}")
    else:
        print("  no manifest — run `rsi-bio fetch`")

    print("\nContract suite (sandboxed)")
    from .core.sandbox import run_contract_suite
    r = run_contract_suite()
    print(f"  {'PASS' if r['ok'] else 'FAIL'} ({len(r['results'])} checks, {r['elapsed_s']}s)")
    if not r["ok"]:
        print(r["stderr"][-800:])

    if args.net:
        print("\nNetwork (biomedical APIs)")
        from .bio.tools import call_tool
        for tool, params in (("uniprot_entry", {"accession": "P04637"}),
                             ("chembl_molecule", {"chembl_id": "CHEMBL25"})):
            res = call_tool(tool, params)
            print(f"  {tool:18s} {'ok' if res.ok else 'unreachable'} "
                  f"({res.elapsed_s:.2f}s)")
    return 0 if r["ok"] else 1


def cmd_fetch(args: argparse.Namespace) -> int:
    from .bio.sources import CATALOGUE, ensure_all, write_manifest

    targets = CATALOGUE if args.all else {
        k: v for k, v in CATALOGUE.items() if k in (args.only or list(CATALOGUE))
    }
    prov = ensure_all(targets.values(), args.dir)
    for k, v in prov.items():
        print(f"  {k:16s} {'ok' if v else 'MISSING':8s} {(v.bytes if v else '')}")
    write_manifest(prov, Path(args.dir) / "MANIFEST.json")
    print(f"manifest -> {Path(args.dir) / 'MANIFEST.json'}")
    return 0


def cmd_tasks(args: argparse.Namespace) -> int:
    from .core.benchmarks import SUITES, TASK_KIND
    if args.suites:
        for name, spec in SUITES.items():
            print(f"{name:16s} {spec.description}")
            print(f"    tasks={spec.task_builders}")
            print(f"    protected={spec.protected}")
        return 0
    print(f"{'task':22s} {'kind':10s} {'type':12s} {'metric':8s} description")
    for tid, kind in sorted(TASK_KIND.items()):
        print(f"{tid:22s} {kind:10s}")
    print("\nSuites:")
    for name, spec in SUITES.items():
        print(f"  {name:16s} {spec.description}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from .core.benchmarks import SUITES, TASK_KIND, build_dataset, suite_summary
    from .core.evolution import EvolutionLoop, LoopConfig
    from .core.genome import Genome, seed_genome

    cfg = LoopConfig(suite=args.suite, kind=args.kind, run_dir=args.run_dir,
                     verbose=False)
    loop = EvolutionLoop(cfg)
    loop.spec = SUITES[args.suite]
    loop.tasks = list(loop.spec.task_builders)
    loop.steering = loop.spec.steering_tasks()
    loop.protected = [t for t in loop.spec.protected if t in loop.tasks]
    loop.prepare()

    if args.genome:
        g = Genome.from_dict(json.loads(Path(args.genome).read_text()))
    elif args.archive:
        from .core.archive import Archive
        a = Archive.load(args.archive)
        best = a.best()
        if best is None:
            print("archive has no accepted node")
            return 1
        g = best.genome
        print(f"using best genome from {args.archive}: {best.node_id}")
    else:
        kind = args.kind or TASK_KIND.get(loop.steering[0], "tabular")
        g = seed_genome(kind)

    ev = loop.evaluate(g)
    print(f"\ngenome: {g.short()}")
    print(f"objective (steering): {ev['objective']:.5f}   runtime {ev['runtime_s']:.1f}s")
    for t, v in sorted(ev['per_task'].items()):
        print(f"  {t:24s} {v:.5f}")
    return 0


def cmd_evolve(args: argparse.Namespace) -> int:
    from .core.evolution import EvolutionLoop, LoopConfig
    from .core.sandbox import Budget
    from .core.verifier import GateConfig
    from .llm import make_client

    llm = make_client(args.provider)
    cfg = LoopConfig(
        generations=args.generations, suite=args.suite, seed=args.seed,
        run_dir=args.run_dir,
        budget=Budget(wall_s=args.wall_s, memory_mb=args.memory_mb),
        gate=GateConfig(alpha_target=args.alpha,
                        min_improvement=args.min_improvement,
                        regression_tol=args.regression_tol),
        verbose=not args.quiet,
    )
    loop = EvolutionLoop(cfg, llm=llm)
    summary = loop.run()
    print(f"\nreport: {Path(args.run_dir) / 'REPORT.md'}")
    return 0 if summary["summary"]["accepted"] >= 1 else 0


def cmd_solve(args: argparse.Namespace) -> int:
    """Solve a user-supplied task."""
    from .core.dataset import Task, load_csv_task
    from .core.genome import Genome, seed_genome
    from .core.science import (association_scan, build_report, describe_dataset,
                               leakage_audit, propose_hypothesis)
    from .core.solver import solve
    from .llm import make_client

    task = Task(
        task_id=args.name, name=args.name,
        kind=args.kind, task_type=args.task_type,
        data_path=args.data, target=args.target, smiles_col=args.smiles_col,
        sequence_col=args.sequence_col, id_col=args.id_col,
        metric=args.metric, split=args.split, test_frac=args.test_frac,
        val_frac=args.val_frac, description=args.question or "",
    )
    ds = load_csv_task(task, data_root=args.data_root)

    if args.genome:
        g = Genome.from_dict(json.loads(Path(args.genome).read_text()))
    elif args.archive:
        from .core.archive import Archive
        a = Archive.load(args.archive)
        best = a.best()
        if best is None:
            print("archive has no accepted genome; falling back to the domain prior")
            g = seed_genome(args.kind)
        else:
            g = best.genome
            print(f"using evolved genome from {args.archive}: {best.node_id} "
                  f"({best.objective:.4f})")
    else:
        g = seed_genome(args.kind)

    pred = solve(g, ds)
    print(f"\ntask: {args.name}  n={ds.n}  kind={args.kind}  split={args.split}")
    print(f"genome: {g.short()}  ({pred.n_features} features)")
    print(f"primary ({ds.task.metric}): {pred.scores['primary']:.4f}")
    for k, v in sorted(pred.scores.items()):
        if k != "primary":
            print(f"  {k:10s} {v:.4f}")

    rep = build_report(question=args.question or f"Analyse {args.name}",
                       ds=ds, genome=g, predictions={"p_test": pred.p_test},
                       analyses={"association": association_scan(ds)},
                       audits=leakage_audit(ds, g) if args.audit else {})
    if args.hypothesis:
        rep["findings"].append({"claim": "hypothesis",
                                "value": propose_hypothesis(
                                    args.question or args.name, ds, make_client()),
                                "evidence_class": "inferred", "confidence": 0.3})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {out}")
    if rep["vetoes"]:
        print("\nVETOES (read these before believing the number):")
        for v in rep["vetoes"]:
            print(f"  ! {v}")
    return 0


def cmd_science(args: argparse.Namespace) -> int:
    from .core.benchmarks import build_dataset
    from .core.genome import seed_genome
    from .core.science import (association_scan, describe_dataset, leakage_audit,
                               scaffold_shift_audit)
    from .llm import make_client

    ds = build_dataset(args.task)
    d = describe_dataset(ds)
    print(json.dumps(d, indent=2, default=str))
    if args.scan:
        print("\nAssociation scan (BH-FDR controlled):")
        _print(association_scan(ds))
    if args.audit:
        print("\nLeakage audit:")
        _print(leakage_audit(ds, seed_genome(ds.task.kind)))
    if args.shift:
        print("\nScaffold-shift audit:")
        _print(scaffold_shift_audit([args.task]))
    if args.hypothesis:
        print("\nHypothesis:")
        _print(propose_hypothesis(args.question or f"Explain {args.task}", ds,
                                  make_client()))
    return 0


def cmd_task(args: argparse.Namespace) -> int:
    """Give it data + a task; it runs RSI and writes a receipt."""
    from .core.task_rsi import run_task_rsi

    # The search can take minutes; without this a reader watching the terminal
    # sees the progress lines and then nothing, with no hint that the run died
    # after the loop.  (This is how a stale keyword argument in the audit step
    # hid behind a silent exit for a whole session.)
    import sys
    sys.stdout.flush()

    r = run_task_rsi(
        args.data, target=args.target, generations=args.generations,
        run_dir=args.run_dir, seed=args.seed,
        test_frac=args.test_frac, val_frac=args.val_frac,
        alpha=args.alpha, min_improvement=args.min_improvement,
        regression_tol=args.regression_tol, wall_s=args.wall_s,
        memory_mb=args.memory_mb, audit=not args.no_audit,
        question=args.question, kind=args.kind, task_type=args.task_type,
        metric=args.metric, split=args.split, smiles_col=args.smiles_col,
        id_col=args.id_col, group_col=args.group_col,
        exclude=args.exclude, verbose=not args.quiet,
    )
    if args.json:
        print(json.dumps(r.summary(), indent=2, default=str))
    return 0


def cmd_beginner(args: argparse.Namespace) -> int:
    """One command, a few questions, a readable report.

    This is the entry point for a clinician or medical student: every flag the
    technical ``task`` command requires is inferred and shown back in plain
    language instead of demanded up front.
    """
    from .beginner import announce, plan_interactively, run

    plan = plan_interactively(
        args.data,
        lang=args.lang,
        target=args.target,
        question=args.question or None,
        exclude=args.exclude,
        generations=args.generations,
        assume_yes=args.yes,
    )
    plan.kind = args.kind
    plan.split = args.split
    plan.metric = args.metric
    if args.run_dir:
        plan.run_dir = Path(args.run_dir)

    out = run(plan)
    announce(out, plan.lang)
    if args.json:
        print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    return 0 if not out["blocked"] else 3


def cmd_beginner_check(args: argparse.Namespace) -> int:
    """Read the file and report what the tool sees, without starting a search."""
    from .beginner import plan_interactively

    plan = plan_interactively(
        args.data, lang=args.lang, target=args.target,
        question=args.question or None, exclude=args.exclude,
        generations=args.generations, assume_yes=True,
    )
    print()
    print("将按以下设置分析 / would analyse with:")
    print(f"  数据 / data        {plan.data}")
    print(f"  目标 / outcome     {plan.target}")
    print(f"  问题 / question    {plan.question or '(未填写 / none)'}")
    if plan.exclude:
        print(f"  排除列 / exclude   {', '.join(plan.exclude)}")
    print(f"  试算方案 / trials  {plan.generations}")
    print(f"  输出 / output      {plan.run_dir}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Score one candidate genome (harness mode: the agent drives the search)."""
    from .harness.eval_api import rsi_eval
    cand = {}
    if args.candidate:
        cand = json.loads(Path(args.candidate).read_text()) if Path(args.candidate).exists() \
            else json.loads(args.candidate)
    elif args.genome:
        cand = json.loads(Path(args.genome).read_text())
    print(json.dumps(rsi_eval(cand, data=args.data, target=args.target,
                              split=args.split, metric=args.metric),
                     indent=2, default=str))
    return 0


def cmd_proposals(args: argparse.Namespace) -> int:
    from .harness.eval_api import rsi_proposals
    print(json.dumps(rsi_proposals(args.data, target=args.target, k=args.k),
                     indent=2, default=str))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Assess a dataset without spending any compute on the loop."""
    from .harness.protocol import rsi_plan
    print(json.dumps(rsi_plan(args.data, target=args.target,
                              question=args.question or ""), indent=2, default=str))
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    """Serve the tool over the Model Context Protocol (stdio)."""
    from .harness.mcp_server import serve
    return serve()


def cmd_skill(args: argparse.Namespace) -> int:
    """Emit ready-to-install instructions for a specific harness."""
    from .harness.skills import render
    print(render(args.harness))
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    from .harness.protocol import rsi_wait
    print(json.dumps(rsi_wait(args.run_dir, timeout_s=args.timeout),
                     indent=2, default=str))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from .harness.protocol import rsi_status
    print(json.dumps(rsi_status(args.run_dir), indent=2, default=str))
    return 0


def cmd_result(args: argparse.Namespace) -> int:
    from .harness.protocol import rsi_result
    print(json.dumps(rsi_result(args.run_dir, include_markdown=args.markdown),
                     indent=2, default=str))
    return 0


def cmd_capabilities(args: argparse.Namespace) -> int:
    from .harness.protocol import rsi_capabilities
    print(json.dumps(rsi_capabilities(), indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    p = Path(args.run_dir) / "report.json"
    if not p.exists():
        print(f"no report at {p}")
        return 1
    d = json.loads(p.read_text())
    print(json.dumps(d.get("summary", d), indent=2, default=str))
    md = Path(args.run_dir) / "REPORT.md"
    if md.exists() and args.markdown:
        print("\n" + md.read_text())
    return 0


# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rsi-bio",
        description="Recursive self-improvement for AI in biomedicine.",
    )
    ap.add_argument("--version", action="version", version="rsi-bio 0.1.0")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="check environment, data and contracts")
    p.add_argument("--net", action="store_true", help="also probe biomedical APIs")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("fetch", help="download public datasets with provenance")
    p.add_argument("--all", action="store_true")
    p.add_argument("--only", nargs="*")
    p.add_argument("--dir", default="data/raw")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("tasks", help="list benchmarks and suites")
    p.add_argument("--suites", action="store_true")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("bench", help="score a genome on a suite")
    p.add_argument("--suite", default="admet_core")
    p.add_argument("--kind")
    p.add_argument("--genome")
    p.add_argument("--archive")
    p.add_argument("--run-dir", default="runs/bench")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("evolve", help="run the self-improvement loop")
    p.add_argument("--suite", default="admet_core")
    p.add_argument("--generations", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--provider", default=None,
                   help="anthropic | openai | offline | auto")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-improvement", type=float, default=0.002)
    p.add_argument("--regression-tol", type=float, default=0.01)
    p.add_argument("--wall-s", type=float, default=120.0)
    p.add_argument("--memory-mb", type=int, default=4096)
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_evolve)

    p = sub.add_parser("solve", help="solve your own CSV task")
    p.add_argument("--data", required=True)
    p.add_argument("--data-root", default=".")
    p.add_argument("--name", default="user_task")
    p.add_argument("--kind", default="tabular",
                   choices=["tabular", "molecular", "protein", "peptide"])
    p.add_argument("--task-type", default="classification",
                   choices=["classification", "regression"])
    p.add_argument("--target", required=True)
    p.add_argument("--smiles-col")
    p.add_argument("--sequence-col")
    p.add_argument("--id-col")
    p.add_argument("--metric", default="auc")
    p.add_argument("--split", default="random",
                   choices=["random", "scaffold", "cluster", "time"])
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--question", default="")
    p.add_argument("--genome")
    p.add_argument("--archive")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--hypothesis", action="store_true")
    p.add_argument("--out", default="reports/solution.json")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("science", help="describe / analyse a benchmark dataset")
    p.add_argument("--task", required=True)
    p.add_argument("--scan", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--shift", action="store_true")
    p.add_argument("--hypothesis", action="store_true")
    p.add_argument("--question", default="")
    p.set_defaults(func=cmd_science)

    p = sub.add_parser("task", help="run RSI on your dataset (the main entry point)")
    p.add_argument("data", help="path to a CSV with a target column")
    p.add_argument("--target", help="label column (inferred if omitted)")
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-improvement", type=float, default=0.005)
    p.add_argument("--regression-tol", type=float, default=0.02)
    p.add_argument("--wall-s", type=float, default=90.0)
    p.add_argument("--memory-mb", type=int, default=4096)
    p.add_argument("--no-audit", action="store_true")
    p.add_argument("--question", default="")
    p.add_argument("--kind", choices=["tabular", "molecular", "protein", "peptide"])
    p.add_argument("--task-type", choices=["classification", "regression"])
    p.add_argument("--metric")
    p.add_argument("--split", choices=["random", "scaffold", "cluster", "time"])
    p.add_argument("--smiles-col")
    p.add_argument("--id-col")
    p.add_argument("--group-col")
    p.add_argument("--exclude", nargs="+", default=None, metavar="COL",
                   help="columns to drop before modelling (e.g. a column that "
                        "restates the target; the report names them)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_task)

    p = sub.add_parser(
        "beginner",
        help="面向临床与医学研究：一条命令完成分析与报告 / guided entry point",
        description="给数据和问题，自动完成建模、检验并生成可读报告。"
                    "Give it data and a question; it does the rest.")
    p.add_argument("data", help="你的数据文件 / your data file (.csv .tsv .xlsx .xls)")
    p.add_argument("--target", help="要预测的列 / the outcome column (asked if omitted)")
    p.add_argument("--question", default="", help="临床问题 / the clinical question")
    p.add_argument("--exclude", nargs="+", default=None, metavar="COL",
                   help="要排除的列 / columns to drop (e.g. an identifier)")
    p.add_argument("--lang", choices=["zh", "en"], default="zh",
                   help="报告语言 / report language (default: zh)")
    p.add_argument("--generations", type=int, default=25,
                   help="尝试的方案数 / number of modelling trials (default: 25)")
    p.add_argument("--kind", choices=["tabular", "molecular", "protein", "peptide"])
    p.add_argument("--split", choices=["random", "scaffold", "cluster", "time"])
    p.add_argument("--metric")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--yes", action="store_true",
                   help="不问问题，全部自动决定 / no prompts, infer everything")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_beginner)

    p = sub.add_parser("check-data",
                       help="只检查文件能否读取，不开始分析 / inspect a file only")
    p.add_argument("data")
    p.add_argument("--target")
    p.add_argument("--question", default="")
    p.add_argument("--exclude", nargs="+", default=None, metavar="COL")
    p.add_argument("--lang", choices=["zh", "en"], default="zh")
    p.add_argument("--generations", type=int, default=25)
    p.set_defaults(func=cmd_beginner_check)

    p = sub.add_parser("eval", help="score one candidate genome (harness mode)")
    p.add_argument("data")
    p.add_argument("--candidate", help="genome JSON string or path (default: domain prior)")
    p.add_argument("--genome")
    p.add_argument("--target")
    p.add_argument("--split")
    p.add_argument("--metric")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("proposals", help="rank the obvious first moves")
    p.add_argument("data")
    p.add_argument("--target")
    p.add_argument("-k", type=int, default=6)
    p.set_defaults(func=cmd_proposals)

    p = sub.add_parser("plan", help="assess a dataset before running (fast)")
    p.add_argument("data")
    p.add_argument("--target")
    p.add_argument("--question", default="")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("status", help="check a background run")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("wait", help="wait up to N seconds for a run")
    p.add_argument("run_dir")
    p.add_argument("--timeout", type=float, default=45.0)
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("result", help="read a finished run (bounded)")
    p.add_argument("run_dir")
    p.add_argument("--markdown", action="store_true")
    p.set_defaults(func=cmd_result)

    p = sub.add_parser("capabilities", help="what this tool can do")
    p.set_defaults(func=cmd_capabilities)

    p = sub.add_parser("mcp", help="serve over Model Context Protocol (stdio)")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("skill", help="print harness installation instructions")
    p.add_argument("harness", choices=["claude-code", "codex", "cursor", "agents-md",
                                       "aider", "gemini", "cline", "openhands"])
    p.set_defaults(func=cmd_skill)

    p = sub.add_parser("report", help="summarise a run directory")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--markdown", action="store_true")
    p.set_defaults(func=cmd_report)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    # Fail with one sentence and one install command, rather than a traceback
    # pointing into a function the user never called.  ``doctor`` is exempt: it
    # is the command whose job is to report exactly this.
    if args.cmd not in ("doctor",):
        from . import preflight

        problem = preflight.preflight()
        if problem:
            print(problem, file=sys.stderr)
            return 2

    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
