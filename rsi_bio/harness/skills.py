"""Harness instruction renderers.

Every agentic harness has its own way of receiving standing instructions. The
content is nearly identical; only the file name and wrapper differ. Rather than
maintain eight drifting documents, this module generates them from one source of
truth — so a change to the workflow updates every harness at once.

    rsi-bio skill claude-code   > .claude/skills/rsi-bio/SKILL.md
    rsi-bio skill agents-md     > AGENTS.md    (Codex, Cursor, Cline, …)
    rsi-bio skill cursor        > .cursor/rules/rsi-bio.mdc
    rsi-bio skill gemini        > GEMINI.md

The instructions are written for an *agent reading them*, not for a human:
imperative, short, and explicit about when to stop and ask.
"""

from __future__ import annotations

CORE = """\
# rsi-bio — recursive self-improvement for biomedical data

You have a tool that improves a modelling pipeline on a biomedical dataset by
search, under a statistical gate. Use it when the user gives you a dataset and
asks what can be predicted from it, or asks you to improve a model on it.

## The three calls

1. `rsi_plan(data, target=None)` — **always start here.** Returns the inferred
   task, a baseline score, risks, and the scientific questions a human must
   answer. Costs no compute.
2. `rsi_run(data, generations=40)` — starts the loop in the background and
   returns a pid. Never call it twice for the same data.
3. `rsi_status(run_dir)` then `rsi_result(run_dir)` — poll, then read. The result
   is bounded; the full report path is included.

With a shell instead of MCP:

```bash
python -m rsi_bio.cli plan data/assay.csv
python -m rsi_bio.cli task data/assay.csv --generations 40 --run-dir runs/assay
```

## Rules you must follow

- **Report the split.** Every number carries a split strategy. A scaffold-split
  score and a random-split score are not comparable; never quote one as the other.
- **Check vetoes before quoting a score.** `rsi_result` returns a `vetoes` list.
  If it is non-empty, the headline number is not evidence of mechanism. Say so.
- **Never claim clinical or biological validity.** This is retrospective
  analysis on public data. It ranks hypotheses; it does not validate them.
- **Ask the questions `rsi_plan` returns.** They are the decisions a domain
  expert should make (e.g. whether generalising to a novel chemical series is the
  goal). Do not answer them yourself.
- **Do not hand-tune the genome.** The loop searches it. Editing files to raise a
  score is how leakage gets introduced.
"""

INTEGRITY = """\
## What counts as an improvement here

An accepted change must pass four checks: the substrate contract suite, no
regression on protected tasks, a positive paired-bootstrap effect, and a
corrected significance threshold. The report includes a `permutation_probe` that
shows how often the loop accepted changes under a null. Read it.

If `frac_positive` is near 0.5 and the mean candidate delta is near 0, the loop
selected noise. Report that rather than the headline gain.
"""

HARNESS_WRAPPERS: dict[str, dict[str, str]] = {
    "claude-code": {
        "path": ".claude/skills/rsi-bio/SKILL.md",
        "frontmatter": (
            "---\n"
            "name: rsi-bio\n"
            "description: Improve a biomedical model on a dataset by gated search. "
            "Use when the user provides a CSV with a label column and asks what can "
            "be predicted from it, or asks to improve a model on it.\n"
            "---\n\n"
        ),
    },
    "agents-md": {
        "path": "AGENTS.md",
        "frontmatter": "",
    },
    "cursor": {
        "path": ".cursor/rules/rsi-bio.mdc",
        "frontmatter": (
            "---\n"
            "description: Improve a biomedical model on a dataset by gated search\n"
            "globs: [\"**/*.csv\"]\n"
            "alwaysApply: false\n"
            "---\n\n"
        ),
    },
    "codex": {
        "path": "AGENTS.md",
        "frontmatter": "",
    },
    "gemini": {
        "path": "GEMINI.md",
        "frontmatter": "",
    },
    "cline": {
        "path": ".clinerules/rsi-bio.md",
        "frontmatter": "",
    },
    "aider": {
        "path": "CONVENTIONS.md",
        "frontmatter": "",
    },
    "openhands": {
        "path": ".openhands/microagents/rsi-bio.md",
        "frontmatter": (
            "---\n"
            "name: rsi-bio\n"
            "type: knowledge\n"
            "triggers: [rsi, biomedical, admet, protein, variant, dataset]\n"
            "---\n\n"
        ),
    },
}


def render(harness: str) -> str:
    spec = HARNESS_WRAPPERS.get(harness)
    if spec is None:
        raise SystemExit(
            f"unknown harness {harness!r}; choose from {', '.join(HARNESS_WRAPPERS)}"
        )
    return spec["frontmatter"] + CORE + "\n" + INTEGRITY


def install_instructions(harness: str) -> str:
    spec = HARNESS_WRAPPERS[harness]
    return (
        f"# Install for {harness}\n\n"
        f"Write this to `{spec['path']}`:\n\n"
        f"```bash\npython -m rsi_bio.cli skill {harness} > {spec['path']}\n```\n"
    )


def mcp_config(harness: str) -> dict:
    """A ready-to-paste MCP server entry for harnesses that support MCP."""
    server = {"command": "python", "args": ["-m", "rsi_bio.cli", "mcp"]}
    if harness in ("claude-code", "cursor", "cline", "windsurf", "continue",
                   "gemini", "codex"):
        return {"mcpServers": {"rsi-bio": server}}
    return {"servers": {"rsi-bio": server}}
