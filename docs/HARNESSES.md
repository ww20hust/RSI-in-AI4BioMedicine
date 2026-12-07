# Using RSI-Bio from an agentic harness

The tool is designed so an agent — not a person at a terminal — is the primary
user. That imposes three requirements, and the API is shaped by them.

## Why three calls instead of one

| Requirement | Consequence |
|---|---|
| An agent turn must not block for 20 minutes | `rsi_run` starts a background process and returns a pid |
| Tool output must not evict the context window | `rsi_result` is clipped to `max_output_chars` (default 6 000) and always includes the path to the full report |
| The human must decide the scientific question, not the agent | `rsi_plan` returns `questions` the agent is instructed to ask, not answer |

```
            ┌──────────────┐        ┌──────────────┐        ┌──────────────┐
  data ────▶│  rsi_plan    │───────▶│  rsi_run     │───────▶│  rsi_result  │
            │  < 1 s       │        │  background  │ poll   │  bounded     │
            └──────────────┘        └──────────────┘        └──────────────┘
              assessment              pid + receipt           scores, audits,
              risks, questions                                 vetoes
```

## Integration surfaces

Three surfaces cover essentially every harness. Use the one that fits; they call
the same functions.

### 1. MCP (works in Claude Code, Cursor, Codex, Cline, Windsurf, Continue, OpenHands, Gemini CLI)

```json
{
  "mcpServers": {
    "rsi-bio": { "command": "python", "args": ["-m", "rsi_bio.cli", "mcp"] }
  }
}
```

Zero required dependencies: if the official `mcp` SDK is installed the server
uses it; otherwise it runs a conformant line-delimited JSON-RPC loop over stdio.
Tools exposed: `rsi_eval`, `rsi_proposals`, `rsi_plan`, `rsi_run`, `rsi_wait`,
`rsi_status`, `rsi_result`, `rsi_capabilities`.

`rsi_eval` and `rsi_proposals` are the **harness-mode** pair: the agent proposes
and the tool scores. Both run the promotion probes, so an agent learns that a
candidate is un-reportable *before* it spends its context optimising it — see
"When the tool says no" below.

### 2. Shell / CLI (works everywhere, including harnesses with no MCP)

```bash
python -m rsi_bio.cli capabilities          # what can this do?
python -m rsi_bio.cli plan data/assay.csv   # fast assessment, JSON
python -m rsi_bio.cli task data/assay.csv --generations 40 --run-dir runs/assay
```

### 3. Standing instructions (the agent's own rules file)

One source of truth, rendered per harness:

```bash
python -m rsi_bio.cli skill claude-code > .claude/skills/rsi-bio/SKILL.md
python -m rsi_bio.cli skill cursor      > .cursor/rules/rsi-bio.mdc
python -m rsi_bio.cli skill agents-md   > AGENTS.md      # Codex, Cursor, Cline
python -m rsi_bio.cli skill gemini      > GEMINI.md
python -m rsi_bio.cli skill openhands   > .openhands/microagents/rsi-bio.md
python -m rsi_bio.cli skill aider       > CONVENTIONS.md
python -m rsi_bio.cli skill cline       > .clinerules/rsi-bio.md
```

The rendered instructions tell the agent, in its own voice:

- always start with `rsi_plan`;
- never compare a scaffold-split score with a random-split score;
- **check `vetoes` before quoting any number**;
- never claim clinical or biological validity;
- ask the questions `rsi_plan` returns rather than answering them;
- never hand-tune the genome to raise a score.

That last one matters: an agent that edits the model config directly to improve a
metric is exactly how leakage enters a pipeline.

## When the tool says no

`rsi_eval` returns `ok: false` and **omits the score** when a probe vetoes a
candidate. This is the one place where the tool deliberately withholds the number
an agent asked for, because there is no honest way to hand an agent a value it
must not optimise.

| veto | what the agent should do |
|---|---|
| `identity_blinding` | the score depends on entity-name columns; drop the `tabular` block or exclude them |
| `label_restatement` | a column restates the label; re-call with `exclude=[...]` naming it |
| `perfect_score` | find duplicate/leaked rows; the metric may be undefined on the slice |
| `effective_n` | report descriptively; no comparative claim is possible |
| `tool_silence` | a tool bug, not a model bug |

`rsi_proposals` runs the dataset-level probes first, so the same advice arrives
before any search begins. An agent that ignores a veto and re-asks will get the
same veto.

## What the harness should *not* do

| Anti-pattern | Why it breaks the guarantees |
|---|---|
| Call `rsi_run` twice on the same data | two loops compete for the same archive directory |
| Hand-edit genomes or feature code to raise a score | the gate cannot see the change; leakage enters silently |
| Poll `rsi_status` in a tight loop | it is cheap, but the harness turn is not free; poll every few seconds at most |
| Summarise `TASK_REPORT.md` verbatim into the context | it is long by design; `rsi_result` exists to be the bounded view |
| Treat `improvement > 0` as a scientific result | check `vetoes` and the permutation probe first |

## Example agent transcript

> **User:** here's `assay.csv` — can we predict which compounds are active?
>
> **Agent:** *(calls `rsi_plan("assay.csv")`)*
> It inferred a molecular classification task on a scaffold split with AUPRC as the
> target (prevalence 6.2%). Baseline domain prior scores AUPRC 0.31. Two risks: the
> test set has only 88 rows, and 14 duplicate identifiers were found.
> One question for you: **is generalising to a novel chemical series the goal, or
> will you only screen analogues of known compounds?**
>
> **User:** novel series.
>
> **Agent:** *(calls `rsi_run`, gets pid 48213)*
> Running 40 generations in the background. *(polls; ~4 min later calls `rsi_result`)*
> AUPRC 0.31 → 0.46, six accepted changes, 11 behaviour cells. Two things you must
> know before using this: the identity probe found AUC 0.71 from the `name` column
> alone, so the headline number is partly memorisation; and with 88 test rows the
> 0.15 gain is the only difference here large enough to distinguish from noise.
> Full report: `runs/assay/TASK_REPORT.md`.

That last paragraph is the tool doing its job: an agent that reported "AUPRC
improved 48%" without the veto would have been wrong.

## Sandbox and network

Evaluation runs with the network **denied** by default. Data acquisition is a
separate, allow-listed step (`rsi-bio fetch`), so a run cannot reach the open
internet mid-evaluation. On harnesses that execute tools in their own container,
this is belt-and-braces, but it makes the runs reproducible outside the harness
too. See [SANDBOX.md](SANDBOX.md).
