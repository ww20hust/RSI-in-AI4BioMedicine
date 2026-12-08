# RSI-Bio

**A tool for recursive self-improvement on biomedical data — usable from inside
any agentic harness, and without code by a clinician.**

Give it a dataset and a task. It proposes changes to the modelling pipeline,
executes them, and keeps only the ones that survive a statistical gate on data
the change never saw. It runs in Claude Code, Codex, Cursor, Aider, Cline,
OpenHands, DeepSeek Harness, or a plain terminal.

```bash
pip install rsi-bio[data] && pip install openpyxl
rsi-bio beginner 我的数据.xlsx          # 临床医生 / clinicians: guided, no flags
rsi-bio task     data/assay.csv        # the full search, for analysts
python -m rsi_bio.cli proposals data/assay.csv   # the obvious first moves, ranked
```

**Clinicians and medical students: start with [START_HERE.md](START_HERE.md).**
It needs no Python knowledge beyond one `pip install`; it accepts Excel files
with title rows, GBK-encoded Chinese column names and multiple worksheets, asks
two questions, and writes a two-page summary plus a self-contained HTML report
you can print. The technical surface below is unchanged.

---

## Two modes, because there are two ways to improve

| | **Harness mode** (composable) | **Service mode** (autonomous) |
|---|---|---|
| Who proposes | the agent, with its own model | the tool's mutation operators |
| Calls | `rsi_proposals` → `rsi_eval` → repeat | `rsi_plan` → `rsi_run` → `rsi_result` |
| Cost per step | ~1 second | minutes, backgrounded |
| Needs an API key | **no** | no (deterministic proposer) |
| Best for | an agent that already has context and a model | unattended runs, CI, a baseline |

**Harness mode is the point.** The tool is a *verification service*, not another
agent competing for the same context. Nine harnesses can drive it with one
function, and the part it is actually good at — real data, real graders, real
leakage probes — is the part that must be trustworthy.

```python
from rsi_bio.harness.eval_api import rsi_proposals, rsi_eval

p = rsi_proposals("assay.csv")                 # baseline + ranked first moves
ev = rsi_eval(p["proposals"][0]["candidate"], data="assay.csv")
print(ev["score"], ev["feedback"], ev["next_moves"])
```

---

## What makes biomedicine different, and what the tool does about it

| Reality | Design consequence |
|---|---|
| A random split leaks near-duplicate chemistry | Molecular tasks default to **scaffold-disjoint** splits; the reported number is the honest one |
| Labels are often encoded in identifiers (gene names, compound series) | A **blinding probe** re-scores the winner with every entity name removed and **vetoes** a headline score that depends on them |
| Ground truth is expensive and noisy | Every number is tagged `measured` / `curated` / `predicted` / `inferred`; a pipeline that finds signal in **permuted labels** is vetoed |
| Effect sizes beat point estimates | The gate uses a **paired bootstrap** over test rows, then a Šidák correction across generations |
| "Improved" can mean "specialised on the metric and broke everything else" | **Protected tasks** are checked before any promotion |
| Tool layers fail *silently* — success returned, fields dropped | Every tool is invoked on a degenerate input and checked against the fields it declares |
| A perfect score on real labels is a property of the split | AUC ≥ 0.999, or a metric undefined on the slice, is a **veto**, not a win |
| Clinical claims need more than an AUC | Reports refuse to claim clinical validity, and `rsi_result` returns `vetoes` before the score |
| Most self-improvement results are selection of noise | Every run reports a **permutation probe**: how often the gate accepted under a null |

The three probes that write the veto list come from published measurements, not
intuition: agents scored **0.742 named / 0.082 blinded** on a clinical benchmark
(arXiv:2610.36510), an audit found **91 silent tool failures** across 15
biomedical tools (arXiv:2609.26836), and published notebooks reproduce at about
**8.5%** (GigaScience 2023). See [docs/GATE.md](docs/GATE.md#0-promotion-probes-run-before-anything-is-written).

---

## Results on real public data

Seeds are linear baselines, so there is something to climb. All numbers are
reproducible with the commands recorded under `runs/`.

| Task | Data | Split | Baseline → after RSI |
|---|---|---|---|
| BBBP blood-brain barrier | MoleculeNet, 2 050 cmpds | scaffold | AUC 0.8421 → **0.9054** |
| BACE-1 inhibition | MoleculeNet, 1 513 cmpds | scaffold | AUC 0.7887 → **0.8656** |
| ClinVar missense triage | raw ClinVar export, 4 338 variants (3 leaky columns excluded) | gene-disjoint | AUC 0.9350 → **0.9404** |
| ProteinGym BLAT_ECOLX | deep mutational scan, 4 996 variants | protein-disjoint | ρ 0.749 → **0.818** (BLOSUM62-only null: 0.33) |

On BBBP the tool independently raised a veto that most published pipelines would
have missed: a model trained on the `name` column alone reaches AUC 0.76.

### The ClinVar number, and the number it almost was

The raw ClinVar export (`clinvar_variants.csv`, 4 338 rows) ships
`clinical_significance`, the text the label was derived from. Treated as a
generic tabular task, a random forest reads that column and scores a *perfect*
1.0000 AUC on 854 held-out variants — and the tool refuses to report it,
naming the column. Excluding the three non-sequence columns and modelling the
protein change as a sequence gives the honest 0.9350 → **0.9404** above. The
curated biochemical benchmark (`variant_effect`), where features come from the
sequence alone, scores 0.7133 from a linear seed.

To reproduce the honest run:

```bash
python -m rsi_bio.cli task data/raw/clinvar_variants.csv \
  --exclude clinical_significance clinvar_id title \
  --kind protein --smiles-col protein_change --split cluster
```

That is the whole argument for this repository in one comparison: the same file
yields 1.0000 or 0.9404 depending on whether the pipeline notices what it is
reading, and only one of them is a result.

---

## Install

```bash
git clone https://github.com/ww20hust/RSI-in-AI4BioMedicine
cd RSI-in-AI4BioMedicine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[data]"
pip install "rdkit==2025.3.5" biopython
python -m rsi_bio.cli doctor          # checks the sandboxed contract suite
python -m rsi_bio.cli fetch --all     # public datasets, with sha256 provenance
```

`rdkit==2025.3.5` is pinned on purpose: 2026.09 ships a `MurckoDecompose` that
raises `bad any cast`, which silently turns every scaffold-disjoint split into a
random split. See [docs/GOTCHAS.md](docs/GOTCHAS.md) — that file is the record of
every bug in this repository that produced a *wrong number instead of an error*.

---

## Use it from your harness

```bash
# MCP: Claude Code, Cursor, Codex, Cline, Windsurf, Continue, OpenHands, Gemini
python -m rsi_bio.cli mcp        # then point the harness at it (docs/HARNESSES.md)

# standing instructions, rendered per harness from one source
python -m rsi_bio.cli skill claude-code > .claude/skills/rsi-bio/SKILL.md
python -m rsi_bio.cli skill agents-md   > AGENTS.md
python -m rsi_bio.cli skill cursor      > .cursor/rules/rsi-bio.mdc
```

MCP tools: `rsi_eval`, `rsi_proposals`, `rsi_plan`, `rsi_run`, `rsi_wait`,
`rsi_status`, `rsi_result`, `rsi_capabilities`. Every result is bounded to
6 000 characters — a single evaluation log can otherwise evict a context window.

Full integration guide: [docs/HARNESSES.md](docs/HARNESSES.md).

---

## How the gate works

A mutation is promoted only if it passes four checks, in order:

1. **Contract suite** — the fixed substrate still behaves (featurisers finite, no
   silent all-zero blocks, descriptors physically correct).
2. **No regression** on protected tasks — the guard against specialising on the
   steering metric.
3. **Positive, significant effect** — paired bootstrap over test rows.
4. **Corrected α** — Šidák across the comparisons actually made.

The hidden split is evaluated only on accepted nodes, only for reporting, so the
gate cannot overfit it. An LLM judge is never in the acceptance path: it is the
best-documented route to reward hacking. Full rationale, including what is
deliberately withheld from the proposer: [docs/GATE.md](docs/GATE.md).

---

## What this does not do

- **Not a dry-lab replacement.** It ranks hypotheses; it does not validate them.
  No prospective or wet-lab validation is performed.
- **Not a security boundary.** The sandbox stops buggy research code, not
  adversarial code. Do not run untrusted third-party genomes.
- **Not a proof of self-improvement.** The 2026 negative results (editors that
  are not better editors; self-modification statistically equivalent to a frozen
  driver) are why every report ships a permutation probe that can *show* the loop
  is selecting noise.

---

## Layout

```
rsi_bio/
  harness/     the agent-facing surface
    eval_api.py   harness mode: rsi_eval, rsi_proposals
    protocol.py   service mode: plan / run / wait / status / result
    mcp_server.py MCP over stdio, zero required dependencies
    skills.py     one source of instructions, rendered per harness
  core/
    genome.py     typed solution strategy + behaviour descriptors
    task_rsi.py   data + task → inferred task → search → audit → report
    solver.py     genome → predictions, leak-free preprocessing
    evolution.py  the loop: screening sweep, then gated mutation search
    verifier.py   the four-check gate
    archive.py    lineage DAG + MAP-Elites frontier
    sandbox.py    budgeted execution + contract suite
    science.py    FDR scans, leakage probes, evidence classes, vetoes
    probes.py     the four vetoes: identity blinding, tool silence, effective n, perfect score
    readers.py    CSV / Excel / GBK / header-row detection — the file a clinician has
    plain.py      bilingual clinician-facing strings, metric and veto explanations
    plainreport.py  the two-page summary and the self-contained HTML report
    mutation.py   10 typed mutation operators
    featurize.py  molecular / protein / tabular feature blocks
  beginner.py   the guided entry point: questions, plan, run, announce
  preflight.py  "pip install …" instead of a traceback
  bio/         data sources, variant biochemistry, ProteinGym, biomedical tools
docs/          GATE, HARNESSES, SANDBOX, DATA, GOTCHAS, ROADMAP, REFERENCES
START_HERE.md  the clinician's guide (Chinese, with an English section)
tests/         127 tests, each encoding a claim the repository makes
runs/          receipts from real runs (reports + histories, not model weights)
```

---

## Licence

MIT.
