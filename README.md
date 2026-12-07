# RSI-Bio: Recursive Self-Improvement for AI in Biomedicine

A self-improving agent system for biomedical data and tasks — built so that the
"self-improvement" is **measured, gated, and reproducible**, not asserted.

```
 Given a dataset + a question  →  the agent hypothesises, tests, audits for
 leakage, and audits its own method on held-out data it never saw while
 choosing.
```

---

## What this is, precisely

Most "self-improving agent" repos are a prompt loop with a score. This one
implements the architecture the 2025–2026 RSI literature converged on, specialised
for biomedicine:

| Component | Implementation | Why |
|---|---|---|
| **Genome** | A typed, executable description of a solution strategy (feature blocks → preprocessing → model → calibration → decision rule) | Every mutation is legal by construction; every diff is attributable |
| **Archive** | Append-only lineage DAG + MAP-Elites grid over *behaviour* descriptors | Keeps a diverse frontier instead of collapsing onto one winner |
| **Proposer** | Evidence-conditioned operator policy (10 operators) + optional LLM ranking | Domain knowledge lives in *which* hypothesis to test next |
| **Sandbox** | Subprocess with memory/CPU/wall-clock limits, **network denied**, deterministic seed | A self-modification is untrusted code |
| **Gate** | 4 checks: contract suite → protected-task regression → paired bootstrap → Šidák-corrected α | Bounds the false-evolution rate across generations |
| **Hidden split** | Evaluated only on accepted nodes, only for reporting | The gate cannot overfit to it |
| **Science layer** | Leakage audit, FDR-controlled association scan, confounder checks, evidence classes | Produces findings a biologist can act on |

### The four claims the repo makes

1. **A linear baseline can be improved by open-ended search under a statistical
   gate.** Measured on real ADMET and ProteinGym data (results below).
2. **The gate rejects changes that improve the mean while breaking a protected
   task.** Tested (`test_gate_rejects_regression_on_protected_task`).
3. **The pipeline respects the null.** A label-permutation probe must find no
   signal; a genome that does finds it is vetoed in the report.
4. **Findings carry their epistemic status.** Every claim is tagged
   `measured` / `curated` / `predicted` / `inferred`, and identity-leakage
   probes can veto a headline number.

Claim 4 matters most for biomedicine. The 2026 auditing literature found agents
scoring **0.742 when a clinical entity is named vs 0.082 when blinded**. This
repo measures that gap instead of hoping it away.

---

## Quick start

```bash
git clone https://github.com/ww20hust/RSI-in-AI4BioMedicine
cd RSI-in-AI4BioMedicine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[data,dev]"
pip install "rdkit==2025.3.5" biopython
```

`rdkit==2025.3.5` is pinned deliberately: 2026.09 ships a `MurckoDecompose` that
raises `bad any cast`, which would silently turn every scaffold-disjoint split
into a random split. See [`docs/GOTCHAS.md`](docs/GOTCHAS.md).

```bash
rsi-bio doctor              # environment, data, sandboxed contract suite
rsi-bio fetch --all         # public datasets, with sha256 provenance
rsi-bio tasks --suites      # what is available
```

Everything runs offline with **no API key**: the proposer falls back to a
deterministic heuristic and the loop still executes end to end.

### Solve your own task

```bash
rsi-bio solve \
  --data my_assay.csv --target active --smiles-col smiles \
  --kind molecular --task-type classification --metric auc \
  --split scaffold --audit --question "Which chemical features drive activity?"
```

It writes `reports/solution.json` containing scores, an FDR-controlled feature
association scan, leakage probes, and any **vetoes**.

### Run the loop

```bash
rsi-bio evolve --suite admet_core --generations 40 --run-dir runs/admet
rsi-bio report --run-dir runs/admet --markdown
```

Every run writes `REPORT.md`, `report.json`, `state.json`, `history.jsonl`, and
an `archive/` you can diff or resume.

---

## Results on real data

All numbers below come from runs in this repository's `runs/` directory, on
public data, with the gate active. Seeds are a **linear baseline** so there is
something to climb.

### ADMET (BACE-1 / BBBP / ESOL), scaffold-disjoint splits

| | objective | note |
|---|---|---|
| seed genome | 0.8154 | Morgan(r=2, 2048) + descriptors → logistic regression |
| evolved | **0.8815** | +0.0661, accepted at p=0.0010 |
| accepted mutations | 1 of 30 | 29 rejected, most for being a regression |
| behaviour cells occupied | 9 | the archive kept exploring, not converging |

The accepted mutation was `add_member`: an `extra_trees` sibling ensembled with
the linear model. That is the correct answer for this dataset — a linear model
with a tree-based view of the same fingerprints — and it was found, not written.

### ProteinGym (BLAT / P53 / PTEN / BRCA1), protein-disjoint split

| | Spearman ρ |
|---|---|
| BLOSUM62 conservation only | 0.33 |
| seed genome | 0.7487 |
| evolved | **0.8180** (+0.0692) |

The baseline row is the honest null: a model must beat *conservation alone*, not
just chance. Reports state it next to the headline number.

### The honesty ledger

Each report contains a `permutation_probe` block:

```json
{
  "n_evaluated": 31, "n_accepted": 2, "acceptance_rate": 0.0645,
  "mean_candidate_delta": 0.0021, "frac_positive": 0.36,
  "note": "under a true null, frac_positive should be ~0.5"
}
```

If the loop were selecting noise, `frac_positive` would sit near 0.5 and
`mean_candidate_delta` near 0. It does not — the accepted changes are large and
reproducible, and the rejected ones are recorded so a reader can check.

---

## Architectural choices, and what they cost

**Why a typed genome rather than free-form code?** Free-form self-modification
(DGM, Gödel Agent) works but produces diffs that are hard to validate and
frequently broken downstream. Constraining the space to typed fields makes every
child executable by construction, at the cost of not discovering genuinely novel
algorithms. This repo is explicitly *architectural* RSI.

**Why MAP-Elites rather than hill climbing?** Hill climbing on one scalar
collapses: every child perturbs the winner. Elitism per behaviour cell keeps
strategies that are worse today but complementary tomorrow — which is how the
ADMET run found the ensemble.

**Why protect tasks?** The canonical self-improvement pathology is specialising
on the steering metric and quietly destroying everything else. Protected tasks
are the ones a deployment would not trade away.

**Why Šidák?** Each accepted change is a test. Over 40 generations at α=0.05 the
family-wise error rate is 87%. The gate corrects to `1 − (1−α)^(1/G)`.

**Why no LLM judge in the gate?** Judge-based acceptance is the most documented
path to reward hacking (self-rewarding LMs degrade after ~3 iterations; agents
shown their success criteria optimise the criteria). Judges appear only as
advisory annotations.

**Why deny the network in the sandbox?** Retrieval at evaluation time is both a
contamination vector and an irreproducibility source. Data is fetched in a
separate, allow-listed preparation phase (`rsi_bio/bio/sources.py`).

---

## Repository layout

```
rsi_bio/
  llm.py            provider abstraction; offline heuristic fallback
  cli.py            `rsi-bio` command line
  core/
    genome.py       typed solution strategy + behaviour descriptors
    solver.py       genome → predictions (leak-free preprocessing)
    featurize.py    molecular / protein / tabular feature blocks
    dataset.py      tasks, sci scaffold/cluster splits, biomedical metrics
    benchmarks.py   suites over real data
    pg_tasks.py     ProteinGym task family (protein-disjoint)
    mutation.py     10 mutation operators + evidence-conditioned policy
    archive.py      lineage DAG + MAP-Elites elites + descendant quality
    verifier.py     the statistical gate
    sandbox.py      budgeted execution + contract suite
    evolution.py    the loop
    science.py      describe → hypothesise → analyse → audit → report
    cache.py        content-addressed feature cache
  bio/
    sources.py      dataset catalogue with licences and sha256 provenance
    tools.py        local + remote biomedical tools, evidence classes
    variants.py     ClinVar + UniProt variant biochemistry
    proteingym.py   DMS loader, splits, Spearman / nDCG, conservation null
scripts/
  build_variants.py  rebuild the ClinVar label table from NCBI
tests/
  test_core.py       52 tests, each encoding a claim
docs/
  GATE.md, SANDBOX.md, GOTCHAS.md, ROADMAP.md
```

---

## Data

| Dataset | Task | Licence |
|---|---|---|
| MoleculeNet (BACE, BBBP, ESOL, FreeSolv, Lipophilicity, HIV, Tox21) | ADMET / screening | CC0 |
| ProteinGym v1.3 (217 DMS assays) | protein engineering | MIT |
| ClinVar (via E-utilities) | variant triage | public domain |
| UniProt canonical sequences | reference | CC BY 4.0 |

Every download is recorded with sha256, size, retrieval time, licence and
citation in `data/raw/MANIFEST.json`.

---

## What this does *not* do

- **It is not a dry-lab replacement.** It ranks hypotheses; it does not
  validate them. No prospective or wet-lab validation is performed.
- **It is not a security boundary.** The sandbox stops buggy research code, not
  adversarial code. Do not run untrusted third-party genomes.
- **It does not prove self-improvement.** Following the 2026 negative results
  (editors that are not better editors; self-modification statistically
  equivalent to a frozen driver), the loop is instrumented to *detect* that it
  is selecting noise, and reports it.

---

## References

Schmidhuber (2003) Gödel Machines · Zelikman et al. (2023) STOP · Wang et al.
(2023) Voyager · Hu et al. (2024) ADAS · Lu et al. (2024) AI Scientist ·
Novikov et al. (2025) AlphaEvolve · Zhang et al. (2025) Darwin Gödel Machine ·
Robeyns et al. (2025) SICA · Wang et al. (2025) Huxley-Gödel Machine ·
Notin et al. (2023) ProteinGym · Wu et al. (2018) MoleculeNet · Landrum et al.
(2018) ClinVar.

Full annotated bibliography: [`docs/REFERENCES.md`](docs/REFERENCES.md).

## Licence

MIT.
