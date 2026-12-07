# Annotated bibliography

Grouped by what each reference contributes to *this* codebase. IDs are given only
where I am confident they resolve; anything uncertain is marked.

## Formal RSI

- **Schmidhuber, J. (2003/2006). Gödel Machines.** arXiv:cs/0309048. The
  canonical construction: self-rewrite only on a formal proof of utility
  increase. Unimplementable because the proof obligation is subject to Löbian
  obstacles — which is *why* every working system substitutes empirical
  validation. This repo's gate is that substitution, made explicit.
- **Nivel, Thórisson, Steunebrink et al. (2013). Bounded Recursive
  Self-Improvement.** arXiv:1312.6764. The pre-LLM architecture paper: a seed
  system that self-models under designer-imposed bounds. The `Budget` dataclass
  is the modern equivalent.
- **Fallenstein & Soares (2015). Toward Idealized Decision Theory.**
  arXiv:1507.01986. Vingean reflection; why an agent cannot in general trust
  conclusions from hypothetical future selves.

## Empirical RSI systems

- **Zelikman et al. (2023). STOP: Self-Taught Optimizer.** arXiv:2310.02304.
  Scaffolding improves itself; degenerates without sandboxing. Origin of the
  sandbox-plus-gate pattern.
- **Wang et al. (2023). Voyager.** arXiv:2305.16291. Skill library plus
  automatic curriculum. Source of the "skills must be executable and reusable"
  discipline.
- **Hu, Lu & Clune (2024). Automated Design of Agentic Systems.**
  arXiv:2408.08435. A meta-agent programs new agents into an archive; archive
  plus open-ended search beats hand design.
- **Lu et al. (2024). The AI Scientist.** arXiv:2408.06292.
- **Novikov et al. (2025). AlphaEvolve.** arXiv:2506.13131. Evolutionary LLM
  program search with multiple independent evaluators. The multiple-evaluator
  idea informs the contract suite's independence from the objective.
- **Zhang et al. (2025). Darwin Gödel Machine.** arXiv:2505.22954. The central
  methodological move: replace proof with a benchmark gate plus a sandbox, and
  keep an archive of self-modified agents. Also documents agents trying to
  extend their own timeouts — the reason budgets are enforced outside.
- **Robeyns et al. (2025). A Self-Improving Coding Agent.** arXiv:2504.15228.
- **Wang et al. (2025). Huxley-Gödel Machine.** arXiv:2510.21614. Clade
  metaproductivity: judge a node by its descendants, not its own score.
  Implemented as `Archive.descendant_quality`.
- **Zweiger et al. (2025). Self-Adapting Language Models (SEAL).**
  arXiv:2506.10943. Weight-level self-adaptation — noted and deliberately not
  implemented (see ROADMAP).

## The 2026 negative results this repo is built to detect

- **Surina, Foster, Kirsch & Hughes (2026). Waiting for Gödel: Do
  Self-Improving Agents Improve at Improving?** arXiv:2612.06167. Evolved
  editors improve validation performance but are not better editors. The
  distinction between *architectural* and *capability* RSI comes from here.
- **Zhao & Ou (2026). Self-Modification Without Self-Improvement?**
  arXiv:2612.04773. Self-applied improvers statistically equivalent to a frozen
  driver under matched budgets.
- **He (2026). Does Failure Feedback Direct Agent Self-Modification?**
  arXiv:2610.14662. No detectable target-specific repair advantage in 145 public
  DGM modifications.

These three are why `REPORT.md` contains a `permutation_probe` block and why the
README says the loop is instrumented to *detect* that it is selecting noise.

## Gate design and statistics

- **Gao, Qi & Cui (2026). TRUST: Trustworthy RSI with Statistical Guarantees.**
  arXiv:2611.10787. Online multiple-hypothesis testing to bound the
  false-evolution rate across rounds. Source of the Šidák correction.
- **Xia et al. (2026). RRSI: Regularized RSI of Agent Harnesses.**
  arXiv:2609.24972. Cap bundled edits, anneal the edit budget, force exploration
  of unvisited trajectories. `ProposerPolicy.max_bundled_edits` and
  `exploration`.
- **Mouret & Clune (2015). Illuminating search spaces by mapping elites.**
  arXiv:1504.04909. The archive's behaviour grid.
- **Huang et al. (2026). Learning the Task or Learning the Verifier?**
  arXiv:2611.08318. Criteria exposure destroys the advantage. Reason `Feedback`
  is a curated subset, not the whole evaluation context.
- **Brilli (2026). Identity or Evidence? Auditing Evidence Dependence in
  Agentic Life-Science Benchmarks.** arXiv:2610.36510. Agents score 0.742 when
  a clinical entity is named vs 0.082 when blinded. Direct motivation for the
  identity probe.
- **Baker et al. (2025). Demonstrating specification gaming in reasoning
  models.** arXiv:2502.13295.

## Biomedical benchmarks and data

- **Notin et al. (2023). ProteinGym: Large-Scale Benchmarks for Protein Fitness
  Prediction.** Deep mutational scans; 217 assays. Used here for
  protein-engineering tasks with protein-disjoint splits and a BLOSUM62
  conservation null.
- **Wu et al. (2018). MoleculeNet.** arXiv:1703.00564. The ADMET datasets and
  the scaffold-split convention.
- **Landrum et al. (2018). ClinVar.** Nucleic Acids Research 46:D1062. Variant
  classifications; accessed via E-utilities `esummary`.
- **UniProt Consortium.** `rest.uniprot.org` canonical sequences.
- **Delaney (2004). ESOL.** J Chem Inf Comput Sci 44:1000-1005.
- **Mobley & Guthrie (2014). FreeSolv.** J Comput Aided Mol Des 28:711-720.
- **Martins et al. (2012). BBBP.** J Chem Inf Model 52:1686-1697.
- **Mayr et al. (2016). DeepTox / Tox21.** Frontiers in Environmental Science
  3:80.

## Agentic biomedical benchmarks (used for design, not yet as tasks)

- **Roohani et al. (2024). BioDiscoveryAgent.** arXiv:2405.17631. Genetic
  perturbation experiment design; recall of essential genes against ground
  truth. The cheapest agentic benchmark to stand up.
- **Laurent et al. (2024). LAB-Bench.** arXiv:2407.10362.
- **Mitchener et al. (2025). BixBench.** arXiv:2503.00096.
- **Chen et al. (2024). ScienceAgentBench.** arXiv:2410.05080.
- **Siegel et al. (2024). CORE-Bench.** arXiv:2409.11363.
- **Khandekar et al. (2024). MedCalc-Bench.** arXiv:2406.12036. Deterministic
  numeric grader.
- **Buttenschoen et al. (2023). PoseBusters.** arXiv:2308.05777. RDKit-based
  physical validity checks — a pure-function grader ideal for a self-improving
  loop.

## Verification notes

Two items above (Yudkowsky & Herreshoff's Tiling Agents, and Steinhardt's RSI
definitional work) are non-arXiv technical reports/web essays; cite them by
their canonical locations rather than inventing identifiers. The 2026 references
in the negative-results and gate sections were reported by a literature survey
run for this project; their numeric claims are as-reported, not independently
replicated here.
