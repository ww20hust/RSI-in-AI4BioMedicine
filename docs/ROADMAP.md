# Roadmap

This is a living document. Items are ordered by *what limits the system's
scientific value next*, not by what is easiest.

## Done

- [x] Typed genome with 10 mutation operators and behaviour descriptors
- [x] Archive: lineage DAG, MAP-Elites elites, descendant-quality sampling
- [x] Sandboxed execution with budgets, network denial, determinism
- [x] Four-check gate with Šidák correction and paired bootstrap
- [x] Real benchmarks: MoleculeNet ADMET (scaffold-disjoint), ProteinGym
      (protein-disjoint), ClinVar + UniProt variant triage
- [x] Science layer: FDR association scan, identity and permutation leakage
      probes, evidence classes, vetoes
- [x] Content-addressed feature cache (60 s → 0.5 s evaluations)
- [x] Offline heuristic proposer so the loop runs with no API key
- [x] 85 tests, each encoding a claim

## Done — harness integration

- [x] Two modes: harness (agent proposes, tool verifies) and service (tool owns
      the loop)
- [x] MCP server, zero required dependency, bounded outputs
- [x] One instruction source rendered into eight harness formats
- [x] `rsi_wait` that returns under any harness tool timeout
- [x] Task inference from the data, with every inference reported and overridable

## Next: raise the ceiling of what a genome can express

- [ ] **Learned representations.** The current feature blocks are
      fingerprints and physicochemical descriptors. The obvious missing view is
      a pretrained protein/molecule embedding (ESM-C, ChemBERTa) computed once,
      cached, and offered as an *external block* the genome may trust or blend.
      The `external` block type already exists; it needs a producer.
- [ ] **Structure-aware blocks.** AlphaFold DB pLDDT/pTM per residue, and a
      contact-map summary, as features for variant effect. This is where the
      ClinVar task could become clinically interesting.
- [ ] **Per-task genome routing.** One genome rarely wins every endpoint. A
      meta-genome that selects among children per task is a small extension of
      the ensemble mechanism and would likely raise the ADMET objective
      substantially.

## Next: make the science layer answer questions, not just characterise data

- [ ] **Causal checks.** The current confounder handling flags correlated
      structure. Real biomedical value needs at least one interventional
      signal: Mendelian randomisation from GTEx eQTL for a candidate
      gene–trait pair, or a perturbation screen from Replogle.
- [ ] **Structured evidence retrieval.** Europe PMC and OpenTargets are
      reachable and allow-listed; a genome-level knob for *how much* retrieval
      to do would let the loop discover whether evidence retrieval helps, which
      is currently an untested assumption.
- [ ] **Report generation that cites.** Every finding should carry the DOI or
      ClinVar accession that supports it, pulled at analysis time.

## Next: harden the gate

- [ ] **Sequential testing.** Replace per-generation Šidák with an
      alpha-spending schedule or an e-process, which gives valid error control
      while allowing earlier stopping. The current scheme is correct but
      conservative.
- [ ] **Multi-seed evaluation.** The gate currently compares one split. Running
      each candidate on 3 splits and testing the mean delta would cut the
      variance of the decision substantially.
- [ ] **Drift audit against the skill/experience bank.** Not yet applicable
      (there is no persistent skill bank), but it becomes necessary the moment
      accepted genomes start being reused across tasks.

## Next: scale

- [ ] **Parallel evaluation.** Candidates are independent; a worker pool would
      make 200-generation runs routine instead of overnight.
- [ ] **Resumable runs.** `Archive.load` exists; the loop does not yet resume
      from it mid-run.
- [ ] **Full ProteinGym sweep.** 217 assays × position hold-out is the natural
      stress test for whether anything generalises across proteins.

## Explicitly not planned

- **Weight-level self-adaptation (SEAL-style).** Cheaper gains exist in the
  harness, and weight updates are much harder to audit.
- **Free-form code self-modification.** It produces unvalidatable diffs. The
  typed genome is a deliberate constraint, and `docs/GATE.md` explains why.
- **An LLM judge in the acceptance gate.** It is the best-documented route to
  reward hacking.
