# The acceptance gate

A self-modification may replace the incumbent only if it survives four
independent checks. This document states each one, why it exists, and what it
costs.

## Notation

For candidate `c`, incumbent `i`, suite `S` with tasks `t ∈ S`:
`s_t(·)` is the primary score (oriented so higher is better), `n_t` the number of
test rows, `Δ = mean_t(s_t(c) − s_t(i))`.

## 1. Contract gate (hard, no exceptions)

The fixed substrate must pass its own suite, in the sandbox:

- every featuriser returns finite values,
- no block silently returns all-zero rows (a leak disguised as a feature),
- descriptors are physically correct (ethanol MW ≈ 46.07),
- `solve` returns predictions for exactly the test rows,
- the tool layer's invariants hold (BLOSUM62 symmetric, pI in range).

If the substrate is broken, **no measurement is valid**, so the loop halts
rather than reporting. Re-checked every `contract_every` generations.

**Cost:** a broken environment produces no numbers instead of wrong ones.

## 2. Regression gate (hard)

For every protected task `t ∈ P`:

```
s_t(i) − s_t(c) ≤ regression_tol        (default 0.010)
```

Protected tasks are those a deployment would not trade away — solubility in an
ADMET suite, BRCA1 in a protein-engineering suite.

**Why:** the canonical self-improvement pathology is specialising on the
steering metric while destroying everything else. A gate that only looks at the
mean accepts exactly that.

**Cost:** a genuine trade-off (worse at one endpoint, much better at three) is
rejected. That is the intended conservatism.

## 3. Improvement gate (statistical)

Two conditions:

```
Δ ≥ min_improvement                                   (default 0.002)
p < α_corrected
```

where `p` comes from a **paired bootstrap over test rows**: for each row, did the
candidate get it right and the incumbent wrong (classification) or reduce its
squared error (regression)? Resampling those paired differences 2000× gives a
p-value with no distributional assumption.

When per-row predictions are unavailable, the fallback is a **sign-flip
permutation test over per-task deltas** — valid at n=3 tasks, unlike a t-test.
The report records which test was used (`p_combine`).

**Cost:** requires storing per-row predictions for the incumbent, which is why
`eval_all_tasks_with_predictions=True` is the default.

## 4. Online false-evolution control (Šidák)

Each accepted change is a hypothesis test. Over `G` generations at level α the
family-wise error rate under a global null is `1 − (1−α)^G`:

| G | α=0.05 |
|---:|---:|
| 10 | 40% |
| 20 | 64% |
| 50 | 92% |

So each candidate is tested at

```
α_k = 1 − (1 − α_target)^(1 / (G − k))          (Šidák)
```

with `α_target = 0.05` and `G − k` the remaining generations. A candidate that
clears 0.05 but not `α_k` is marked **`rejected_marginal`** and *kept in the
archive* — visible, not dropped, because marginal results that later replicate
are how science actually progresses.

**Cost:** later generations face a stricter bar; the first changes are easiest to
accept. This is the correct ordering — early high-confidence gains compound.

## What the gate deliberately cannot see

| Withheld | Rationale |
|---|---|
| Hidden split | The gate scores steering only; hidden is computed for accepted nodes at report time. Otherwise the gate overfits it. |
| Test labels | Passed only to the bootstrap as paired outcomes, never to the proposer. |
| Verifier source | The proposer receives `Feedback`, a curated subset. Agents shown their success criteria optimise the criteria (Huang et al. 2026). |
| An LLM judge | Judge-based acceptance is the most documented path to reward hacking. Judges appear as advisory annotations only. |

## Reading a run

`REPORT.md` gives, per run:

- **seed → best objective** and the accepted lineage with diffs,
- **steering → hidden** generalisation (a large gap is the primary
  overfitting alarm),
- **`permutation_probe`**: acceptance rate and `frac_positive`. Under a true
  null these sit at ~α and ~0.5. They do not.
- **behaviour cells occupied**: if this stays at 1 the search collapsed.

If `frac_positive ≈ 0.5` and `mean_candidate_delta ≈ 0` while the loop reports
improvement, the loop is selecting noise. That is what this block is for.
