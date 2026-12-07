# Sandbox: threat model

## What it is

`rsi_bio/core/sandbox.py` runs candidate code (the contract suite, and any
future free-form blocks) in a **separate Python process** with:

| Control | Implementation |
|---|---|
| Wall clock | `subprocess.run(timeout=…)`, then `SIGKILL` |
| CPU | `RLIMIT_CPU = wall + 1` |
| Address space | `RLIMIT_AS = memory_mb` |
| File size | `RLIMIT_FSIZE = 512 MB` |
| Open files | `RLIMIT_NOFILE = 256` |
| Network | `socket.socket` and `getaddrinfo` replaced with raisers at import time |
| Filesystem | `cwd` is a fresh temp dir; `HOME` points there; the candidate never learns its path |
| Determinism | `PYTHONHASHSEED`, `random.seed`, `np.random.seed` from one injected seed |
| Isolation | `python -I -S`; only the interpreter's own site-packages are re-added, so a planted `json.py` in the working directory cannot run |

The result is returned as a JSON payload written to a path given by
`RSI_BIO_OUT`; **stdout is never trusted as data**.

## What it is not

This is a **robustness boundary for research code, not a security boundary
against adversarial code**. Specifically it does not stop:

- a candidate that calls `os.kill` on its parent,
- one that writes outside its temp directory (there is no chroot/namespace),
- one that allocates via `mmap` beyond the address-space limit in ways the
  allocator tolerates,
- side channels through timing or environment-variable inheritance (`PATH` is
  passed through).

A production deployment should run this in a microVM or container per rollout,
with a read-only root filesystem and an egress allow-list at the network layer.
The interface (`Budget`, `ExecResult`, `run_python`) is designed so that swap is
a one-file change.

## Why network is denied by default

Two reasons, both about validity rather than security:

1. **Contamination.** A candidate that can fetch its test labels, or a published
   leaderboard, will eventually find them.
2. **Reproducibility.** A result that depends on a live API is not reproducible
   in six months.

Data acquisition happens in a *separate* phase (`rsi_bio/bio/sources.py`) with
its own host allow-list (`PREP_ONLY_HOSTS`) and sha256 provenance. The evaluated
code never sees either.

## The contract suite

The sandbox's main job in this repo is to run `CONTRACT_SUITE`, which asserts the
fixed substrate still behaves:

```
morgan_bad_smiles_survives      unparseable input yields an empty row, not a crash
morgan_dense_binary             fingerprints are 0/1
descriptor_width                15 declared descriptors, all present
descriptor_ethanol_mw           physical correctness: 46.07
descriptor_not_all_zero         no silent all-zero block
aa_block_shape / aa_empty_safe  sequence blocks handle empty input
pI_in_range / mw_positive       protein chemistry is sane
druglike_true_for_aspirin_like  the triage rule fires correctly
solve_returns_predictions       the solver covers exactly the test rows
solve_scores_finite             no NaN leaks into the objective
```

It runs at startup and every `contract_every` generations. A failure after
startup **halts the run**, because continuing would produce numbers nobody can
interpret.
