"""RSI-Bio: recursive self-improvement for AI in biomedicine.

The package is organised in five layers, each independently testable:

    rsi_bio.llm         LLM access with an offline fallback (no key required)
    rsi_bio.bio         biomedical tool + data layer (UniProt, PDB, ChEMBL, ...)
    rsi_bio.benchmarks  executable benchmarks with real public data
    rsi_bio.core        the agent genome, memory, skills, sandbox, verifiers
    rsi_bio.evolution   the recursive self-improvement loop (archive + gates)

The scientific claim this repo makes is narrow and testable:

    A self-modifying agent improves on held-out biomedical benchmarks only when
    every self-modification is (a) executed in a sandbox, (b) scored by a
    verifier on data the mutation never saw, and (c) retained only if it beats
    the incumbent without regressing any protected suite.

Everything else in the repo exists to make that claim observable.
"""

__version__ = "0.1.0"
