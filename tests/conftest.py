"""Shared fixtures.

A fresh clone has no downloaded data, and CI may have no network.  Rather than
fail — or, worse, silently pass — tests that need real data are **skipped with a
reason**, so `pytest -q` is always a truthful signal:

    before `rsi-bio fetch`:  some tests skipped, no failures
    after  `rsi-bio fetch`:  everything runs

This is deliberate.  A test suite that quietly weakens itself on a clean machine
is how benchmark repos come to report numbers nobody can reproduce.
"""

from __future__ import annotations

from pathlib import Path

import pytest

RAW = Path("data/raw")
PROTEINGYM = RAW / "proteingym" / "DMS_ProteinGym_substitutions"

MOLECULENET_FILES = {
    "bace": RAW / "bace.csv",
    "bbbp": RAW / "BBBP.csv",
    "esol": RAW / "delaney-processed.csv",
    "freesolv": RAW / "SAMPL.csv",
    "lipophilicity": RAW / "Lipophilicity.csv",
    "hiv": RAW / "HIV.csv",
    "tox21": RAW / "tox21.csv.gz",
}


def have(task_id: str) -> bool:
    f = MOLECULENET_FILES.get(task_id)
    return bool(f and f.exists())


def needs(*task_ids: str):
    """Skip the calling test unless every named dataset is on disk."""
    missing = [t for t in task_ids if not have(t)]
    return pytest.mark.skipif(
        bool(missing),
        reason=f"dataset not downloaded ({', '.join(missing)}); run `rsi-bio fetch --all`",
    )


def needs_proteingym():
    present = PROTEINGYM.exists() and any(PROTEINGYM.glob("*.csv"))
    return pytest.mark.skipif(
        not present,
        reason="ProteinGym not downloaded; see docs/DATA.md",
    )
