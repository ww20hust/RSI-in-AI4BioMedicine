"""Probes are the part of the gate that can say *no*.

Each test here encodes a specific failure someone has published a number for:

* identity leakage (0.742 named / 0.082 blinded, arXiv:2610.36510),
* silent tool failures (91 across 15 tools, arXiv:2609.26836),
* comparative claims from undersized test sets,
* the perfect score on real labels.

The probes are worthless if they only trigger on data written to trigger them,
so the last section runs them against the real benchmarks and asserts they do
*not* fire — a false veto on BBBP would train users to ignore verdicts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsi_bio.core.dataset import Dataset, Split, Task
from rsi_bio.core.genome import FeatureSpec, Genome, seed_genome
from rsi_bio.core.probes import (PLUMBING_OPS, TOOL_CONTRACTS, effective_n_floor,
                                 identity_blinding, label_restatement,
                                 run_all_probes, suspiciously_perfect,
                                 tier_drift, tool_silence_check)

#: What an agent actually tries on a tabular task: a tree reads ordinal codes,
#: so it is the model that can exploit a factorised identifier column.
TABULAR = Genome(features=(FeatureSpec("tabular", {}),), model="random_forest",
                 scaler="none")


def _ds(frame: pd.DataFrame, y, *, n_test: int = 120, metric: str = "auc") -> Dataset:
    """A dataset whose test slice holds both classes, like a real split."""
    n = len(frame)
    y = np.asarray(y)
    rng = np.random.default_rng(0)
    # Shuffle so a contiguous slice is not a single class block.
    order = rng.permutation(n)
    y = y[order]
    frame = frame.iloc[order].reset_index(drop=True)
    return Dataset(
        task=Task(task_id="t", name="t", kind="tabular", target="y", metric=metric,
                  task_type="classification"),
        frame=frame, y=y,
        split=Split(train=np.arange(n - n_test - 60),
                    val=np.arange(n - n_test - 60, n - n_test),
                    test=np.arange(n - n_test, n)),
    )


# --------------------------------------------------------------------------
# Identity blinding
# --------------------------------------------------------------------------

def test_identity_blinding_vetoes_a_model_that_reads_the_identifier():
    """The exact published failure: label recoverable from the entity name."""
    rng = np.random.default_rng(0)
    n = 600
    # The label is a property of *which compound* it is, so it survives the
    # shuffle inside ``_ds``. Tying it to row position would not.
    compound = [f"CMPD-{i % 25:03d}" for i in range(n)]
    frame = pd.DataFrame({"compound": compound, "noise": rng.normal(size=n)})
    y = [1 if int(c.split("-")[1]) < 12 else 0 for c in compound]
    v = identity_blinding(_ds(frame, y), TABULAR)
    assert v.blocking, v.statement
    assert v.measurement["harmful_drop"] > 0.15
    assert "identifier" in v.statement


def test_identity_blinding_passes_when_signal_is_real():
    """A continuous feature carries the label; the identifier is decoration."""
    rng = np.random.default_rng(1)
    n = 600
    x = rng.normal(size=n)
    frame = pd.DataFrame({"compound": [f"CMPD-{i % 30:03d}" for i in range(n)],
                          "x": x})
    y = (x > 0.3).astype(int)
    v = identity_blinding(_ds(frame, y), TABULAR)
    assert v.passed, v.statement


def test_identity_blinding_skips_genomes_that_never_read_the_frame():
    """A molecular genome cannot see the identifier column. Say so, don't fail."""
    frame = pd.DataFrame({"compound": ["a", "b"], "x": [1.0, 2.0]})
    ds = _ds(frame, [0, 1], n_test=1)
    v = identity_blinding(ds, seed_genome("molecular"))
    assert v.passed and "structurally excluded" in v.statement


def test_identity_blinding_ignores_numeric_columns_named_like_identities():
    """``protein`` can be a measurement; blinding it would invent a collapse."""
    rng = np.random.default_rng(2)
    n = 300
    frame = pd.DataFrame({"protein": rng.normal(size=n),
                          "x": rng.normal(size=n)})
    y = (frame["x"] > 0.5).astype(int).to_numpy()
    v = identity_blinding(_ds(frame, y), TABULAR)
    assert v.measurement.get("columns_blinded", []) == []


# --------------------------------------------------------------------------
# Tool silence
# --------------------------------------------------------------------------

def test_tool_silence_passes_on_the_shipped_tools():
    v = tool_silence_check()
    assert v.passed, v.statement
    assert v.measurement["tool_calls_checked"] == 2 * len(TOOL_CONTRACTS)


def test_empty_sequence_keeps_the_full_schema():
    """This was a real bug: ``protein_properties("")`` returned only ``length``."""
    from rsi_bio.bio.tools import protein_properties

    out = protein_properties("")
    assert set(out) >= set(TOOL_CONTRACTS["protein_properties"])
    assert all(float(x) == float(x) for x in out.values())


def test_bad_amino_acid_keeps_the_same_schema_as_a_valid_one():
    from rsi_bio.bio.tools import substitution_effect

    assert set(substitution_effect("*", "A")) == set(substitution_effect("A", "V"))


# --------------------------------------------------------------------------
# Effective n
# --------------------------------------------------------------------------

def test_small_test_set_cannot_support_a_comparative_claim():
    frame = pd.DataFrame({"x": np.arange(100.0)})
    y = np.tile([0, 1], 50)
    v = effective_n_floor(_ds(frame, y, n_test=20))
    assert not v.passed
    assert "not distinguishable from noise" in v.statement or v.severity == "veto"


def test_tiny_test_set_is_a_veto_not_a_warning():
    frame = pd.DataFrame({"x": np.arange(100.0)})
    y = np.tile([0, 1], 50)
    v = effective_n_floor(_ds(frame, y, n_test=15))
    assert v.blocking
    assert v.measurement["min_detectable_effect"] > 0.1


def test_adequate_test_set_passes():
    frame = pd.DataFrame({"x": np.arange(400.0)})
    y = np.tile([0, 1], 200)
    v = effective_n_floor(_ds(frame, y, n_test=200))
    assert v.passed


# --------------------------------------------------------------------------
# Perfect score
# --------------------------------------------------------------------------

def test_perfect_score_is_vetoed_on_a_large_test_set():
    n = 400
    x = np.arange(n, dtype=float)
    frame = pd.DataFrame({"x": x})
    # Feature is a monotone function of the label: an honest model scores 1.0.
    y = (x > n / 2).astype(int)
    v = suspiciously_perfect(_ds(frame, y, n_test=120), TABULAR)
    assert v.blocking
    assert "duplicate rows" in v.statement


def test_perfect_score_on_a_tiny_test_set_is_only_a_warning():
    n = 60
    x = np.arange(n, dtype=float)
    y = (x > n / 2).astype(int)
    v = suspiciously_perfect(_ds(pd.DataFrame({"x": x}), y, n_test=20), TABULAR)
    assert not v.blocking


# --------------------------------------------------------------------------
# Tier drift
# --------------------------------------------------------------------------

def test_all_plumbing_gain_is_flagged():
    hist = [{"op": "change_preproc", "accepted": True, "delta": 0.05},
            {"op": "add_calibration", "accepted": True, "delta": 0.03}]
    v = tier_drift(hist)
    assert not v.passed
    assert v.measurement["share_of_gain_from_plumbing"] == pytest.approx(1.0)


def test_mechanism_gain_is_not_flagged():
    hist = [{"op": "add_block", "accepted": True, "delta": 0.06},
            {"op": "swap_model", "accepted": True, "delta": 0.04}]
    v = tier_drift(hist)
    assert v.passed
    assert v.measurement["share_of_gain_from_mechanism"] == pytest.approx(1.0)


def test_rejected_changes_do_not_count_towards_drift():
    hist = [{"op": "change_preproc", "accepted": False, "delta": 0.5},
            {"op": "add_block", "accepted": True, "delta": 0.02}]
    v = tier_drift(hist)
    assert v.passed


# --------------------------------------------------------------------------
# Runner contract
# --------------------------------------------------------------------------

def test_run_all_probes_reports_every_probe_and_a_single_veto_list():
    rng = np.random.default_rng(3)
    n = 600
    compound = [f"CMPD-{i % 20:03d}" for i in range(n)]
    frame = pd.DataFrame({"compound": compound, "x": rng.normal(size=n)})
    y = [1 if int(c.split("-")[1]) < 9 else 0 for c in compound]
    out = run_all_probes(_ds(frame, y), TABULAR,
                         history=[{"op": "add_block", "accepted": True, "delta": 0.01}])
    for name in ("tool_silence", "effective_n", "label_restatement",
                 "identity_blinding", "perfect_score", "tier_drift"):
        assert name in out["verdicts"], name
    assert out["blocked"]
    assert len(out["vetoes"]) == len(set(out["vetoes"]))


# --------------------------------------------------------------------------
# No false positives on real data
# --------------------------------------------------------------------------

@pytest.mark.parametrize("task_id,path,exclude", [
    ("bace", "data/raw/bace.csv", None),
    ("bbbp", "data/raw/BBBP.csv", None),
    # The raw ClinVar export carries ``clinical_significance``, the text the
    # label was derived from. It is a genuine leak in the source file, and
    # ``label_restatement`` is supposed to fire on it — see the test below.
    ("clinvar_raw", "data/raw/clinvar_variants.csv", ["clinical_significance"]),
])
def test_probes_do_not_veto_real_benchmarks(task_id, path, exclude):
    """A probe that fires on every real dataset teaches users to ignore it."""
    from pathlib import Path

    if not Path(path).exists():
        pytest.skip(f"{path} not downloaded; run `rsi-bio fetch --all`")

    from rsi_bio.core.dataset import load_csv_task
    from rsi_bio.core.solver import solve
    from rsi_bio.core.task_rsi import infer_task

    inf = infer_task(path, exclude=exclude)
    ds = load_csv_task(inf.task, data_root="/")
    g = seed_genome(ds.task.kind)
    solve(g, ds)  # must execute at all before its verdict means anything
    out = run_all_probes(ds, g)
    assert not out["blocked"], out["vetoes"]


def test_label_restatement_catches_the_raw_clinvar_leak():
    """The label and the text it was derived from are both columns."""
    from pathlib import Path

    path = "data/raw/clinvar_variants.csv"
    if not Path(path).exists():
        pytest.skip("ClinVar not downloaded")

    from rsi_bio.core.dataset import load_csv_task
    from rsi_bio.core.probes import label_restatement
    from rsi_bio.core.task_rsi import infer_task

    ds = load_csv_task(infer_task(path).task, data_root="/")
    v = label_restatement(ds)
    assert v.blocking
    assert "clinical_significance" in v.statement


def test_label_restatement_does_not_fire_on_a_continuous_feature():
    """A real predictor correlates with the label; it does not restate it."""
    rng = np.random.default_rng(4)
    n = 400
    x = rng.normal(size=n)
    frame = pd.DataFrame({"x": x, "cohort": rng.choice(["a", "b", "c"], size=n)})
    y = (x + rng.normal(0, 0.5, n) > 0).astype(int)
    v = label_restatement(_ds(frame, y))
    assert v.passed, v.statement


def test_exclude_removes_the_column_from_modelling(tmp_path):
    """The advice in the veto message has to be executable."""
    from rsi_bio.core.dataset import load_csv_task
    from rsi_bio.core.task_rsi import infer_task

    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"answer": rng.choice(["yes", "no"], size=200),
                          "x": rng.normal(size=200)})
    frame["y"] = (frame["answer"] == "yes").astype(int)
    p = tmp_path / "leaky.csv"
    frame.to_csv(p, index=False)

    ds = load_csv_task(infer_task(p, target="y", exclude=["answer"]).task,
                       data_root="/")
    assert "answer" not in ds.frame.columns
    assert "answer" not in ds.feature_frame().columns
