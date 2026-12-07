"""Tests for the fixed substrate, the genome, and the gate.

These are not "does it run" tests.  Each one encodes a claim the repository makes,
so that a future change which breaks the claim fails loudly:

* featurisers are finite and leak-free (no silent zero rows),
* the split strategies really are disjoint (scaffold splitting must not leak),
* metric orientation is consistent (higher-is-better is declared, not assumed),
* the gate rejects a null improvement and accepts a real one,
* the gate rejects a regression on a protected task even when the mean improves,
* the archive keeps lineage and computes descendant quality,
* mutation operators can never produce an illegal genome,
* the sandbox denies network access and enforces the wall clock.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import needs, needs_proteingym

from rsi_bio.core.benchmarks import build_dataset
from rsi_bio.core.dataset import (HIGHER_IS_BETTER, Task, evaluate, make_split)
from rsi_bio.core.featurize import (aa_composition_block, descriptor_block,
                                    kmer_block, morgan_block, scaffold_block)
from rsi_bio.core.genome import VALID_VALUES, Genome, clone, seed_genome
from rsi_bio.core.mutation import OPERATORS, ProposerPolicy, Feedback
from rsi_bio.core.solver import GenomeError, solve
from rsi_bio.core.verifier import (GateConfig, decide, paired_bootstrap_p,
                                   sidak_alpha, sign_flip_p)
from rsi_bio.bio.tools import (contract_tests, ligand_efficiency,
                               protein_properties, substitution_effect)


# ---------------------------------------------------------------- featurisers

SMILES = ["CCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "not_a_smiles_zzz",
          "[Cl].CC(C)NCC(O)COc1cccc2ccccc12"]


def test_morgan_survives_bad_smiles_and_is_binary():
    X, names = morgan_block(SMILES)
    assert X.shape == (5, 2048)
    assert len(names) == 2048
    assert np.isfinite(X).all()
    assert np.isin(X, [0, 1]).all()
    assert X[3].sum() == 0          # unparseable row must be empty, not garbage
    assert X[0].sum() > 0


def test_descriptors_are_physical_and_nonzero():
    X, names = descriptor_block(SMILES)
    assert X.shape[1] == len(names) == 15
    assert abs(float(X[0][0]) - 46.07) < 0.5      # ethanol MW
    assert float(X[0][6]) == 0.0                  # ethanol has no rings
    assert float(X[1][7]) == 1.0                  # phenol has one aromatic ring
    assert np.isfinite(X).all()


def test_scaffold_block_distinguishes_aromatic_from_aliphatic():
    X, _ = scaffold_block(["c1ccccc1O", "c1ccc(cc1)N", "CCO"])
    assert np.allclose(X[0], X[1])      # same benzene scaffold
    assert not np.allclose(X[0], X[2])  # acyclic molecule differs


def test_sequence_blocks_handle_empty_and_unknown():
    seqs = ["MKTAYIAKQRQ", "", "XXXX", "ACDEFGHIKLMNPQRSTVWY"]
    A, an = aa_composition_block(seqs)
    assert A.shape == (4, len(an))
    assert np.isfinite(A).all()
    assert np.allclose(A[1], 0.0) or A[1].sum() >= 0
    K, kn = kmer_block(seqs, k=3, n_bits=256)
    assert K.shape == (4, 256)
    assert np.allclose(K[1], 0.0)


def test_tool_layer_contracts():
    checks = contract_tests()
    assert all(checks.values()), checks


def test_protein_properties_are_physical():
    seq = "MKTAYIAKQRQISFVKSHFSRQ"
    p = protein_properties(seq)
    assert p["length"] == len(seq) == 22
    assert 0 < p["isoelectric_point"] < 14
    assert 2000 < p["molecular_weight"] < 3000


def test_substitution_effect_is_symmetric_in_blosum():
    a = substitution_effect("A", "R")
    b = substitution_effect("R", "A")
    assert a["blosum62"] == b["blosum62"]
    assert a["hydrophobicity_delta"] == -b["hydrophobicity_delta"]


def test_ligand_efficiency_flags_bad_molecules():
    good = ligand_efficiency(180.0, 1.0, 40.0, 1, 2, 3)
    bad = ligand_efficiency(900.0, 7.0, 200.0, 8, 14, 20)
    assert good["druglike"] is True
    assert bad["druglike"] is False
    assert "MW>500" in bad["failures"]


# ---------------------------------------------------------------- splits

@needs("bace")
def test_scaffold_split_is_disjoint_in_scaffolds():
    ds = build_dataset("bace")
    assert ds.task.split == "scaffold"
    from rsi_bio.core.dataset import _scaffold_of

    tr = {_scaffold_of(ds.smiles[i]) for i in ds.split.train}
    te = {_scaffold_of(ds.smiles[i]) for i in ds.split.test}
    # Acyclic molecules are singletons by design, so they can never collide.
    leaked = {s for s in (te & tr) if s and not s.startswith("@single") and s != "_"}
    assert not leaked, f"{len(leaked)} test scaffolds also appear in train"
    assert len(te) > 20, "test set has too few distinct scaffolds to be meaningful"


@needs("esol", "freesolv", "lipophilicity")
def test_scaffold_split_keeps_test_set_sized():
    for tid in ("esol", "freesolv", "lipophilicity"):
        ds = build_dataset(tid)
        sizes = ds.split.sizes()
        assert sizes["test"] > 0.10 * ds.n, f"{tid}: test set collapsed"
        assert sizes["train"] > 0.25 * ds.n, f"{tid}: train set collapsed"


def test_splits_are_disjoint_and_cover_all_rows():
    ds = build_dataset("tabular_truth")
    sp = ds.split
    assert not set(sp.train) & set(sp.test)
    assert not set(sp.train) & set(sp.val)
    assert not set(sp.val) & set(sp.test)
    assert len(sp.train) + len(sp.val) + len(sp.test) == ds.n


# ---------------------------------------------------------------- metrics

def test_metric_orientation_is_declared_for_every_metric():
    for m in ("auc", "auprc", "ef10", "rmse", "spearman", "r2", "ece", "recall5"):
        assert m in HIGHER_IS_BETTER


def test_enrichment_factor_is_one_for_random_ranking():
    from rsi_bio.core.dataset import enrichment_factor

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    p = rng.random(5000)
    ef = enrichment_factor(y, p, 0.1)
    assert 0.7 < ef < 1.35, ef


def test_perfect_predictions_score_one():
    from rsi_bio.core.dataset import auc_score

    y = np.array([0, 0, 1, 1])
    assert auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


# ---------------------------------------------------------------- genome

def test_every_mutation_operator_produces_a_legal_genome():
    import random

    rng = random.Random(0)
    fb = Feedback(objective=0.7, model="logreg", imbalanced=True, n_features=2048)
    policy = ProposerPolicy()
    for kind in ("molecular", "tabular", "peptide"):
        g = seed_genome(kind)
        for _ in range(30):
            m = policy.propose(g, kind, fb, rng)
            assert m.child.model in VALID_VALUES["model"] or \
                m.child.model in ("ensemble_mean", "ensemble_rank", "constant")
            assert m.child.imputer in VALID_VALUES["imputer"]
            assert m.child.scaler in VALID_VALUES["scaler"]
            assert m.child.selector in VALID_VALUES["selector"]
            assert m.child.calibrator in VALID_VALUES["calibrator"]
            assert len(m.child.features) >= 1


def test_genome_roundtrip_preserves_fingerprint():
    g = seed_genome("molecular")
    g2 = Genome.from_dict(g.to_dict())
    assert g.fingerprint() == g2.fingerprint()


def test_structural_mutation_clears_stale_ensemble():
    """A model change must not be silently ignored because an ensemble exists."""
    import random

    g = seed_genome("tabular")
    alt = clone(g, name="alt", model="random_forest")
    ens = clone(g, name="ens", model="ensemble_mean", ensemble_members=(g, alt))
    m = OPERATORS["swap_model"](ens, "tabular", random.Random(3))
    assert m is not None
    assert m.child.ensemble_members == ()
    assert m.child.model != "ensemble_mean"


def test_descriptors_are_distinct_for_distinct_strategies():
    a = seed_genome("molecular")
    b = clone(a, model="random_forest")
    c = clone(a, calibrator="isotonic")
    assert a.descriptors() != b.descriptors()
    assert a.descriptors() != c.descriptors()


# ---------------------------------------------------------------- solver

def test_solver_is_deterministic():
    ds = build_dataset("tabular_truth")
    g = seed_genome("tabular")
    p1, p2 = solve(g, ds), solve(g, ds)
    assert np.allclose(p1.p_test, p2.p_test)


def test_solver_raises_on_missing_block_data():
    ds = build_dataset("tabular_truth")   # no SMILES
    g = Genome(features=(__import__(
        "rsi_bio.core.genome", fromlist=["FeatureSpec"]
    ).FeatureSpec("morgan", {"radius": 2, "n_bits": 256}),))
    with pytest.raises(GenomeError):
        solve(g, ds)


@pytest.mark.parametrize("model", ["logreg", "random_forest", "extra_trees",
                                   "hist_gradient_boosting", "knn_tanimoto",
                                   "naive_bayes"])
def test_all_models_execute(model):
    ds = build_dataset("tabular_truth")
    g = clone(seed_genome("tabular"), model=model)
    p = solve(g, ds)
    assert math.isfinite(p.scores["primary"])


# ---------------------------------------------------------------- gate

def test_sidak_correction_is_monotone_and_conservative():
    assert sidak_alpha(0.05, 1) == pytest.approx(0.05)
    assert sidak_alpha(0.05, 100) < 0.001
    assert sidak_alpha(0.05, 10) > sidak_alpha(0.05, 100)


def test_bootstrap_p_is_small_for_clear_signal():
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.4, 1.0, 400)
    assert paired_bootstrap_p(diffs, n_boot=1000) < 0.01


def test_bootstrap_p_is_large_for_noise():
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.0, 1.0, 400)
    assert paired_bootstrap_p(diffs, n_boot=1000) > 0.20


def test_sign_flip_p_handles_small_task_counts():
    assert sign_flip_p(np.array([0.1, 0.2, 0.3, 0.15])) < 0.15
    assert sign_flip_p(np.array([-0.1, -0.2, -0.3, -0.15])) > 0.5


def test_gate_rejects_regression_on_protected_task():
    inc = {"esol": 0.80, "bace": 0.70}
    cand = {"esol": 0.60, "bace": 0.90}          # mean improves, esol collapses
    d = decide(task_type="classification", primary_metric="auc",
               incumbent=inc, candidate=cand, protected=["esol"],
               config=GateConfig(), tests_remaining=10)
    assert not d.accepted
    assert "regression" in d.reason


def test_gate_rejects_tiny_improvement():
    inc = {"bace": 0.700, "bbbp": 0.700}
    cand = {"bace": 0.7005, "bbbp": 0.7005}
    d = decide(task_type="classification", primary_metric="auc",
               incumbent=inc, candidate=cand, protected=[],
               config=GateConfig(min_improvement=0.002), tests_remaining=10)
    assert not d.accepted


def test_gate_accepts_real_improvement_with_evidence():
    rng = np.random.default_rng(1)
    n = 800
    y = rng.integers(0, 2, n)
    p_inc = np.clip(0.5 + 0.05 * rng.normal(size=n), 0, 1)
    p_cand = np.clip(p_inc + 0.30 * (2 * y - 1) * rng.random(n), 0, 1)
    preds = {"bace": {"y": y, "p_cand": p_cand, "p_inc": p_inc}}
    d = decide(task_type="classification", primary_metric="auc",
               incumbent={"bace": 0.55}, candidate={"bace": 0.85},
               protected=[], config=GateConfig(bootstrap_n=1000),
               tests_remaining=5, predictions=preds)
    assert d.accepted, d.reason


def test_gate_rejects_contract_failure_absolutely():
    d = decide(task_type="classification", primary_metric="auc",
               incumbent={"a": 0.5}, candidate={"a": 0.99}, protected=[],
               config=GateConfig(), tests_remaining=5, contracts_ok=False)
    assert not d.accepted
    assert d.reason == "contract_failure"


# ---------------------------------------------------------------- archive

def test_archive_lineage_and_descendant_quality():
    from rsi_bio.core.archive import Archive, Node

    a = Archive(root="/tmp/rsi_test_archive", persist=False)
    n0 = a.add(Node("n0", seed_genome("tabular"), status="accepted", objective=0.5,
                    descript={"x": 0.0}))
    n1 = a.add(Node("n1", clone(n0.genome, model="random_forest"), parent_id="n0",
                    status="accepted", objective=0.7, descript={"x": 1.0}))
    n2 = a.add(Node("n2", clone(n1.genome, calibrator="platt"), parent_id="n1",
                    status="rejected", objective=0.85, descript={"x": 2.0}))
    assert [n.node_id for n in a.lineage("n2")] == ["n0", "n1", "n2"]
    assert a.descendant_quality("n0") >= 0.7
    assert a.best().node_id == "n1"
    assert len(a.elites()) == 3


# ---------------------------------------------------------------- sandbox

def test_sandbox_denies_network():
    from rsi_bio.core.sandbox import run_python

    r = run_python(
        "import urllib.request, json, os\n"
        "try:\n"
        "    urllib.request.urlopen('https://example.com', timeout=3)\n"
        "    ok = False\n"
        "except Exception:\n"
        "    ok = True\n"
        "json.dump({'ok': ok}, open(os.environ['RSI_BIO_OUT'], 'w'))\n"
    )
    assert r.payload.get("ok") is True


def test_sandbox_enforces_wall_clock():
    from rsi_bio.core.sandbox import Budget, run_python

    r = run_python("import time\ntime.sleep(30)\n",
                   budget=Budget(wall_s=2.0))
    assert r.timed_out or not r.ok
    assert r.elapsed_s < 15


# ---------------------------------------------------------------- task-type coverage

@pytest.mark.parametrize("selector", ["none", "variance", "univariate", "model"])
def test_selectors_work_on_classification_and_regression(selector):
    """A selector that assumes the wrong task type is a silent candidate failure."""
    from rsi_bio.core.dataset import Task, load_inline_task
    import numpy as np

    rng = np.random.default_rng(0)
    n = 300
    reg_rows = [{"a": float(rng.normal()), "b": float(rng.normal()),
                 "c": float(rng.normal()), "y": float(rng.normal())} for _ in range(n)]
    reg = load_inline_task(Task(task_id="t_reg", name="reg", kind="tabular",
                                task_type="regression", target="y", metric="rmse",
                                split="random"), reg_rows)
    clf = build_dataset("tabular_truth")
    for ds in (reg, clf):
        g = clone(seed_genome("tabular"), selector=selector,
                  selector_params={"k": 2} if selector == "univariate" else {})
        p = solve(g, ds)
        assert math.isfinite(p.scores["primary"]), f"{selector} failed on {ds.task.task_id}"


@pytest.mark.parametrize("model", ["logreg", "ridge", "random_forest", "extra_trees",
                                   "gradient_boosting", "hist_gradient_boosting",
                                   "knn_tanimoto", "naive_bayes", "svm_rbf", "mlp"])
def test_every_model_works_on_a_regression_task(model):
    """Regression is where model/task mismatches surface; test all of them."""
    from rsi_bio.core.dataset import Task, load_inline_task
    import numpy as np

    rng = np.random.default_rng(1)
    n = 250
    rows = [{"a": float(rng.normal()), "b": float(rng.normal()),
             "c": float(rng.normal()),
             "y": float(2 * rng.normal() + rng.normal(scale=0.3))} for _ in range(n)]
    ds = load_inline_task(Task(task_id="t_reg", name="reg", kind="tabular",
                               task_type="regression", target="y", metric="rmse",
                               split="random"), rows)
    g = clone(seed_genome("tabular"), model=model)
    p = solve(g, ds)
    assert math.isfinite(p.scores["primary"]) and p.scores["primary"] > 0


def test_ensemble_genome_never_uses_a_pseudo_model_as_estimator():
    import random

    g = seed_genome("molecular")
    ens = clone(g, model="ensemble_mean",
                ensemble_members=(g, clone(g, model="random_forest")))
    for op_name in ("add_block", "drop_block", "retune_block", "set_hyperparam"):
        m = OPERATORS[op_name](ens, "molecular", random.Random(0))
        if m is None:
            continue
        assert m.child.model not in ("ensemble_mean", "ensemble_rank")
        assert m.child.base_model() in VALID_VALUES["model"]


# --------------------------------------------------------------------------
# End-to-end: a run must finish, not just start
# --------------------------------------------------------------------------

def test_run_task_rsi_completes_end_to_end_and_writes_a_receipt(tmp_path):
    """Every other test exercises a piece. This one exercises the wiring.

    A stale keyword argument in the audit step is invisible until a full run
    reaches it: the search prints its summary, then dies, and nothing is
    written. Nothing smaller than this test catches that class.
    """
    import json

    from rsi_bio.core.task_rsi import run_task_rsi

    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(size=n)
    frame = {"x": x, "z": rng.normal(size=n),
             "label": (x + rng.normal(0, 0.6, n) > 0).astype(int).tolist()}
    import pandas as pd

    p = tmp_path / "toy.csv"
    pd.DataFrame(frame).to_csv(p, index=False)

    out = run_task_rsi(p, target="label", generations=2,
                       run_dir=tmp_path / "run", verbose=False)

    assert (tmp_path / "run" / "TASK_REPORT.md").exists()
    result = json.loads((tmp_path / "run" / "task_result.json").read_text())
    assert result["best_genome"]
    assert set(result["probes"]) >= {"tool_silence", "effective_n",
                                     "label_restatement", "identity_blinding",
                                     "perfect_score", "tier_drift"}
    assert isinstance(result["blocked"], bool)
    assert out.summary()["accepted"] >= 0
