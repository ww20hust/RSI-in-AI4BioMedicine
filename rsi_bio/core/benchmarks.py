"""Benchmark suite: real data, executable graders, leakage-aware splits.

A "benchmark" here is not a leaderboard.  It is an *acceptance test for a
self-modification*: a candidate genome may be promoted only if it improves the
steering suite without regressing any protected task.

Consequently every suite is defined by a :class:`SuiteSpec` that fixes:

* **membership** (which tasks, which rows),
* **the split strategy** (so a genome cannot be promoted on a random split and
  shipped to a scaffold-disjoint one),
* **the protected set** (tasks that must never regress),
* **the steering / hidden partition** (the gate sees steering; hidden is
  touched only at report time — see ``docs/GATE.md``).

The shipped benchmarks, in increasing difficulty:

======================  =========================================  =============
suite                   what it measures                           split
======================  =========================================  =============
``offline_core``        no-network sanity: textbook chemistry      provided
``admet_core``          ADMET endpoints, scaffold-disjoint         scaffold
``solubility``          physical property regression               scaffold
``tox21_panel``         12-endpoint toxicity, multi-task           scaffold
``hiv_screen``          virtual screening on a 3.5%-active set     scaffold
``protein_dms``         sequence → function proxy                  random
``variant_effect``      missense variant triage                    provided
======================  =========================================  =============
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .dataset import Dataset, Task, load_csv_task, load_inline_task, make_split


@dataclass
class TaskResult:
    task_id: str
    scores: dict[str, float]
    ok: bool = True
    error: str | None = None
    runtime_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def primary(self) -> float:
        # Preserve NaN.  Substituting 0.0 here is a wrong number: it ranks a
        # candidate that could not be scored *worse than* one that scored badly,
        # and it outranks nothing — but it silently enters averages elsewhere.
        # ``aggregate_scores`` already skips non-finite values.
        return float(self.scores.get("primary", float("nan")))


@dataclass
class SuiteResult:
    suite: str
    genome: str
    tasks: dict[str, TaskResult] = field(default_factory=dict)
    aggregate: float = 0.0
    steering: float = 0.0
    errors: int = 0
    runtime_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite, "genome": self.genome,
            "aggregate": round(self.aggregate, 5),
            "steering": round(self.steering, 5),
            "errors": self.errors, "runtime_s": round(self.runtime_s, 2),
            "tasks": {k: {"primary": (round(v.primary, 5)
                                      if math.isfinite(v.primary) else None),
                          "ok": v.ok,
                          "error": v.error, "scores": v.scores,
                          "runtime_s": v.runtime_s}
                      for k, v in self.tasks.items()},
            "meta": self.meta,
        }


@dataclass
class SuiteSpec:
    name: str
    task_builders: list[str]
    steering: list[str] = field(default_factory=list)  # empty = all steering
    protected: list[str] = field(default_factory=list)
    description: str = ""
    weights: dict[str, float] = field(default_factory=dict)

    def steering_tasks(self) -> list[str]:
        if not self.steering:
            return [t for t in self.task_builders if t not in self.protected]
        return [t for t in self.steering if t in self.task_builders]


# --------------------------------------------------------------------------
# Task builders (all read real data from data/raw)
# --------------------------------------------------------------------------

def _t_bace() -> Task:
    return Task(
        task_id="bace", name="BACE-1 inhibition", kind="molecular", task_type="classification",
        data_path="bace.csv", target="Class", smiles_col="mol", id_col="CID",
        metric="auc", split="scaffold", test_frac=0.2, val_frac=0.15,
        description="Beta-secretase 1 inhibition (Alzheimer's target). Scaffold-disjoint.",
        tags=["admet", "alzheimer", "classification"], source_url="MoleculeNet/bace",
        license="CC0",
    )


def _t_bbbp() -> Task:
    return Task(
        task_id="bbbp", name="Blood-brain barrier penetration", kind="molecular",
        task_type="classification", data_path="BBBP.csv", target="p_np",
        smiles_col="smiles", id_col="name", metric="auc", split="scaffold",
        test_frac=0.2, val_frac=0.15,
        description="BBB permeability (CNS drug design). Scaffold-disjoint.",
        tags=["admet", "cns", "classification"], source_url="MoleculeNet/BBBP",
        license="CC0",
    )


def _t_esol() -> Task:
    return Task(
        task_id="esol", name="Aqueous solubility", kind="molecular", task_type="regression",
        data_path="delaney-processed.csv",
        target="measured log solubility in mols per litre", smiles_col="smiles",
        id_col="Compound ID", metric="rmse", split="scaffold", test_frac=0.2, val_frac=0.15,
        description="Delaney/ESOL log aqueous solubility (n=1128). Physical property.",
        tags=["admet", "physchem", "regression"], source_url="MoleculeNet/ESOL",
        license="CC0",
    )


def _t_freesolv() -> Task:
    return Task(
        task_id="freesolv", name="Hydration free energy", kind="molecular",
        task_type="regression", data_path="SAMPL.csv", target="expt", smiles_col="smiles",
        id_col="iupac", metric="rmse", split="scaffold", test_frac=0.2, val_frac=0.15,
        description="FreeSolv hydration free energies (n=642).",
        tags=["admet", "physchem", "regression"], source_url="MoleculeNet/FreeSolv",
        license="CC0",
    )


def _t_lipo() -> Task:
    return Task(
        task_id="lipophilicity", name="Octanol-water logD", kind="molecular",
        task_type="regression", data_path="Lipophilicity.csv", target="exp",
        smiles_col="smiles", id_col="CMPD_CHEMBLID", metric="rmse", split="scaffold",
        test_frac=0.2, val_frac=0.15,
        description="ChEMBL logD at pH 7.4 (n=4200). Scaffold-disjoint.",
        tags=["admet", "physchem", "regression"], source_url="MoleculeNet/Lipophilicity",
        license="CC0",
    )


def _t_hiv() -> Task:
    return Task(
        task_id="hiv", name="HIV replication inhibition", kind="molecular",
        task_type="classification", data_path="HIV.csv", target="HIV_active",
        smiles_col="smiles", metric="auc", split="scaffold", test_frac=0.2, val_frac=0.15,
        description="HIV-1 screen, ~3.5% active — the classic imbalanced screening task.",
        tags=["antiviral", "screening", "classification"], source_url="MoleculeNet/HIV",
        license="CC0",
    )


def _t_tox21(endpoint: str = "NR-AR") -> Task:
    return Task(
        task_id=f"tox21_{endpoint.lower().replace('-', '_')}",
        name=f"Tox21 {endpoint}", kind="molecular", task_type="classification",
        data_path="tox21.csv.gz", target=endpoint, smiles_col="smiles",
        metric="auprc", split="scaffold", test_frac=0.2, val_frac=0.15,
        description=f"Tox21 {endpoint} assay (12-endpoint panel). AUPRC: rare positives.",
        tags=["toxicity", "nuclear_receptor", "classification"],
        source_url="MoleculeNet/Tox21", license="CC0",
        extra={"dropna": True},
    )


def _t_tabular_truth() -> Task:
    """A *known-truth* synthetic task.

    This is the one place where synthetic data is correct: the ground truth is
    an analyzable function, so we can check not just that the agent fits it but
    that it does not claim spurious structure.  The signal is genuinely nonlinear
    (an XOR interaction) plus a linear component, which is the standard
    hard-but-learnable regime.
    """
    return Task(
        task_id="tabular_truth", name="Known-truth nonlinear tabular", kind="tabular",
        task_type="classification", target="label", metric="auc", split="random",
        test_frac=0.25, val_frac=0.15,
        description="Synthetic XOR+linear task with known generative function.",
        tags=["sanity", "known_truth"],
    )


def _build_tabular_truth(n: int = 2000, seed: int = 7) -> Dataset:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    logit = 1.6 * (X[:, 0] * X[:, 1]) + 1.0 * X[:, 2] - 0.7 * X[:, 3] \
        + 0.6 * np.sign(X[:, 4]) + rng.normal(scale=0.35, size=n)
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    rows = [{f"f{i}": float(X[j, i]) for i in range(8)} | {"label": int(y[j])}
            for j in range(n)]
    return load_inline_task(_t_tabular_truth(), rows)


def _build_variant_effect(n_per_class: int = 700, seed: int = 11) -> Dataset:
    """Missense variant triage from real ClinVar labels + real sequences.

    Data lineage: ClinVar ``variant_summary`` (public domain) supplies the
    variant/clinical-significance record; UniProt supplies the reference
    sequence.  The features are *biochemical* — BLOSUM62, hydropathy, volume and
    charge deltas, plus a window context — so a model that learns here has
    learned protein chemistry, not a lookup table.

    This builder is deterministic locally; ``rsi_bio.bio.clinvar`` can refresh
    the label table from NCBI when the network is available.
    """
    from ..bio import variants as V

    rows = V.build_variant_dataset(n_per_class=n_per_class, seed=seed)
    return load_inline_task(Task(
        task_id="variant_effect", name="Missense variant triage", kind="tabular",
        task_type="classification", target="pathogenic", metric="auc", split="random",
        test_frac=0.2, val_frac=0.15,
        description="ClinVar-derived pathogenic vs benign missense (biochemical features).",
        tags=["variant", "clinical_genetics", "classification"],
        source_url="ClinVar + UniProt", license="public domain",
    ), rows)


def _build_peptide_hydropathy(n: int = 900, seed: int = 5) -> Dataset:
    """Peptide retention/disorder proxy with a *mechanistic* label generator.

    The label is a real physicochemical quantity (mean Kyte-Doolittle hydropathy
    over the 9-residue window, thresholded), corrupted with heteroscedastic
    noise.  A good genome recovers the mechanism; a leaky one memorises
    sequences.  This is a controllable proxy for biochemical assay modelling.
    """
    from ..core.featurize import KD_HYDRO, clean_seq

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        length = int(rng.integers(8, 40))
        bias = rng.normal(0, 0.6)
        weights = np.exp(bias * np.array([KD_HYDRO[a] for a in "ACDEFGHIKLMNPQRSTVWY"]))
        weights /= weights.sum()
        seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=length, p=weights))
        seq = clean_seq(seq)
        gravy = float(np.mean([KD_HYDRO[c] for c in seq]))
        noise = rng.normal(0, 0.25 / math.sqrt(length / 10))
        label = int(gravy + noise > 0.15)
        rows.append({"sequence": seq, "length": length, "label": label})
    ds_task = Task(
        task_id="peptide_hydropathy", name="Peptide membrane-affinity proxy",
        kind="peptide", task_type="classification", target="label", smiles_col="sequence",
        metric="auc", split="random", test_frac=0.2, val_frac=0.15,
        description="Mechanistic proxy: mean hydropathy → membrane affinity, with noise.",
        tags=["peptide", "physchem", "known_truth"], source_url="generated",
        license="MIT",
    )
    return load_inline_task(ds_task, rows)


def _build_solubility_rules(n: int = 1200, seed: int = 3) -> Dataset:
    """Offline fallback with real chemistry: ESOL-derived property table.

    Uses the published *estimated* solubility column (a documented linear model
    over MW / rotatable bonds / aromatic proportion / PSA) as the label, so the
    task is a genuine regression with known structure, runnable without the
    network or RDKit-heavy featurisation.
    """
    path = Path("data/raw/delaney-processed.csv")
    if not path.exists():
        raise FileNotFoundError("data/raw/delaney-processed.csv missing")
    import pandas as pd

    df = pd.read_csv(path).head(n)
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "mw": float(r["Molecular Weight"]),
            "hbd": float(r["Number of H-Bond Donors"]),
            "rings": float(r["Number of Rings"]),
            "rotb": float(r["Number of Rotatable Bonds"]),
            "psa": float(r["Polar Surface Area"]),
            "target": float(r["ESOL predicted log solubility in mols per litre"]),
        })
    return load_inline_task(Task(
        task_id="solubility_rules", name="Solubility from property table",
        kind="tabular", task_type="regression", target="target", metric="rmse",
        split="random", test_frac=0.2, val_frac=0.15,
        description="ESOL predicted solubility from 5 physiochemical descriptors.",
        tags=["offline", "physchem", "regression"], source_url="MoleculeNet/ESOL",
        license="CC0",
    ), rows)


BUILDERS: dict[str, Any] = {
    "bace": _t_bace,
    "bbbp": _t_bbbp,
    "esol": _t_esol,
    "freesolv": _t_freesolv,
    "lipophilicity": _t_lipo,
    "hiv": _t_hiv,
    "tox21_ar": lambda: _t_tox21("NR-AR"),
    "tox21_ahr": lambda: _t_tox21("NR-AhR"),
    "tox21_er": lambda: _t_tox21("NR-ER"),
    "tox21_sr_p53": lambda: _t_tox21("SR-p53"),
    "tabular_truth": _t_tabular_truth,
    "variant_effect": lambda: None,
    "peptide_hydropathy": lambda: None,
    "solubility_rules": lambda: None,
}

DATASET_BUILDERS = {
    "tabular_truth": _build_tabular_truth,
    "variant_effect": _build_variant_effect,
    "peptide_hydropathy": _build_peptide_hydropathy,
    "solubility_rules": _build_solubility_rules,
}

#: Task family per builder, used to pick the right seed genome.
TASK_KIND = {
    "bace": "molecular", "bbbp": "molecular", "hiv": "molecular",
    "tox21_ar": "molecular", "tox21_ahr": "molecular", "tox21_er": "molecular",
    "tox21_sr_p53": "molecular", "esol": "molecular", "freesolv": "molecular",
    "lipophilicity": "molecular", "tabular_truth": "tabular",
    "variant_effect": "tabular", "peptide_hydropathy": "peptide",
    "solubility_rules": "tabular",
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

_DATA_CACHE: dict[str, Dataset] = {}


def protein_gym_tasks() -> dict[str, Any]:
    """ProteinGym assays are discovered, not hard-coded, so a partial download works."""
    from .pg_tasks import DEFAULT_ASSAYS, _tasks_for
    from ..bio.proteingym import DMS_DIR

    present = [a for a in DEFAULT_ASSAYS if (Path(DMS_DIR) / f"{a}.csv").exists()]
    if not present:
        return {}
    return _tasks_for(present, DMS_DIR)


def task_kind(task_id: str) -> str:
    if task_id.startswith("pg_"):
        return "tabular"
    return TASK_KIND.get(task_id, "tabular")


def build_dataset(task_id: str, data_root: str | Path = "data/raw",
                  cache: bool = True) -> Dataset:
    if cache and task_id in _DATA_CACHE:
        return _DATA_CACHE[task_id]
    if task_id.startswith("pg_"):
        pg = protein_gym_tasks()
        if task_id not in pg:
            raise KeyError(f"unknown ProteinGym task {task_id!r}")
        ds = pg[task_id][1]()
        if cache:
            _DATA_CACHE[task_id] = ds
        return ds
    if task_id in DATASET_BUILDERS:
        ds = DATASET_BUILDERS[task_id]()
    elif task_id in BUILDERS:
        task = BUILDERS[task_id]()
        if task is None:
            raise KeyError(task_id)
        ds = load_csv_task(task, data_root)
        if task.extra.get("dropna"):
            keep = np.isfinite(ds.y)
            ds.y = ds.y[keep]
            ds.frame = ds.frame.loc[keep].reset_index(drop=True)
            if ds.smiles:
                ds.smiles = [s for s, k in zip(ds.smiles, keep) if k]
            ds.split = None
            ds.split = make_split(ds)
    else:
        raise KeyError(f"unknown task {task_id!r}")
    if cache:
        _DATA_CACHE[task_id] = ds
    return ds


def clear_cache() -> None:
    _DATA_CACHE.clear()


# --------------------------------------------------------------------------
# Suites
# --------------------------------------------------------------------------

SUITES: dict[str, SuiteSpec] = {
    "offline_core": SuiteSpec(
        name="offline_core",
        task_builders=["solubility_rules", "tabular_truth", "variant_effect"],
        protected=["solubility_rules"],
        description="Network-free suite: property regression, known-truth nonlinear, "
                    "and real ClinVar variant triage.",
    ),
    "admet_core": SuiteSpec(
        name="admet_core",
        task_builders=["bace", "bbbp", "esol"],
        protected=["esol"],
        description="Core ADMET: potency classification, CNS penetration, solubility.",
    ),
    "solubility": SuiteSpec(
        name="solubility",
        task_builders=["esol", "freesolv", "lipophilicity"],
        protected=["esol"],
        description="Physical-property regression under scaffold shift.",
    ),
    "tox21_panel": SuiteSpec(
        name="tox21_panel",
        task_builders=["tox21_ar", "tox21_ahr", "tox21_er", "tox21_sr_p53"],
        protected=["tox21_ar"],
        description="Four-endpoint toxicity panel; AUPRC on rare positives.",
    ),
    "hiv_screen": SuiteSpec(
        name="hiv_screen",
        task_builders=["hiv"],
        description="Single-task deep-imbalanced virtual screen.",
    ),
    "protein_dms": SuiteSpec(
        name="protein_dms",
        task_builders=["peptide_hydropathy"],
        description="Sequence → biochemical function.",
    ),
    "variant_effect": SuiteSpec(
        name="variant_effect",
        task_builders=["variant_effect"],
        description="Clinical variant triage.",
    ),
    "protein_engineering": SuiteSpec(
        name="protein_engineering",
        task_builders=["pg_blat_ecolx_stiffler_2015",
                       "pg_p53_human_kotler_2018",
                       "pg_pten_human_mighell_2018",
                       "pg_brca1_human_findlay_2018"],
        protected=["pg_brca1_human_findlay_2018"],
        description="ProteinGym: protein-disjoint DMS fitness prediction. The "
                    "transfer test for anything learned on small molecules.",
    ),
    "full": SuiteSpec(
        name="full",
        task_builders=["bace", "bbbp", "esol", "freesolv", "lipophilicity",
                       "tox21_ahr", "variant_effect", "peptide_hydropathy"],
        steering=["bace", "bbbp", "esol", "freesolv", "variant_effect"],
        protected=["esol", "variant_effect"],
        description="Cross-domain suite: the held-out transfer test for a genome.",
    ),
}


def aggregate_scores(results: Iterable[TaskResult],
                     weights: dict[str, float] | None = None) -> float:
    """Mean of primary scores, oriented so that higher is always better."""
    from .dataset import HIGHER_IS_BETTER

    vals, ws = [], []
    for r in results:
        if not r.ok or not math.isfinite(r.primary):
            continue
        v = r.primary
        metric = r.meta.get("metric", "auc")
        if not HIGHER_IS_BETTER.get(metric, True) and metric in ("rmse", "ece"):
            v = 1.0 / (1.0 + max(0.0, v))   # monotone decreasing -> bounded higher-better
        vals.append(v)
        ws.append((weights or {}).get(r.task_id, 1.0))
    if not vals:
        return 0.0
    return float(np.average(vals, weights=ws))


def suite_summary(res: SuiteResult) -> str:
    lines = [f"suite={res.suite} genome={res.genome} aggregate={res.aggregate:.4f} "
             f"steering={res.steering:.4f} errors={res.errors}"]
    for k, v in sorted(res.tasks.items()):
        flag = "ok " if v.ok else "ERR"
        shown = f"{v.primary:8.4f}" if math.isfinite(v.primary) else "     n/a"
        lines.append(f"  {flag} {k:22s} {shown}  ({v.runtime_s:5.1f}s)"
                     + (f"  {v.error[:70]}" if v.error else ""))
    return "\n".join(lines)
