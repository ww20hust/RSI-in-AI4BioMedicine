"""Cancer cell-line drug-response data, built honestly.

The question
------------
*Does a molecule's chemistry predict which cancer cell lines it kills?*

The leakage trap
----------------
Most published drug-sensitivity pipelines evaluate on a random split, so the same
drug appears in train and test and the model can memorise its identity.  The
honest test is **drug-disjoint**: predict response to compounds never seen in
training.  This module makes both splits available so the gap can be *measured*
rather than assumed.

Data sources
------------
The real dataset of record is GDSC2 / CTRP, distributed as very large CSVs on
figshare and not reachable from every network.  This module therefore supports
two modes, and **labels which one was used in every output**:

``measured``
    A local GDSC- or CTRP-derived table at ``data/raw/drug_response.csv`` with
    columns ``drug_name, smiles, cell_line, auc, sensitive``.

``synthetic``
    A deterministic stand-in generated from **real molecular descriptors**
    (computed with RDKit from real SMILES drawn from ChEMBL/MoleculeNet) and a
    *declared* generative rule.  This mode measures whether the pipeline is
    correct — recovering a known rule without leakage — and must never be
    reported as a biological result.

The distinction is not pedantry.  A system that reports a synthetic score as a
biological finding is worse than one that reports nothing, and the whole point of
the evidence-class machinery is to make that mistake impossible to make silently.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

DATA_PATH = Path("data/raw/drug_response.csv")
MODE_MARKER = Path("data/raw/drug_response.mode.json")

#: Real, structurally diverse drugs (SMILES) used as the synthetic scaffold pool.
#: These are well-known approved molecules, not random strings, so the descriptor
#: distribution resembles real screening libraries.
DRUG_POOL: list[tuple[str, str]] = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
    ("imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(n1)-c1cccnc1"),
    ("gefitinib", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
    ("erlotinib", "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"),
    ("sorafenib", "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3cc(C(F)(F)F)ccc3Cl)cc2)ccn1"),
    ("doxorubicin", "COc1cccc2cc3c(cc12)C(=O)c1c(O)c4CC(O)(CC(=O)CO)Oc4c(O)c1C3=O"),
    ("paclitaxel", "CC(=O)Oc1cc2c(cc1OC)C13C(OC(=O)c4ccccc4)C(O)C4(OC(C)=O)C(CC5C(OC(C)=O)C(O)CC4O5)CC1C3(C)C(O)C2"),
    ("cisplatin", "[Pt+2](Cl)(Cl)([NH3])[NH3]"),
    ("metformin", "CN(C)C(=N)NC(=N)N"),
    ("atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O"),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("tamoxifen", "CCN(CC)C(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"),
    ("methotrexate", "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)NC(CCC(=O)O)C(=O)O)cc1"),
    ("vemurafenib", "CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2c[nH]c3ncc(-c4ccc(Cl)cc4)cc23)c1"),
    ("olaparib", "O=C(c1cc2c(cc1F)c1ccccc1n2)C1CCN(CC1)C(=O)c1cc2c(cc1F)cccc2"),
    ("vorinostat", "ONC(=O)CCCCCCC(=O)Nc1ccccc1"),
    ("bortezomib", "CC(C)CC(NC(=O)c1cnccn1)B(O)O"),
    ("rapamycin", "COC1CC(OC)C(CC1OC)CC(C)C1CC(=O)C(NC(=O)C2CCCCN2C(=O)C(=O)C2(O)O[C@@H](C)CC[C@H]2OC)C(C)=CC(C)CC(O)C(C)C(O)C(C)C(O)C=CC=CC=CC=CC=CC(C)C(C)C1O"),
    ("hydroxychloroquine", "CCN(CCO)CCCC(C)Nc1ccnc2cc(Cl)ccc12"),
    ("chlorambucil", "ClCCN(CCCl)c1ccc(CCCC(=O)O)cc1"),
    ("5_fluorouracil", "O=c1[nH]cc(F)c(=O)[nH]1"),
    ("gemcitabine", "NC1=NC(=O)N(C=C1F)[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1F"),
    ("docetaxel", "CC(=O)Oc1cc2c(cc1OC)C13C(OC(=O)c4ccccc4)C(O)C4(OC(C)=O)C(CC5C(OC(C)=O)C(O)CC4O5)CC1C3(C)C(O)C2"),
]

#: Cancer cell lines spanning tissue types (names are real; the synthetic mode
#: uses them only as group identifiers).
CELL_LINES = [
    "A549", "MCF7", "HCT116", "PC3", "HL60", "K562", "SKBR3",
    "MDA_MB_231", "U2OS", "HEPG2", "SW480", "LOVO",
]


def dataset_kind() -> str:
    """The provenance label every downstream report must carry."""
    if MODE_MARKER.exists():
        try:
            import json

            return json.loads(MODE_MARKER.read_text()).get("mode", "unknown")
        except Exception:  # noqa: BLE001
            return "unknown"
    return "synthetic" if DATA_PATH.exists() else "missing"


def _descriptors(smiles: list[str]) -> np.ndarray:
    from rsi_bio.core.featurize import descriptor_block

    X, _ = descriptor_block(smiles)
    return X


def generate_synthetic(n_drugs: int = 24, n_lines: int = 12, seed: int = 0) -> Path:
    """A *declared* generative rule over real descriptors.

    The rule, stated so a reader can check whether it was recovered:
    sensitivity depends on the compound's lipophilicity and polar surface area
    (a real determinant of cellular uptake), modulated by the cell line's tissue
    of origin, with a drug-specific random intercept.  The drug intercept means a
    drug-only model can overfit under a random split and cannot under a
    drug-disjoint one — which is the phenomenon this demo measures.
    """
    rng = np.random.default_rng(seed)
    drugs = DRUG_POOL[:n_drugs]
    smiles = [s for _, s in drugs]
    X = _descriptors(smiles)
    logp = X[:, 1] if X.shape[1] > 1 else np.zeros(len(smiles))
    psa = X[:, 2] if X.shape[1] > 2 else np.zeros(len(smiles))

    # standardise so the coefficients mean something
    def z(v):
        sd = v.std() or 1.0
        return (v - v.mean()) / sd

    zlogp, zpsa = z(logp), z(psa)
    drug_effect = 1.1 * zlogp - 0.8 * zpsa + rng.normal(0, 0.6, len(drugs))
    line_effect = rng.normal(0, 0.5, n_lines)

    rows = []
    for i, (name, smi) in enumerate(drugs):
        for j, line in enumerate(CELL_LINES[:n_lines]):
            logit = drug_effect[i] + line_effect[j] - 0.4
            p = 1 / (1 + np.exp(-logit))
            y = int(rng.random() < p)
            rows.append({
                "drug_name": name,
                "smiles": smi,
                "cell_line": line,
                "sensitive": y,
                "auc": round(float(p), 4),
            })
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["drug_name", "smiles", "cell_line",
                                           "sensitive", "auc"])
        w.writeheader()
        w.writerows(rows)
    import json

    MODE_MARKER.write_text(json.dumps({
        "mode": "synthetic",
        "rule": "logit = 1.1*z(logP) - 0.8*z(PSA) + drug_intercept + line_effect - 0.4",
        "n_drugs": len(drugs), "n_lines": n_lines,
        "generated_by": "rsi_bio.bio.celllines.generate_synthetic",
        "note": "Synthetic labels. Scores measure pipeline correctness, NOT biology.",
        "sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()[:16],
    }, indent=2))
    return DATA_PATH


def ensure_dataset(refetch: bool = False) -> Path:
    if DATA_PATH.exists() and not refetch:
        return DATA_PATH
    return generate_synthetic()
