"""ProteinGym: deep mutational scanning as a *protein-engineering* benchmark.

Why this is in the repository
----------------------------
Deep mutational scanning measures the fitness of thousands of single amino-acid
substitutions in one protein.  Predicting that landscape from sequence alone is
the central test of whether a model has learned protein biophysics, because the
ground truth is experimental and the splits can be made protein-disjoint.

Task construction
-----------------
For each assay we score substitutions on a **Spearman rank correlation**
between predicted and measured fitness.  Rank correlation is the right metric
here: DMS assays differ in scale and sign, and what a protein engineer needs is
the ordering (which variants to make first), not the absolute value.

Leakage controls specific to this task family:

* **Protein-disjoint splits.**  ``assay_split`` groups by protein, so a genome
  promoted on one assay is scored on proteins it has never seen.
* **Position hold-out.**  ``position_split`` holds out contiguous stretches of
  the protein, which is much harder than random residue hold-out and catches
  models that memorise local motifs.
* **Wild-type baseline.**  Every result is compared with the trivial predictor
  "all variants have equal fitness" (Spearman ≈ 0) *and* with a
  conservation-only predictor, so a model is only credited for what it adds.

Two feature views are provided:

``mutant``    the substituted full sequence (uses the sequence blocks)
``variant``   a biochemical description (BLOSUM62, hydropathy, volume, charge,
              relative position, local window) — the same view as the ClinVar
              task, which makes cross-task transfer measurable.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..core.featurize import (AA_INDEX, CHARGE74, KD_HYDRO, VOLUME,
                              clean_seq)
from .tools import BLOSUM62

DMS_DIR = Path("data/raw/proteingym/DMS_ProteinGym_substitutions")


def available_assays(dms_dir: str | Path = DMS_DIR) -> list[str]:
    d = Path(dms_dir)
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.csv"))


def assay_metadata(assay: str, dms_dir: str | Path = DMS_DIR) -> dict[str, Any]:
    """Assay name -> organism/protein if the index is available, else parsed name."""
    parts = assay.split("_")
    return {
        "assay": assay,
        "uniprot": parts[0] if parts else "",
        "protein_hint": "_".join(parts[1:2]) if len(parts) > 1 else "",
        "study": "_".join(parts[2:4]) if len(parts) > 3 else "",
    }


def _parse_mutant(mutant: str, wt: str) -> tuple[int, str, str] | None:
    """'I291A' -> (291, 'I', 'A').  Rejects indels / multi-mutants."""
    if not mutant or "_" in mutant or ":" in mutant:
        return None
    mut = mutant.strip()
    if len(mut) < 3 or not mut[0].isalpha() or not mut[-1].isalpha():
        return None
    try:
        pos = int(mut[1:-1])
    except ValueError:
        return None
    ref, alt = mut[0].upper(), mut[-1].upper()
    if ref not in AA_INDEX or alt not in AA_INDEX:
        return None
    if not (1 <= pos <= len(wt)) or wt[pos - 1] != ref:
        return None
    return pos, ref, alt


def load_assay(assay: str, dms_dir: str | Path = DMS_DIR,
               max_rows: int | None = None) -> dict[str, Any]:
    """Load one assay into arrays: wt sequence, positions, ref/alt, scores."""
    path = Path(dms_dir) / f"{assay}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    if not rows:
        raise ValueError(f"{assay}: empty")
    # The wild type is recoverable because each row carries the mutated
    # sequence: restore the reference residue at the mutated position.  Parse it
    # with a length-only check (the residue is by construction the *alternate*
    # one in this row), not with the strict matcher.
    mut_seq = rows[0]["mutated_sequence"].strip()
    m0 = re.fullmatch(r"([A-Z])(\d+)([A-Z])", rows[0]["mutant"].strip())
    if m0 is None:
        raise ValueError(f"{assay}: unparseable mutant {rows[0]['mutant']!r}")
    pos0, ref0 = int(m0.group(2)), m0.group(1)
    if not (1 <= pos0 <= len(mut_seq)):
        raise ValueError(f"{assay}: position {pos0} outside sequence")
    wt = list(mut_seq)
    wt[pos0 - 1] = ref0
    wt = clean_seq("".join(wt))

    out = {"assay": assay, "wt": wt, "mutant": [], "pos": [], "ref": [], "alt": [],
           "score": [], "bin": []}
    for r in rows:
        p = _parse_mutant(r.get("mutant", ""), wt)
        if p is None:
            continue
        pos, ref, alt = p
        try:
            score = float(r.get("DMS_score", "nan"))
        except ValueError:
            continue
        if not np.isfinite(score):
            continue
        out["mutant"].append(r["mutant"])
        out["pos"].append(pos)
        out["ref"].append(ref)
        out["alt"].append(alt)
        out["score"].append(score)
        try:
            out["bin"].append(int(float(r.get("DMS_score_bin", "nan"))))
        except ValueError:
            out["bin"].append(int(score > 0))
        if max_rows and len(out["score"]) >= max_rows:
            break
    for k in ("mutant", "pos", "ref", "alt", "score", "bin"):
        out[k] = np.array(out[k]) if k != "mutant" else out[k]
    if len(out["score"]) < 50:
        raise ValueError(f"{assay}: only {len(out['score'])} usable single mutants")
    return out


# --------------------------------------------------------------------------
# Feature views
# --------------------------------------------------------------------------

def variant_features(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Biochemical description of each substitution (the 'variant' view)."""
    wt = rec["wt"]
    n = max(1, len(wt))
    rows = []
    for i, (pos, ref, alt) in enumerate(zip(rec["pos"], rec["ref"], rec["alt"])):
        window = wt[max(0, pos - 5): min(len(wt), pos + 4)]
        rows.append({
            "blosum62": float(BLOSUM62.get((ref, alt), 0)),
            "hydrophobicity_delta": KD_HYDRO[alt] - KD_HYDRO[ref],
            "volume_delta": VOLUME[alt] - VOLUME[ref],
            "charge_delta": CHARGE74[alt] - CHARGE74[ref],
            "abs_hydrophobicity_delta": abs(KD_HYDRO[alt] - KD_HYDRO[ref]),
            "abs_volume_delta": abs(VOLUME[alt] - VOLUME[ref]),
            "rel_position": pos / n,
            "near_terminus": float(pos <= 10 or pos >= n - 10),
            "window_gravy": sum(KD_HYDRO.get(c, 0) for c in window) / max(1, len(window)),
            "wt_hydropathy": KD_HYDRO[ref],
            "wt_volume": VOLUME[ref],
            "wt_charge": CHARGE74[ref],
            "is_proline_gain": float(alt == "P"),
            "is_glycine_gain": float(alt == "G"),
            "is_cysteine_change": float(ref == "C" or alt == "C"),
            "score": float(rec["score"][i]),
            "label": int(rec["bin"][i]),
            "position": int(pos),
        })
    return rows


def mutant_sequences(rec: dict[str, Any]) -> list[str]:
    """The substituted full sequence (the 'mutant' view; needs a real model)."""
    wt = rec["wt"]
    out = []
    for pos, alt in zip(rec["pos"], rec["alt"]):
        out.append(wt[: pos - 1] + alt + wt[pos:])
    return out


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

def assay_splits(assays: Sequence[str], test_frac: float = 0.2,
                 val_frac: float = 0.15, seed: int = 0
                 ) -> tuple[list[str], list[str], list[str]]:
    """Protein-disjoint train/val/test *over assays*.

    This is the split that answers the real question: does a strategy developed
    on 50 proteins transfer to a 51st it has never seen?
    """
    items = list(assays)
    random.Random(seed).shuffle(items)
    n = len(items)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    return items[n_test + n_val:], items[n_test:n_test + n_val], items[:n_test]


def position_split(rec: dict[str, Any], test_frac: float = 0.2,
                   val_frac: float = 0.15, block: int = 40,
                   seed: int = 0) -> dict[str, np.ndarray]:
    """Hold out contiguous position blocks (harder than random residue hold-out)."""
    n = len(rec["wt"])
    n_blocks = max(3, n // max(1, block))
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_blocks)
    n_test = max(1, int(round(n_blocks * test_frac)))
    n_val = max(1, int(round(n_blocks * val_frac)))
    test_blocks = set(order[:n_test].tolist())
    val_blocks = set(order[n_test:n_test + n_val].tolist())
    block_of = np.array([min(n_blocks - 1, (p - 1) * n_blocks // max(1, n)) for p in rec["pos"]])
    test = np.where(np.isin(block_of, list(test_blocks)))[0]
    val = np.where(np.isin(block_of, list(val_blocks)))[0]
    train = np.where(~np.isin(block_of, list(test_blocks) + list(val_blocks)))[0]
    return {"train": train, "val": val, "test": test}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(y_true) < 5 or np.std(y_true) == 0:
        return 0.0
    v = spearmanr(y_true, y_pred).statistic
    return float(v) if np.isfinite(v) else 0.0


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 20) -> float:
    """Enrichment of top-k *predicted* variants by measured fitness.

    The quantity a protein engineer acts on: if I can only make 20 variants, how
    good are the ones the model picks?
    """
    n = len(y_true)
    if n < k or k <= 0:
        return 0.0
    order = np.argsort(-y_pred)[:k]
    gains = np.maximum(0.0, y_true[order] - np.min(y_true))
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(np.maximum(0.0, y_true - np.min(y_true)))[::-1][:k]
    idcg = float((ideal * disc).sum())
    return dcg / idcg if idcg > 0 else 0.0


def conservation_baseline(rec: dict[str, Any]) -> np.ndarray:
    """A parameter-free baseline: BLOSUM62 self-score of the substitution.

    Any model that cannot beat this has not learned anything beyond "conservative
    substitutions are usually tolerated" — which is the correct null for DMS.
    """
    return np.array([float(BLOSUM62.get((r, a), 0))
                     for r, a in zip(rec["ref"], rec["alt"])])
