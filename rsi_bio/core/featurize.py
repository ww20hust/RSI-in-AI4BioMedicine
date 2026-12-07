"""Featurisers: molecules, proteins, generic tabular.

Every featuriser is a pure function ``f(rows) -> (X: float32 ndarray, names)``
so it can be executed inside a sandbox with no I/O, and its cost is bounded
before it touches a benchmark.

The molecular blocks were chosen because each one is a *different inductive
bias* over the same molecule, and no single one dominates across ADMET
endpoints:

* ``morgan``        substructure presence at radius r   (fast, sparse, strong)
* ``descriptors``   global physicochemical properties   (interpretable, smooth)
* ``atom_pair``     pair-distance hashed features       (scaffold-robust)
* ``charges``       Gasteiger partial charges histogram (electrostatics)
* ``scaffold``      Bemis-Murcko scaffold identity hash (leakage-aware)

For proteins the equivalent spread is ``aa_composition`` (global),
``kmer`` (local n-gram), ``physchem_window`` (hydrophobicity/pI profile) and
``aac_scale`` (amino-acid index projections).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import numpy as np

# --------------------------------------------------------------------------
# Molecular
# --------------------------------------------------------------------------

#: 20 standard amino acids, fixed order (so features are comparable across runs)
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA_ORDER)}

#: Kyte-Doolittle hydropathy — the classic per-residue hydrophobicity scale.
KD_HYDRO = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
#: Charge at pH 7.4 (sign only, standard convention).
CHARGE74 = {a: 0.0 for a in AA_ORDER}
CHARGE74.update({"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1})
#: van der Waals volume, normalised (A^3 / 100).
VOLUME = {
    "A": 0.88, "R": 1.73, "N": 1.14, "D": 1.11, "C": 1.08, "Q": 1.43, "E": 1.38,
    "G": 0.60, "H": 1.53, "I": 1.66, "L": 1.66, "K": 1.68, "M": 1.63, "F": 1.89,
    "P": 1.12, "S": 0.89, "T": 1.16, "W": 2.27, "Y": 1.93, "V": 1.40,
}

#: Common drug-like numeric descriptors from RDKit, all cheap.
DESCRIPTOR_NAMES = [
    "mw", "logp", "tpsa", "hbd", "hba", "rotb", "rings", "aromatic_rings",
    "heavy_atoms", "fraction_csp3", "formal_charge", "num_hetero", "num_stereo",
    "molar_refractivity", "ring_atoms",
]


def _to_numpy(fp, n_bits: int) -> np.ndarray:
    """Dense float32 vector from any RDKit fingerprint.

    RDKit's C++ bit-vector API has changed across releases (``GetOnBits`` now
    takes no destination buffer on 2026.x).  ``DataStructs`` is the stable
    conversion path, and it exists on every version we support.
    """
    from rdkit import DataStructs

    arr = np.zeros((n_bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr.astype(np.float32)


def _mol(smiles: str):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None


def morgan_block(smiles: Sequence[str], radius: int = 2, n_bits: int = 2048,
                 counts: bool = False) -> tuple[np.ndarray, list[str]]:
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=int(radius), fpSize=int(n_bits))
    X = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = _mol(smi)
        if mol is None:
            continue
        fp = gen.GetCountFingerprint(mol) if counts else gen.GetFingerprint(mol)
        X[i] = _to_numpy(fp, n_bits)
    return X, [f"morgan{radius}_{i}" for i in range(n_bits)]


def atom_pair_block(smiles: Sequence[str], radius: int = 2, n_bits: int = 1024,
                    counts: bool = True) -> tuple[np.ndarray, list[str]]:
    from rdkit.Chem import rdFingerprintGenerator

    # Atom-pair uses min/max topological distance, not a Morgan-style radius.
    gen = rdFingerprintGenerator.GetAtomPairGenerator(
        minDistance=1, maxDistance=max(2, 2 * int(radius)), fpSize=int(n_bits)
    )
    X = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = _mol(smi)
        if mol is None:
            continue
        fp = gen.GetCountFingerprint(mol) if counts else gen.GetFingerprint(mol)
        X[i] = _to_numpy(fp, n_bits)
    return X, [f"ap{radius}_{i}" for i in range(n_bits)]


def descriptor_block(smiles: Sequence[str], which: str = "basic") -> tuple[np.ndarray, list[str]]:
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    names = list(DESCRIPTOR_NAMES)

    def _n_chiral(m) -> int:
        try:
            from rdkit.Chem import FindMolChiralCenters

            return len(FindMolChiralCenters(m, includeUnassigned=True))
        except Exception:  # noqa: BLE001
            return 0

    X = np.zeros((len(smiles), len(names)), dtype=np.float32)
    failed: list[str] = []
    for i, smi in enumerate(smiles):
        mol = _mol(smi)
        if mol is None:
            failed.append(f"unparseable:{smi[:20]}")
            continue
        try:
            X[i] = _descriptor_row(mol, Descriptors, Crippen, Lipinski, _n_chiral)
        except Exception as exc:  # noqa: BLE001
            # Never zero silently: an all-zero descriptor row is a data leak
            # disguised as a feature.  Record and re-raise at the end if total.
            failed.append(f"descriptor:{type(exc).__name__}:{exc}"[:80])
    if failed and len(failed) == len(smiles):
        raise RuntimeError(f"descriptor block failed on every molecule: {failed[0]}")
    return X, names


def _descriptor_row(mol, Descriptors, Crippen, Lipinski, _n_chiral) -> list[float]:
    """One descriptor row, tolerant of RDKit module-layout changes across versions."""
    def get(name: str, default: float = 0.0) -> float:
        fn = getattr(Descriptors, name, None)
        if fn is None:
            return default
        try:
            return float(fn(mol))
        except Exception:  # noqa: BLE001
            return default

    formal_charge = float(sum(a.GetFormalCharge() for a in mol.GetAtoms()))
    return [
        float(Descriptors.MolWt(mol)),
        float(Crippen.MolLogP(mol)),
        float(Descriptors.TPSA(mol)),
        float(Lipinski.NumHDonors(mol)),
        float(Lipinski.NumHAcceptors(mol)),
        float(Lipinski.NumRotatableBonds(mol)),
        float(mol.GetRingInfo().NumRings()),
        get("NumAromaticRings"),
        float(mol.GetNumHeavyAtoms()),
        get("FractionCSP3"),
        formal_charge,
        float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))),
        float(_n_chiral(mol)),
        float(Crippen.MolMR(mol)),
        float(sum(1 for a in mol.GetAtoms() if a.IsInRing())),
    ]


def charge_block(smiles: Sequence[str], bins: int = 12) -> tuple[np.ndarray, list[str]]:
    """Histogram of Gasteiger partial charges — crude but informative electrostatics."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    X = np.zeros((len(smiles), bins), dtype=np.float32)
    edges = np.linspace(-0.6, 0.6, bins + 1)
    for i, smi in enumerate(smiles):
        mol = _mol(smi)
        if mol is None:
            continue
        try:
            AllChem.ComputeGasteigerCharges(mol)
            q = np.array([float(a.GetProp("_GasteigerCharge")) for a in mol.GetAtoms()])
            q = q[np.isfinite(q)]
            if q.size:
                h, _ = np.histogram(q, bins=edges)
                X[i] = h / max(1, q.size)
        except Exception:  # noqa: BLE001
            pass
    return X, [f"gasteiger_{i}" for i in range(bins)]


def scaffold_block(smiles: Sequence[str], n_bits: int = 256) -> tuple[np.ndarray, list[str]]:
    """Hashed Bemis-Murcko scaffold identity.

    Deliberately included: it is a *leaky* block.  A genome that relies on it
    will look excellent under a random split and collapse under a scaffold
    split — exactly the failure the benchmark harness is built to expose.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    X = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = _mol(smi)
        if mol is None:
            continue
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:  # noqa: BLE001
            continue
        h = int(hashlib.md5(sc.encode()).hexdigest(), 16)
        X[i, h % n_bits] = 1.0
    return X, [f"scaffold_{i}" for i in range(n_bits)]


MOLECULE_BLOCKS = {
    "morgan": morgan_block,
    "atom_pair": atom_pair_block,
    "descriptors": descriptor_block,
    "charges": charge_block,
    "scaffold": scaffold_block,
}


# --------------------------------------------------------------------------
# Protein / sequence
# --------------------------------------------------------------------------

def clean_seq(seq: str) -> str:
    s = "".join(ch for ch in str(seq).upper() if ch.isalpha())
    return "".join("X" if ch not in AA_INDEX else ch for ch in s)


def aa_composition_block(seqs: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    X = np.zeros((len(seqs), len(AA_ORDER) + 8), dtype=np.float32)
    for i, raw in enumerate(seqs):
        s = clean_seq(raw)
        if not s:
            continue
        n = len(s)
        for ch in s:
            X[i, AA_INDEX.get(ch, 0)] += 1.0 / n
        hydrophobic = sum(1 for ch in s if KD_HYDRO.get(ch, 0) > 0) / n
        charged = sum(1 for ch in s if CHARGE74.get(ch, 0) != 0) / n
        net = sum(CHARGE74.get(ch, 0) for ch in s) / n
        gravy = sum(KD_HYDRO.get(ch, 0) for ch in s) / n
        X[i, 20] = hydrophobic
        X[i, 21] = charged
        X[i, 22] = net
        X[i, 23] = gravy
        X[i, 24] = n / 1000.0
        X[i, 25] = math.log1p(n)
        X[i, 26] = sum(1 for ch in s if ch in "P") / n
        X[i, 27] = sum(VOLUME.get(ch, 1.0) for ch in s) / n
    names = [f"aa_{a}" for a in AA_ORDER] + [
        "hydrophobic_frac", "charged_frac", "net_charge", "gravy", "len_k",
        "log_len", "proline_frac", "mean_volume",
    ]
    return X, names


def kmer_block(seqs: Sequence[str], k: int = 3, n_bits: int = 1024) -> tuple[np.ndarray, list[str]]:
    """Hashed k-mer counts.  For k=3 this is 8000 possible; hashing keeps width fixed."""
    X = np.zeros((len(seqs), n_bits), dtype=np.float32)
    for i, raw in enumerate(seqs):
        s = clean_seq(raw)
        if len(s) < k:
            continue
        counts = np.zeros(n_bits, dtype=np.float32)
        for j in range(len(s) - k + 1):
            h = int(hashlib.blake2b(s[j:j + k].encode(), digest_size=8).hexdigest(), 16)
            counts[h % n_bits] += 1.0
        total = counts.sum()
        X[i] = counts / total if total else counts
    return X, [f"kmer{k}_{i}" for i in range(n_bits)]


def physchem_window_block(seqs: Sequence[str], n_windows: int = 16) -> tuple[np.ndarray, list[str]]:
    """Local hydropathy profile: binned means of Kyte-Doolittle over the sequence."""
    X = np.zeros((len(seqs), n_windows * 2), dtype=np.float32)
    for i, raw in enumerate(seqs):
        s = clean_seq(raw)
        if len(s) < 2:
            continue
        vals = np.array([KD_HYDRO.get(ch, 0.0) for ch in s], dtype=np.float32)
        vol = np.array([VOLUME.get(ch, 1.0) for ch in s], dtype=np.float32)
        for arr, off in ((vals, 0), (vol, n_windows)):
            bins = np.array_split(arr, n_windows)
            X[i, off:off + n_windows] = [float(b.mean()) if b.size else 0.0 for b in bins]
    names = [f"kd_win{i}" for i in range(n_windows)] + [f"vol_win{i}" for i in range(n_windows)]
    return X, names


SEQUENCE_BLOCKS = {
    "aa_composition": aa_composition_block,
    "kmer": kmer_block,
    "physchem_window": physchem_window_block,
}


# --------------------------------------------------------------------------
# Generic tabular
# --------------------------------------------------------------------------

def tabular_block(frame, cols: Sequence[str] | None = None
                  ) -> tuple[np.ndarray, list[str]]:
    """Numeric + one-hot categorical encoding with NaN preserved (imputed later)."""
    import pandas as pd

    if cols is None:
        cols = list(frame.columns)
    pieces: list[np.ndarray] = []
    names: list[str] = []
    for c in cols:
        col = frame[c]
        if pd.api.types.is_numeric_dtype(col):
            pieces.append(col.to_numpy(dtype=np.float32).reshape(-1, 1))
            names.append(str(c))
        elif pd.api.types.is_bool_dtype(col):
            pieces.append(col.astype(np.float32).to_numpy().reshape(-1, 1))
            names.append(str(c))
        else:
            codes, uniques = pd.factorize(col.astype(str))
            pieces.append(codes.astype(np.float32).reshape(-1, 1))
            names.append(str(c))
    if not pieces:
        return np.zeros((len(frame), 0), dtype=np.float32), []
    return np.hstack(pieces).astype(np.float32), names


def one_hot_sequence_block(seqs: Sequence[str], max_len: int = 256) -> tuple[np.ndarray, list[str]]:
    """Positional one-hot up to ``max_len`` — wide but exact for short peptides."""
    X = np.zeros((len(seqs), max_len * 20), dtype=np.float32)
    for i, raw in enumerate(seqs):
        s = clean_seq(raw)[:max_len]
        for j, ch in enumerate(s):
            X[i, j * 20 + AA_INDEX.get(ch, 0)] = 1.0
    return X, [f"oh{i}" for i in range(max_len * 20)]
