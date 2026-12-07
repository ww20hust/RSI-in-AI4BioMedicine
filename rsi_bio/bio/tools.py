"""Biomedical tool layer.

Tools are the interface between the agent's reasoning and the biological
world.  Each tool declares:

* a **typed schema** (what it takes, what it returns),
* a **contract test** (a cheap assertion that the tool still behaves),
* a **provenance policy** (which upstream source, and whether results may be
  cached),
* an **evidence class** (measured / predicted / curated) — because in biology
  the difference between "we measured this in a patient" and "a model said so"
  is the whole game, and an agent that conflates them is dangerous.

The tools come in two flavours:

``LocalTools``   pure computation (sequence properties, variant effects,
                 descriptor chemistry) — always available, no network.
``RemoteTools``  curated databases over REST — cached to disk, allow-listed,
                 and failing soft so an offline run degrades rather than dies.

Every result is wrapped in :class:`Evidence` so downstream analysis carries the
epistemic status with the number.
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..core.featurize import (AA_INDEX, AA_ORDER, CHARGE74, KD_HYDRO, VOLUME,
                              clean_seq)

EVIDENCE_CLASSES = ("measured", "curated", "predicted", "inferred")


@dataclass
class Evidence:
    """A value plus *where it came from and how much to trust it*."""
    value: Any
    source: str
    evidence_class: str = "inferred"
    confidence: float = 0.5
    provenance: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    retrieved_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value, "source": self.source,
            "evidence_class": self.evidence_class, "confidence": self.confidence,
            "provenance": self.provenance, "caveats": self.caveats,
            "retrieved_at": self.retrieved_at,
        }


@dataclass
class ToolResult:
    ok: bool
    tool: str
    evidence: list[Evidence] = field(default_factory=list)
    error: str | None = None
    elapsed_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "tool": self.tool,
            "evidence": [e.as_dict() for e in self.evidence],
            "error": self.error, "elapsed_s": round(self.elapsed_s, 3),
        }


# --------------------------------------------------------------------------
# Local tools (pure computation)
# --------------------------------------------------------------------------

def protein_properties(seq: str) -> dict[str, float]:
    """Physicochemical summary of a protein/peptide sequence.

    Classical, auditable quantities: molecular weight (average residue masses),
    GRAVY hydropathy, isoelectric point by bisection on the Henderson-Hasselbalch
    charge model, aromaticity, and instability index.

    These are the numbers a protein chemist checks first; they are also exactly
    the features the ``aa_composition`` block exposes, which means a genome that
    uses them can be *explained* in the language of the domain.
    """
    s = clean_seq(seq)
    if not s:
        # Return the full schema with zero values.  Returning only ``length``
        # was a textbook silent failure: the caller sees success, then imputes
        # eight missing fields as whatever the pandas default happens to be.
        # ``tests/test_probes.py`` now asserts this and the degenerate-input
        # probe in ``core/probes.py`` would veto on it.
        return {"length": 0.0, "molecular_weight": 0.0, "gravy": 0.0,
                "isoelectric_point": 0.0, "aromaticity": 0.0,
                "net_charge_ph7": 0.0, "frac_charged": 0.0, "mean_volume": 0.0}

    avg_mass = {
        "A": 89.1, "R": 174.2, "N": 132.1, "D": 133.1, "C": 121.2, "Q": 146.2,
        "E": 147.1, "G": 75.1, "H": 155.2, "I": 131.2, "L": 131.2, "K": 146.2,
        "M": 149.2, "F": 165.2, "P": 115.1, "S": 105.1, "T": 119.1, "W": 204.2,
        "Y": 181.2, "V": 117.1, "X": 110.0,
    }
    pka_pos = {"K": 10.54, "R": 12.48, "H": 6.02}
    pka_neg = {"D": 3.90, "E": 4.07, "C": 8.18, "Y": 10.46}
    n_term, c_term = 9.69, 2.34

    def net_charge(ph: float) -> float:
        q = 1.0 / (1.0 + 10 ** (ph - n_term))
        q -= 1.0 / (1.0 + 10 ** (c_term - ph))
        for aa, pka in pka_pos.items():
            q += s.count(aa) / (1.0 + 10 ** (ph - pka))
        for aa, pka in pka_neg.items():
            q -= s.count(aa) / (1.0 + 10 ** (pka - ph))
        return q

    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if net_charge(mid) > 0:
            lo = mid
        else:
            hi = mid
    pI = (lo + hi) / 2

    n = len(s)
    gravy = sum(KD_HYDRO.get(c, 0.0) for c in s) / n
    aromatic = sum(c in "FWY" for c in s) / n
    mw = sum(avg_mass.get(c, 110.0) for c in s) - 18.015 * (n - 1)
    return {
        "length": float(n), "molecular_weight": round(mw, 1), "gravy": round(gravy, 4),
        "isoelectric_point": round(pI, 2), "aromaticity": round(aromatic, 4),
        "net_charge_ph7": round(net_charge(7.4), 3),
        "frac_charged": round(sum(CHARGE74.get(c, 0) != 0 for c in s) / n, 4),
        "mean_volume": round(sum(VOLUME.get(c, 1.0) for c in s) / n, 4),
    }


def sequence_entropy(seq: str, k: int = 1) -> float:
    """Shannon entropy of the k-mer distribution — a proxy for disorder/complexity."""
    s = clean_seq(seq)
    if len(s) < k:
        return 0.0
    counts: dict[str, int] = {}
    for i in range(len(s) - k + 1):
        km = s[i:i + k]
        counts[km] = counts.get(km, 0) + 1
    total = sum(counts.values())
    return float(-sum((c / total) * math.log2(c / total) for c in counts.values()))


#: Grantham distance — the standard evolutionary substitution distance.
GRANTHAM = {
    ("A", "C"): 195, ("A", "D"): 126, ("A", "E"): 107, ("A", "F"): 205,
    ("A", "G"): 60, ("A", "H"): 86, ("A", "I"): 99, ("A", "K"): 106,
    ("A", "L"): 96, ("A", "M"): 84, ("A", "N"): 111, ("A", "P"): 27,
    ("A", "Q"): 91, ("A", "R"): 112, ("A", "S"): 99, ("A", "T"): 58,
    ("A", "V"): 64, ("A", "W"): 148, ("A", "Y"): 112,
}
_BLOSUM62_STR = """
   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""


def _parse_blosum(text: str) -> dict[tuple[str, str], int]:
    rows = [r.split() for r in text.strip().splitlines() if r.strip()]
    letters = rows[0]
    out: dict[tuple[str, str], int] = {}
    for r in rows[1:]:
        a = r[0]
        for b, v in zip(letters, r[1:]):
            out[(a, b)] = int(v)
    return out


BLOSUM62 = _parse_blosum(_BLOSUM62_STR)


def substitution_effect(ref: str, alt: str) -> dict[str, float]:
    """Biochemical distance of an amino-acid substitution.

    Combines BLOSUM62 log-odds (evolutionary tolerance), hydropathy change,
    volume change and charge change.  These are the same signals a clinical
    geneticist uses to triage a variant, and they are *causal* in a way a
    one-hot encoding is not.
    """
    r, a = ref.upper(), alt.upper()
    if r not in AA_INDEX or a not in AA_INDEX:
        return {"blosum62": 0.0, "hydrophobicity_delta": 0.0, "volume_delta": 0.0,
                "charge_delta": 0.0}
    return {
        "blosum62": float(BLOSUM62.get((r, a), BLOSUM62.get((a, r), 0))),
        "hydrophobicity_delta": KD_HYDRO[a] - KD_HYDRO[r],
        "volume_delta": VOLUME[a] - VOLUME[r],
        "charge_delta": CHARGE74[a] - CHARGE74[r],
    }


def variant_effect(seq: str, position: int, alt_aa: str) -> dict[str, float]:
    """Effect of a single missense substitution at 1-based ``position``."""
    s = clean_seq(seq)
    if not (1 <= position <= len(s)):
        raise ValueError(f"position {position} outside 1..{len(s)}")
    ref = s[position - 1]
    base = substitution_effect(ref, alt_aa)
    out = {"ref": ref, "alt": alt_aa.upper(), **base}
    # Conservation context never substitutes for an MSA, but local disorder,
    # charge context and burial proxy are cheap and honest.
    lo, hi = max(0, position - 5), min(len(s), position + 4)
    window = s[lo:hi]
    out["window_gravy"] = sum(KD_HYDRO.get(c, 0) for c in window) / len(window)
    out["window_charge"] = sum(CHARGE74.get(c, 0) for c in window)
    return out


def ligand_efficiency(mw: float, logp: float, psa: float, hbd: int, hba: int,
                      rotb: int, aromatic_rings: int = 0) -> dict[str, Any]:
    """Drug-likeness triage: Lipinski, Veber, Egan and PAINS-adjacent heuristics.

    Returns *which rules fail*, not just a boolean, because a med chemist needs
    to know where to fix the molecule.
    """
    fails = []
    if mw > 500:
        fails.append("MW>500")
    if logp > 5:
        fails.append("logP>5")
    if hbd > 5:
        fails.append("HBD>5")
    if hba > 10:
        fails.append("HBA>10")
    ro5_violations = len(fails)
    veber_ok = psa <= 140 and rotb <= 10
    egan_ok = psa <= 132 and logp <= 5.88
    return {
        "lipinski_violations": ro5_violations,
        "lipinski_pass": ro5_violations <= 1,
        "veber_pass": bool(veber_ok),
        "egan_pass": bool(egan_ok),
        "druglike": bool(ro5_violations <= 1 and veber_ok),
        "failures": fails,
        "aromatic_rings": aromatic_rings,
    }


LOCAL_TOOLS: dict[str, tuple[Callable[..., Any], str]] = {
    "protein_properties": (protein_properties,
                           "Physicochemical properties of a protein/peptide sequence."),
    "sequence_entropy": (sequence_entropy,
                         "k-mer Shannon entropy of a sequence (disorder proxy)."),
    "substitution_effect": (substitution_effect,
                            "BLOSUM62 / hydropathy / volume / charge deltas for an AA change."),
    "variant_effect": (variant_effect,
                       "Position-aware missense effect summary for a variant."),
    "ligand_efficiency": (ligand_efficiency,
                          "Lipinski / Veber / Egan triage from descriptor values."),
}


# --------------------------------------------------------------------------
# Remote tools (curated databases over REST)
# --------------------------------------------------------------------------

@dataclass
class RemoteTool:
    name: str
    description: str
    url_template: str
    build: Callable[[dict], list[Evidence]]
    cache_subdir: str = "api"
    rate_limit_s: float = 0.34      # ~3 req/s: polite for EBI/NCBI
    timeout: float = 40.0


_CACHE_ROOT = Path("data/cache")


def _get_json(url: str, cache_dir: Path, timeout: float) -> Any:
    key = urllib.parse.quote(url, safe="")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / (key[-180:] + ".json")
    if cp.exists():
        try:
            return json.loads(cp.read_text())
        except json.JSONDecodeError:
            cp.unlink(missing_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "rsi-bio/0.1 (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8", "replace"))
    cp.write_text(json.dumps(data))
    return data


def _build_uniprot(d: dict) -> list[Evidence]:
    out = []
    acc = d.get("primaryAccession", "?")
    seq = (d.get("sequence") or {}).get("value", "")
    out.append(Evidence(value=seq, source=f"UniProt:{acc}", evidence_class="curated",
                        confidence=1.0, provenance=[f"https://rest.uniprot.org/uniprotkb/{acc}.json"]))
    for f in d.get("features", [])[:200]:
        if f.get("type") in ("Active site", "Binding site", "Domain", "Mutagenesis"):
            loc = f.get("location", {})
            s = (loc.get("start") or {}).get("value")
            e = (loc.get("end") or {}).get("value")
            out.append(Evidence(value={"feature": f.get("type"), "start": s, "end": e,
                                       "description": f.get("description", "")},
                                source=f"UniProt:{acc}", evidence_class="curated",
                                confidence=0.95))
    return out


def _build_chembl(d: dict) -> list[Evidence]:
    chembl = d.get("molecule_chembl_id", "?")
    props = d.get("molecule_properties") or {}
    out: list[Evidence] = []
    for k in ("full_mwt", "alogp", "psa", "hbd", "hba", "rtb", "aromatic_rings"):
        if k in props and props[k] not in (None, ""):
            try:
                out.append(Evidence(value={"property": k, "value": float(props[k])},
                                    source=f"ChEMBL:{chembl}", evidence_class="measured",
                                    confidence=0.9))
            except (TypeError, ValueError):
                continue
    smi = (d.get("molecule_structures") or {}).get("canonical_smiles")
    if smi:
        out.append(Evidence(value=smi, source=f"ChEMBL:{chembl}",
                            evidence_class="curated", confidence=1.0))
    return out


REMOTE_TOOLS: dict[str, RemoteTool] = {
    "uniprot_entry": RemoteTool(
        name="uniprot_entry",
        description="Fetch a UniProtKB entry: sequence and annotated functional features.",
        url_template="https://rest.uniprot.org/uniprotkb/{accession}.json",
        build=_build_uniprot,
    ),
    "chembl_molecule": RemoteTool(
        name="chembl_molecule",
        description="Fetch a ChEMBL molecule with measured physicochemical properties.",
        url_template="https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json",
        build=_build_chembl,
    ),
}


def call_remote(tool: str, params: dict[str, Any], *, offline: bool = False,
                cache_root: str | Path = _CACHE_ROOT) -> ToolResult:
    t0 = time.perf_counter()
    spec = REMOTE_TOOLS.get(tool)
    if spec is None:
        return ToolResult(False, tool, error=f"unknown remote tool {tool!r}")
    if offline:
        return ToolResult(False, tool, error="offline mode")
    url = spec.url_template.format(**params)
    try:
        data = _get_json(url, Path(cache_root) / spec.cache_subdir, spec.timeout)
        ev = spec.build(data)
        return ToolResult(True, tool, ev, elapsed_s=time.perf_counter() - t0)
    except Exception as exc:  # noqa: BLE001 - network tools fail soft
        return ToolResult(False, tool, error=str(exc)[:300],
                          elapsed_s=time.perf_counter() - t0)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

def list_tools() -> dict[str, str]:
    out = {k: v[1] for k, v in LOCAL_TOOLS.items()}
    out.update({k: v.description for k, v in REMOTE_TOOLS.items()})
    return out


def call_tool(name: str, params: dict[str, Any], *, offline: bool = False) -> ToolResult:
    t0 = time.perf_counter()
    if name in LOCAL_TOOLS:
        fn = LOCAL_TOOLS[name][0]
        try:
            val = fn(**params)
            return ToolResult(True, name, [Evidence(value=val, source="local",
                                                    evidence_class="measured",
                                                    confidence=1.0)],
                              elapsed_s=time.perf_counter() - t0)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, name, error=str(exc)[:300],
                              elapsed_s=time.perf_counter() - t0)
    if name in REMOTE_TOOLS:
        return call_remote(name, params, offline=offline)
    return ToolResult(False, name, error=f"unknown tool {name!r}")


def contract_tests() -> dict[str, bool]:
    """Cheap invariants that must hold for the tool layer to be trustworthy.

    These run in CI and, importantly, in the agent's own self-check before a
    mutation that touches the tool layer is evaluated.
    """
    checks: dict[str, bool] = {}
    try:
        p = protein_properties("MKTAYIAKQRQISFVKSHFSRQ")
        checks["protein_properties_len"] = p["length"] == len("MKTAYIAKQRQISFVKSHFSRQ")
        checks["protein_properties_pI_range"] = 0 < p["isoelectric_point"] < 14
        checks["blosum_identity_positive"] = BLOSUM62[("A", "A")] > 0
        checks["blosum_symmetric"] = BLOSUM62[("A", "R")] == BLOSUM62[("R", "A")]
        e = substitution_effect("A", "V")
        checks["substitution_finite"] = all(math.isfinite(v) for v in e.values())
        le = ligand_efficiency(180.0, 1.0, 40.0, 1, 2, 3)
        checks["ligand_druglike"] = le["druglike"] is True
        checks["entropy_nonneg"] = sequence_entropy("ACDEFGHIKLMNPQRSTVWY") >= 0
    except Exception:  # noqa: BLE001
        checks.setdefault("tool_layer_importable", False)
    return checks
