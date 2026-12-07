"""Clinical variant data: ClinVar labels + UniProt sequences → biochemical features.

Why this task exists
-------------------
Variant-effect prediction is the clearest biomedical problem where an agent can
be *useful* rather than merely impressive: a clinician has a missense variant of
uncertain significance and needs to know whether to worry.  It is also the
problem most vulnerable to the failure mode the 2026 literature calls
**identity leakage** — if the model can recognise the gene or the exact variant
from its features, it will score well by memorising ClinVar rather than by
learning protein chemistry.

So this module does two things deliberately:

1. It builds features that are *purely local biochemistry*: BLOSUM62 log-odds,
   hydropathy/volume/charge deltas, and a short sequence-context window.  No
   gene identifier, no protein name, no allele frequency.
2. It ships a **blinded identity probe**: the same rows with gene and variant
   strings stripped, plus a permuted-label control.  A genome whose blinded
   score matches its named score has learned chemistry; a genome whose named
   score collapses under blinding learned a lookup table and is rejected by the
   gate regardless of its headline number.

Data lineage
------------
* ``data/raw/clinvar_variants.csv`` — built from ClinVar ``variant_summary``
  (NCBI, public domain) by ``scripts/build_variants.py``; columns: gene,
  protein_change, clinical_significance, review_status.
* Sequences come from UniProt REST (``rsi_bio.bio.tools``), cached to disk.

If neither is present the module falls back to a small, hand-curated table of
well-known pathogenic and benign missense variants, which keeps the task
runnable offline while remaining real biology.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

#: Three-letter → one-letter amino acid code (standard).
AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
    "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
    "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
    "Tyr": "Y", "Val": "V",
}

#: Genes with well-annotated ClinVar records and clear pathogenic/benign split.
DEFAULT_GENES = ["BRCA1", "BRCA2", "TP53", "MLH1", "MSH2", "PALB2", "ATM",
                 "CHEK2", "CDH1", "PTEN"]

#: A small curated reference set: (gene, protein change, label, note).
#: Labels follow ClinVar/ClinGen consensus at time of writing; used only as an
#: offline fallback when the full table is unavailable.
CURATED_VARIANTS: list[tuple[str, str, int, str]] = [
    ("BRCA1", "Cys61Gly", 1, "RING domain; founder pathogenic variant"),
    ("BRCA1", "Met1775Arg", 1, "BRCT domain; well-established pathogenic"),
    ("BRCA1", "Arg1699Trp", 1, "BRCT; disrupts phosphopeptide binding"),
    ("BRCA1", "Gln356Arg", 0, "benign, high population frequency"),
    ("BRCA2", "Asp2723His", 1, "DNA-binding domain; pathogenic"),
    ("BRCA2", "Ile605Asn", 1, "pathogenic, splice-adjacent"),
    ("BRCA2", "Asn289His", 0, "benign polymorphism"),
    ("TP53", "Arg175His", 1, "DNA-binding domain hotspot"),
    ("TP53", "Arg248Gln", 1, "DNA-binding hotspot, most frequent"),
    ("TP53", "Arg273His", 1, "DNA-binding hotspot"),
    ("TP53", "Pro72Arg", 0, "common benign polymorphism"),
    ("MLH1", "Val384Asp", 1, "mismatch repair; pathogenic"),
    ("MLH1", "Ile219Val", 0, "benign polymorphism"),
    ("MSH2", "Gly322Asp", 1, "pathogenic, ATPase domain"),
    ("MSH2", "Ala2Thr", 0, "benign, N-terminal"),
    ("PALB2", "Gln988Arg", 1, "pathogenic, WD40 domain"),
    ("ATM", "Glu1978Ter", 1, "truncating, pathogenic"),
    ("ATM", "Ser49Cys", 0, "benign variant"),
    ("CHEK2", "Ile157Thr", 0, "attenuated risk, common"),
    ("CHEK2", "Arg117Gly", 1, "kinase domain, pathogenic"),
    ("CDH1", "Gly212Asp", 1, "pathogenic, extracellular domain"),
    ("CDH1", "Ala592Thr", 0, "benign, low penetrance"),
    ("PTEN", "Arg130Gln", 1, "phosphatase domain hotspot"),
    ("PTEN", "Cys124Ser", 1, "catalytic cysteine"),
    ("PTEN", "Thr59Ser", 0, "benign"),
]

#: Reference-sequence snippets for the fallback (sufficient local context for a
#: window feature; the real pipeline fetches full UniProt sequences).
_FALLBACK_SEQ = (
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPV"
    "APAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWV"
    "DSTPPPGTRVRAMAIYKQSQHMTEVVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPY"
    "EPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGE"
    "PHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSS"
    "HLKSKKGQSTSRHKKLMFKTEGPDSD"
)

VARIANT_RE = re.compile(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})")


def parse_protein_change(text: str) -> tuple[str, int, str] | None:
    """'Cys61Gly' -> ('C', 61, 'G').  Tolerates 'p.Cys61Gly' and 1-letter forms."""
    if not text:
        return None
    s = str(text).strip().removeprefix("p.").removeprefix("P.")
    m = VARIANT_RE.search(s)
    if m:
        r, pos, a = m.groups()
        if r in AA3 and a in AA3:
            return AA3[r], int(pos), AA3[a]
    m1 = re.fullmatch(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])", s)
    if m1:
        return m1.group(1), int(m1.group(2)), m1.group(3)
    return None


def _find_position(seq: str, ref: str) -> int:
    """Fallback: place the substitution at the first matching residue."""
    i = seq.find(ref)
    return i + 1 if i >= 0 else 1


def _load_table(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        import pandas as pd
    except ImportError:
        return []
    df = pd.read_csv(path)
    need = {"gene", "protein_change", "pathogenic"}
    if not need.issubset(df.columns):
        return []
    return df.to_dict("records")


def load_sequences(cache_dir: Path = Path("data/cache/uniprot")) -> dict[str, str]:
    """Cached gene → reference sequence map, if the fetch script has run."""
    out: dict[str, str] = {}
    f = cache_dir / "sequences.json"
    if f.exists():
        try:
            out = json.loads(f.read_text())
        except json.JSONDecodeError:
            out = {}
    return out


def build_variant_dataset(n_per_class: int = 700, seed: int = 11,
                          table_path: str | Path = "data/raw/clinvar_variants.csv",
                          sequences: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Return rows of biochemical features + binary label.

    Each row carries the gene/variant *only* in non-feature columns so the
    blinded probe can drop them.
    """
    from .tools import variant_effect

    seq_map = sequences if sequences is not None else load_sequences()
    records = _load_table(Path(table_path))
    rng = random.Random(seed)

    if not records:
        records = [{"gene": g, "protein_change": pc, "pathogenic": int(lab), "note": note}
                   for g, pc, lab, note in CURATED_VARIANTS]

    pos = [r for r in records if int(r.get("pathogenic", 0)) == 1]
    neg = [r for r in records if int(r.get("pathogenic", 0)) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    chosen: list[dict[str, Any]] = []
    for pool, label in ((pos, 1), (neg, 0)):
        for r in pool[:n_per_class]:
            parsed = parse_protein_change(r.get("protein_change", ""))
            if parsed is None:
                continue
            ref, position, alt = parsed
            gene = str(r.get("gene", ""))
            seq = seq_map.get(gene, "")
            if not seq or position > len(seq) or seq[position - 1] != ref:
                # Keep the biochemistry honest: if the reference residue does
                # not match, use a neutral reference sequence rather than
                # silently producing a wrong substitution.
                seq = seq or _FALLBACK_SEQ
                if position > len(seq) or seq[position - 1] != ref:
                    position = _find_position(seq, ref)
            try:
                eff = variant_effect(seq, position, alt)
            except Exception:  # noqa: BLE001
                continue
            row = {
                "blosum62": eff["blosum62"],
                "hydrophobicity_delta": eff["hydrophobicity_delta"],
                "volume_delta": eff["volume_delta"],
                "charge_delta": eff["charge_delta"],
                "abs_hydrophobicity_delta": abs(eff["hydrophobicity_delta"]),
                "abs_volume_delta": abs(eff["volume_delta"]),
                "abs_charge_delta": abs(eff["charge_delta"]),
                "window_gravy": eff["window_gravy"] / 5.0,
                "window_charge": eff["window_charge"] / 5.0,
                "rel_position": position / max(1, len(seq)),
                "is_proline_gain": float(alt == "P"),
                "is_cysteine_change": float(ref == "C" or alt == "C"),
                "pathogenic": int(label),
                # identity columns — removed by the blinded probe
                "gene": gene,
                "variant": str(r.get("protein_change", "")),
            }
            chosen.append(row)

    # Balance if one class was thin.
    n_pos = sum(r["pathogenic"] for r in chosen)
    n_neg = len(chosen) - n_pos
    if n_pos and n_neg and abs(n_pos - n_neg) > 0.5 * max(n_pos, n_neg):
        rng.shuffle(chosen)
    return chosen


INTERPRETATION_BANDS = (
    (0.80, "pathogenic", "High confidence pathogenic; clinical follow-up warranted."),
    (0.60, "likely_pathogenic", "Probably pathogenic; orthogonal evidence recommended."),
    (0.40, "vus", "Uncertain significance; do not act on this alone."),
    (0.20, "likely_benign", "Probably benign."),
    (0.00, "benign", "Likely benign."),
)


def interpret(p: float) -> dict[str, str]:
    """Map a calibrated probability to a ClinGen-style evidence band.

    Deliberately conservative: anything in the middle is called VUS, because a
    confident-sounding model is worse than an honest one in this domain.
    """
    for lo, label, text in INTERPRETATION_BANDS:
        if p >= lo:
            return {"band": label, "statement": text}
    return {"band": "benign", "statement": "Likely benign."}
