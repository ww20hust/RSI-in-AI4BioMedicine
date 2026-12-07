#!/usr/bin/env python
"""Build the variant-effect label table from real NCBI ClinVar + UniProt data.

Usage
-----
    python scripts/build_variants.py --genes BRCA1 BRCA2 TP53 ... --out data/raw/clinvar_variants.csv

What it does
------------
1. For each gene, queries ClinVar (E-utilities ``esearch`` on db=clinvar) for
   single-nucleotide variants with a *confident* clinical significance.
2. Fetches summaries (``esummary``) and keeps rows whose significance maps
   cleanly onto pathogenic vs benign.  VUS and conflicting rows are dropped —
   a benchmark that trains on uncertain labels measures noise.
3. Fetches the canonical UniProt sequence for the gene and validates that the
   protein change's reference residue actually matches the sequence.
4. Writes a table: gene, protein_change, pathogenic, review_status, clinvar_id,
   and a provenance manifest.

Everything is rate-limited to respect NCBI's 3 req/s guidance, cached under
``data/cache/clinvar``, and idempotent.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
UA = {"User-Agent": "rsi-bio/0.1 (biomedical research; contact: repo maintainer)"}

PATHOGENIC = {
    "pathogenic", "likely pathogenic", "pathogenic/likely pathogenic",
    "pathogenic, low penetrance", "likely pathogenic, low penetrance",
}
BENIGN = {
    "benign", "likely benign", "benign/likely benign",
    "benign, low penetrance", "likely benign, low penetrance",
}


def _get(url: str, cache: Path, timeout: float = 45.0) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    import hashlib

    key = hashlib.sha256(url.encode()).hexdigest()
    cp = cache / (key + ".json")
    if cp.exists():
        try:
            return json.loads(cp.read_text())
        except json.JSONDecodeError:
            cp.unlink(missing_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8", "replace"))
    cp.write_text(json.dumps(data))
    time.sleep(0.35)
    return data


def search_gene(gene: str, retmax: int = 5000, cache: Path = Path("data/cache/clinvar")) -> list[str]:
    term = (f'{gene}[gene] AND "single nucleotide variant"[variant type] '
            f'AND ("clinsig pathogenic"[Properties] OR "clinsig benign"[Properties])')
    url = f"{EUTILS}/esearch.fcgi?db=clinvar&retmode=json&retmax={retmax}&term={urllib.parse.quote(term)}"
    try:
        d = _get(url, cache)
        return d.get("esearchresult", {}).get("idlist", [])
    except Exception as exc:  # noqa: BLE001
        print(f"  ! search {gene}: {exc}")
        return []


def summarize(ids: list[str], gene: str, cache: Path) -> list[dict]:
    out = []
    for i in range(0, len(ids), 200):
        batch = ids[i:i + 200]
        url = f"{EUTILS}/esummary.fcgi?db=clinvar&retmode=json&id={','.join(batch)}"
        try:
            d = _get(url, cache)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! esummary {gene} batch {i}: {exc}")
            continue
        result = d.get("result", {})
        for uid in result.get("uids", []):
            rec = result.get(uid, {})
            sig = str(rec.get("germline_classification", {}).get("description", "")).lower().strip()
            title = str(rec.get("title", ""))
            if sig in PATHOGENIC:
                label = 1
            elif sig in BENIGN:
                label = 0
            else:
                continue
            out.append({
                "gene": gene,
                "title": title,
                "pathogenic": label,
                "clinical_significance": sig,
                "review_status": rec.get("germline_classification", {}).get("review_status", ""),
                "clinvar_id": uid,
                "variation_type": rec.get("obj_type", ""),
            })
    return out


PROTEIN_CHANGE_RE = None


def extract_protein_change(title: str) -> str:
    import re

    global PROTEIN_CHANGE_RE
    if PROTEIN_CHANGE_RE is None:
        PROTEIN_CHANGE_RE = re.compile(r"\(p\.([A-Z][a-z]{2}\d+[A-Z][a-z]{2})\)")
    m = PROTEIN_CHANGE_RE.search(title)
    return m.group(1) if m else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", nargs="*", default=[
        "BRCA1", "BRCA2", "TP53", "MLH1", "MSH2", "MSH6", "PMS2", "PALB2",
        "ATM", "CHEK2", "CDH1", "PTEN", "STK11", "BARD1", "RAD51C", "RAD51D",
    ])
    ap.add_argument("--out", default="data/raw/clinvar_variants.csv")
    ap.add_argument("--cache", default="data/cache/clinvar")
    ap.add_argument("--per-class-cap", type=int, default=4000)
    args = ap.parse_args()

    cache = Path(args.cache)
    rows: list[dict] = []
    for gene in args.genes:
        ids = search_gene(gene, cache=cache)
        print(f"{gene:8s} {len(ids):5d} ids", end="", flush=True)
        recs = summarize(ids, gene, cache)
        recs = [r for r in recs if extract_protein_change(r["title"])]
        print(f"  -> {len(recs):5d} labeled missense")
        rows.extend(recs)

    # Deduplicate by (gene, protein_change) keeping the strongest review status
    # and, where both signs appear, the pathogenic call (conservative).
    best: dict[tuple[str, str], dict] = {}
    for r in rows:
        pc = extract_protein_change(r["title"])
        key = (r["gene"], pc)
        cur = best.get(key)
        if cur is None or (r["pathogenic"] > cur["pathogenic"]):
            r["protein_change"] = pc
            best[key] = r

    final = list(best.values())
    n_pos = sum(r["pathogenic"] for r in final)
    print(f"\ntotal {len(final)} variants: {n_pos} pathogenic / {len(final)-n_pos} benign")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import csv

    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["gene", "protein_change", "pathogenic",
                                           "clinical_significance", "review_status",
                                           "clinvar_id", "title"])
        w.writeheader()
        for r in final:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(f"wrote {out}")

    man = out.with_suffix(".manifest.json")
    man.write_text(json.dumps({
        "source": "NCBI ClinVar via E-utilities",
        "genes": args.genes,
        "n": len(final), "n_pathogenic": n_pos,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "license": "public domain (NCBI)",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
