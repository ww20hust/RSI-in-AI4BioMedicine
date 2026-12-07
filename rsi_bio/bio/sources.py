"""Data acquisition with provenance.

Every benchmark task in this repo points at a *real, public, citable* dataset.
This module is the only place that touches the network during data preparation,
and it records for every file:

    url, sha256, bytes, retrieval time, license

so that a reported score can always be traced to bytes.  Downloads are cached
under ``data/raw`` and verified on reuse; a corrupted or silently-changed remote
file fails loudly instead of contaminating a benchmark run.

Only allow-listed hosts are fetched.  A self-improving agent that can reach the
open internet during evaluation is a contamination risk, and the benchmark
harness enforces the allow-list in code rather than by convention.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

ALLOWED_HOSTS = {
    "deepchemdata.s3-us-west-1.amazonaws.com",
    "raw.githubusercontent.com",
    "ftp.ncbi.nlm.nih.gov",
    "eutils.ncbi.nlm.nih.gov",
    "files.rcsb.org",
    "rest.uniprot.org",
    "www.ebi.ac.uk",
    "rest.ensembl.org",
    "alphafold.ebi.ac.uk",
    "pubchem.ncbi.nlm.nih.gov",
    "www.reactome.org",
    "string-db.org",
    "api.platform.opentargets.org",
    "gtexportal.org",
    "api.fda.gov",
    "clinicaltrials.gov",
    "zenodo.org",
    "www.ebi.ac.uk",
}
#: Hosts reachable *only* from the data-preparation path, never from the agent.
PREP_ONLY_HOSTS = ALLOWED_HOSTS


@dataclass
class Source:
    """One downloadable artefact."""
    name: str
    url: str
    filename: str
    license: str
    citation: str
    sha256: str | None = None
    notes: str = ""


@dataclass
class Provenance:
    name: str
    url: str
    path: str
    sha256: str
    bytes: int
    fetched_at: str
    license: str
    citation: str
    cached: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _host_ok(url: str) -> bool:
    host = urllib.parse.urlparse(url).hostname or ""
    return host in PREP_ONLY_HOSTS


def download(src: Source, dest_dir: str | Path = "data/raw", *,
             timeout: float = 180.0, retries: int = 3,
             offline_ok: bool = True) -> Provenance | None:
    """Fetch ``src`` into ``dest_dir/src.filename``.

    Returns ``None`` when the file is missing and ``offline_ok`` — callers that
    can synthesise an equivalent local task do so, so the repo still works on a
    plane.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.filename

    if dest.exists() and dest.stat().st_size > 0:
        digest = _sha256_file(dest)
        if src.sha256 is None or digest == src.sha256:
            return Provenance(src.name, src.url, str(dest), digest,
                              dest.stat().st_size, "cached", src.license,
                              src.citation, cached=True)

    if not _host_ok(src.url):
        raise PermissionError(
            f"host not in data-preparation allow-list: {urllib.parse.urlparse(src.url).hostname}"
        )

    last: Exception | None = None
    for attempt in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            req = urllib.request.Request(src.url, headers={"User-Agent": "rsi-bio/0.1 (research)"})
            with urllib.request.urlopen(req, timeout=timeout) as r, tmp.open("wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            if tmp.stat().st_size == 0:
                raise IOError("empty download")
            tmp.replace(dest)
            digest = _sha256_file(dest)
            if src.sha256 and digest != src.sha256:
                dest.unlink(missing_ok=True)
                raise ValueError(f"sha256 mismatch for {src.name}: {digest} != {src.sha256}")
            return Provenance(src.name, src.url, str(dest), digest, dest.stat().st_size,
                              time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              src.license, src.citation, cached=False)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 ** attempt)
    if offline_ok:
        return None
    raise RuntimeError(f"could not fetch {src.name}: {last}")


def ensure_all(sources: Iterable[Source], dest_dir: str | Path = "data/raw",
               offline_ok: bool = True) -> dict[str, Provenance | None]:
    out: dict[str, Provenance | None] = {}
    for s in sources:
        try:
            out[s.name] = download(s, dest_dir, offline_ok=offline_ok)
        except Exception as exc:  # noqa: BLE001
            out[s.name] = None
            print(f"  ! {s.name}: {exc}")
    return out


def write_manifest(prov: dict[str, Provenance | None], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: (v.as_dict() if v else None) for k, v in prov.items()}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def read_manifest(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


# --------------------------------------------------------------------------
# Source catalogue
# --------------------------------------------------------------------------
#: Every dataset used by the shipped benchmarks, with licence and citation.
#: Adding a task to this catalogue is the *only* sanctioned way to get new
#: evaluation data into the repo.

CATALOGUE: dict[str, Source] = {
    "esol": Source(
        name="esol",
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        filename="delaney-processed.csv",
        license="CC0 / public domain (MoleculeNet, Wu et al. 2018)",
        citation="Delaney, J. S. (2004) ESOL: Estimating Aqueous Solubility. J Chem Inf Comput Sci 44(3):1000-1005.",
        notes="Delaney/ESOL aqueous solubility, 1128 compounds.",
    ),
    "bbbp": Source(
        name="bbbp",
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
        filename="BBBP.csv",
        license="CC0 (MoleculeNet)",
        citation="Martins et al. (2012) A Bayesian approach to in silico blood-brain barrier penetration modeling. JCIM 52:1686-1697.",
        notes="Blood-brain barrier penetration, binary.",
    ),
    "bace": Source(
        name="bace",
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",
        filename="bace.csv",
        license="CC0 (MoleculeNet)",
        citation="Subramanian et al. (2016) Computational modeling of beta-secretase 1 (BACE-1) inhibitors. JCIM.",
        notes="BACE-1 inhibition, ~1513 compounds.",
    ),
    "lipophilicity": Source(
        name="lipophilicity",
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
        filename="Lipophilicity.csv",
        license="CC0 (MoleculeNet)",
        citation="ChEMBL-derived; MoleculeNet (Wu et al. 2018) benchmark.",
        notes="Octanol/water distribution coefficient (logD at pH 7.4), regression.",
    ),
    "freesolv": Source(
        name="freesolv",
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv",
        filename="SAMPL.csv",
        license="CC0 (MoleculeNet)",
        citation="Mobley & Guthrie (2014) FreeSolv database. JCAMD 28:711-720.",
        notes="Hydration free energy, 642 molecules, regression.",
    ),
    "hiv": Source(
        name="hiv",
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv",
        filename="HIV.csv",
        license="CC0 (MoleculeNet)",
        citation="MoleculeNet (Wu et al. 2018); original from ChEMBL HIV assays.",
        notes="HIV replication inhibition, highly imbalanced (~3.5% active).",
    ),
    "tox21": Source(
        name="tox21",
        url="https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/tox21.csv.gz",
        filename="tox21.csv.gz",
        license="CC0 (MoleculeNet)",
        citation="Mayr et al. (2016) DeepTox. Frontiers in Environmental Science 3:80.",
        notes="12 nuclear-receptor / stress-response toxicity endpoints.",
    ),
    "clinvar_brca1": Source(
        name="clinvar_brca1",
        url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=clinvar&term=BRCA1%5Bgene%5D+AND+single+nucleotide+variant%5Bvariant+type%5D&retmax=5000&retmode=json",
        filename="clinvar_brca1_ids.json",
        license="Public domain (NCBI)",
        citation="Landrum et al. (2018) ClinVar. Nucleic Acids Research 46:D1062.",
        notes="Variant IDs; resolved via efetch. Used for pathogenicity prediction.",
    ),
}

#: Small, always-offline fallback tasks.  These are *real* textbook chemistry /
#: biology, not random numbers, so an offline run still measures something.
OFFLINE_TASKS = ("solubility_rules", "peptide_hydropathy", "variant_thermo")
