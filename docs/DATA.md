# Data

`rsi-bio fetch --all` records every file in `data/raw/MANIFEST.json` with its URL,
sha256, size, retrieval time, licence and citation.

## Shipped by `fetch`

| key | file | source | licence |
|---|---|---|---|
| `bace` | `bace.csv` | MoleculeNet S3 | CC0 |
| `bbbp` | `BBBP.csv` | MoleculeNet S3 | CC0 |
| `esol` | `delaney-processed.csv` | MoleculeNet S3 | CC0 |
| `freesolv` | `SAMPL.csv` | MoleculeNet S3 | CC0 |
| `lipophilicity` | `Lipophilicity.csv` | MoleculeNet S3 | CC0 |
| `hiv` | `HIV.csv` | MoleculeNet S3 | CC0 |
| `tox21` | `tox21.csv.gz` | deepchem GitHub | CC0 |

## Built by a script

| file | script | source |
|---|---|---|
| `data/raw/clinvar_variants.csv` | `scripts/build_variants.py` | ClinVar `esummary`, filtered to confident P/LB vs B/LB across 10 cancer genes |
| `data/cache/uniprot/sequences.json` | inline | UniProt canonical reviewed entries |

## Downloaded manually (large, so outside `fetch`)

**ProteinGym v1.3** — 43 MB zip, 217 deep mutational scans, 1.0 GB extracted:

```bash
mkdir -p data/raw/proteingym && cd data/raw/proteingym
curl -LO https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip
unzip -q DMS_ProteinGym_substitutions.zip && rm DMS_ProteinGym_substitutions.zip
```

The `protein_engineering` suite detects it; without it those tasks are simply
unavailable, and `pytest` skips them with a reason.

## Generated, and labelled as such

`data/raw/drug_response.csv` — only if you run the demonstration. It writes
`drug_response.mode.json` alongside with `"mode": "synthetic"` and the generative
rule, so no output can present a synthetic score as biology.

## Not shipped, and why

| dataset | why |
|---|---|
| MIMIC-IV, MedNLI | PhysioNet credentialed access (CITI training + DUA) |
| PDBbind, BioGRID, BRENDA | registration or API key required |
| MSigDB downloads | free login required |
| DepMap | anti-bot protection on the download API |
| CELLxGENE H5ADs | 0.8–1.4 GB per dataset |

## Silent-failure traps

1. **ClinVar `efetch&retmode=json` returns an empty result set**, not an error.
   Use `esummary`.
2. **MoleculeNet filenames differ in case and `.gz` suffix** — `BBBP.csv` but
   `bace.csv`; `tox21.csv` is 403 while `tox21.csv.gz` is 200.
3. **`bace.csv` names its SMILES column `mol`** and carries 500+ featuriser
   columns; naive inference picks a float column as SMILES. See GOTCHAS.md.
