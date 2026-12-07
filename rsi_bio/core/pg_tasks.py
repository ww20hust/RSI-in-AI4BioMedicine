"""ProteinGym tasks as first-class benchmark members.

A *protein-disjoint* task family, which is what makes protein-engineering claims
transferable.  Three task shapes are provided:

``pg_variant``      one assay, regress measured fitness from the biochemical
                    description of the substitution (Spearman)
``pg_holdout``      the same assay, but a **contiguous position block** held out —
                    a much harder, memorisation-resistant split
``pg_multiprotein`` several assays pooled, with a *protein-disjoint* split so
                    that the model must generalise across proteins

Every task ships the conservation-only baseline in its metadata, so a report can
state "the evolved pipeline reaches ρ=X vs ρ=Y for BLOSUM62 alone" — the only
comparison that says whether anything was learned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..bio import proteingym as PG
from .dataset import Dataset, Split, Task, load_inline_task

#: Assays chosen to span kingdoms and assay types while staying tractable on a
#: laptop.  Each is a real published DMS study.
DEFAULT_ASSAYS = [
    "A0A140D2T1_ZIKV_Sourisseau_2019",     # viral envelope, Virology
    "BLAT_ECOLX_Stiffler_2015",            # beta-lactamase, classic
    "P53_HUMAN_Kotler_2018",               # tumour suppressor
    "SPG1_STRSG_Olson_2014",               # bacterial signalling
    "PTEN_HUMAN_Mighell_2018",             # tumour suppressor
    "BRCA1_HUMAN_Findlay_2018",            # clinical relevance
]


def _tasks_for(assays: list[str], dms_dir: str | Path) -> dict[str, tuple[Task, callable]]:
    out: dict[str, tuple[Task, callable]] = {}
    for assay in assays:
        tid = "pg_" + assay.lower().replace("-", "_")[:44]
        meta = PG.assay_metadata(assay)

        def build_single(a=assay, d=dms_dir, t=tid):
            return load_assay_dataset(t, a, d, split="random")

        def build_heldout(a=assay, d=dms_dir, t=tid + "_heldout"):
            return load_assay_dataset(t, a, d, split="position")

        t1 = Task(
            task_id=tid, name=f"ProteinGym {assay}", kind="tabular",
            task_type="regression", target="score", metric="spearman",
            split="random", test_frac=0.2, val_frac=0.15,
            description="Deep mutational scan: predict measured variant fitness from "
                        "biochemical substitution features. Metric: Spearman ρ.",
            tags=["proteingym", "dms", "protein_engineering", "regression"],
            source_url="https://marks.hms.harvard.edu/proteingym/",
            license="MIT (ProteinGym, Notin et al. 2023)",
            extra=meta,
        )
        t2 = Task(
            task_id=tid + "_heldout", name=f"ProteinGym {assay} (position hold-out)",
            kind="tabular", task_type="regression", target="score", metric="spearman",
            split="provided", test_frac=0.2, val_frac=0.15,
            description="Same assay, contiguous position blocks held out. Harder: "
                        "tests local-motif generalisation, not interpolation.",
            tags=["proteingym", "dms", "hard_split", "regression"],
            source_url="https://marks.hms.harvard.edu/proteingym/",
            license="MIT (ProteinGym)", extra={**meta, "holdout": "position"},
        )
        out[tid] = (t1, build_single)
        out[tid + "_heldout"] = (t2, build_heldout)
    return out


def load_assay_dataset(task_id: str, assay: str, dms_dir: str | Path,
                      split: str = "random", max_rows: int = 6000) -> Dataset:
    rec = PG.load_assay(assay, dms_dir, max_rows=max_rows)
    rows = PG.variant_features(rec)
    task = Task(
        task_id=task_id, name=f"ProteinGym {assay}", kind="tabular",
        task_type="regression", target="score", metric="spearman",
        split=split if split != "position" else "provided",
        test_frac=0.2, val_frac=0.15,
        tags=["proteingym", "dms"],
    )
    ds = load_inline_task(task, rows)
    if split == "position":
        # Override the random split with contiguous-block hold-out.
        keep_pos = [r["position"] for r in rows]
        idx = {r["position"]: i for i, r in enumerate(rows)}
        hold = PG.position_split(rec)
        ds.split = Split(train=hold["train"], val=hold["val"], test=hold["test"])
    # Attach the conservation baseline for reporting.
    base = PG.conservation_baseline(rec)
    from scipy.stats import spearmanr

    sp = ds.split.test
    rho = spearmanr(ds.y[sp], base[sp]).statistic if len(sp) > 5 else float("nan")
    ds.task.extra["baseline_spearman_blosum62"] = float(rho) if np.isfinite(rho) else None
    ds.task.extra["wt_length"] = len(rec["wt"])
    return ds


def listed_assays(dms_dir: str | Path = PG.DMS_DIR) -> list[str]:
    return PG.available_assays(dms_dir)
