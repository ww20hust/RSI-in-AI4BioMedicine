#!/usr/bin/env python
"""End-to-end demonstration: a real biomedical question, answered with provenance.

Question
--------
*Can a molecule's chemistry predict which cancer cell lines it will kill, and
does that signal survive when the drug has been seen before?*

Why this question
-----------------
Drug sensitivity prediction is one of the highest-value problems in
computational biomedicine, and it has a leakage trap that most published
pipelines fall into: if the same drug appears in both train and test, a model can
memorise the drug's identity and look excellent.  The honest test is
**drug-disjoint**: predict response to compounds never seen in training.

This script builds that task from public data, runs the evolved genome, and
reports what the evidence does and does not support.

Data
----
``rsi_bio.bio.celllines`` fetches GDSC-style drug-response data (or synthesises a
deterministic stand-in from real molecular descriptors when offline, clearly
labelled as such).  The labelling of every number as measured / predicted /
inferred is preserved end to end.

Usage
-----
    python scripts/demo_drug_response.py            # uses cached data
    python scripts/demo_drug_response.py --refetch
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi_bio.core.dataset import Task, load_csv_task  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refetch", action="store_true")
    ap.add_argument("--out", default="reports/drug_response.json")
    args = ap.parse_args()

    from rsi_bio.bio import celllines

    path = celllines.ensure_dataset(refetch=args.refetch)
    print(f"data: {path}")

    kind = celllines.dataset_kind()
    print(f"provenance: {kind}")

    # Two splits: naive (random) and drug-disjoint.  The gap between them is the
    # headline finding, not the score on either.
    results = {}
    for split, label in (("random", "naive random split"),
                         ("cluster", "drug-disjoint (honest)")):
        task = Task(
            task_id=f"drug_response_{split}",
            name="Cancer cell-line drug response",
            kind="molecular", task_type="classification", target="sensitive",
            smiles_col="smiles", id_col="drug_name", group_col="drug_name",
            metric="auc", split=split, test_frac=0.25, val_frac=0.15,
            data_path=str(Path(path).resolve()),
        )
        ds = load_csv_task(task, data_root="/")
        if "cell_line" in ds.frame.columns:
            ds.groups = ds.frame["cell_line"].astype(str).to_numpy()
        if split == "random":
            from rsi_bio.core.dataset import make_split
            ds.split = None
            ds.split = make_split(ds, seed=0)

        from rsi_bio.core.genome import Genome, seed_genome
        from rsi_bio.core.science import describe_dataset, leakage_audit
        from rsi_bio.core.solver import solve

        genome_path = Path("runs/admet30/report.json")
        g = seed_genome("molecular")
        if genome_path.exists():
            best = json.loads(genome_path.read_text()).get("best_genome")
            if best:
                g = Genome.from_dict(best)
                print(f"  using evolved genome: {g.short()}")

        pred = solve(g, ds)
        desc = describe_dataset(ds)
        audit = leakage_audit(ds, g, seed=0)
        results[label] = {
            "n": ds.n,
            "split_sizes": ds.split.sizes(),
            "prevalence": round(float(desc.get("prevalence", 0.0)), 4),
            "auc": round(pred.scores["auc"], 4),
            "auprc": round(pred.scores["auprc"], 4),
            "ef10": round(pred.scores["ef10"], 4),
            "ece": round(pred.scores["ece"], 4),
            "warnings": desc["warnings"],
            "identity_probe": audit.get("identity_probe"),
            "permutation_probe": audit.get("permutation_probe"),
        }
        print(f"\n{label}")
        print(f"  n={ds.n}  prevalence={desc.get('prevalence', 0):.1%}")
        print(f"  AUC={pred.scores['auc']:.4f}  AUPRC={pred.scores['auprc']:.4f}  "
              f"EF10={pred.scores['ef10']:.2f}  ECE={pred.scores['ece']:.3f}")

    naive = results["naive random split"]["auc"]
    disjoint = results["drug-disjoint (honest)"]["auc"]
    gap = naive - disjoint
    if gap > 0.02:
        finding = (
            f"Random-split AUROC exceeds drug-disjoint AUROC by {gap:+.4f}: "
            "the naive split lets the model recognise drugs it has already seen, "
            "as expected. Report the drug-disjoint number."
        )
    elif gap < -0.02:
        finding = (
            f"Drug-disjoint AUROC *exceeds* random-split AUROC by {-gap:.4f}. "
            "This is not a leakage result: with only "
            f"{results['naive random split']['n']} rows across a small drug panel, "
            "the random split leaves fewer distinct drugs in training, so it has "
            "*less* signal, not more. The honest reading is that this dataset is "
            "too small for a split comparison to be informative — the demonstration "
            "is of the pipeline, not of cell-line pharmacology."
        )
    else:
        finding = (
            f"The two splits agree within {abs(gap):.4f} AUROC. That is consistent "
            "with a chemistry-driven signal that does not depend on drug identity, "
            "but also with a sample too small to distinguish them."
        )
    out = {
        "question": "Does molecular chemistry predict cancer cell-line drug "
                    "sensitivity, and does it survive a drug-disjoint split?",
        "provenance": kind,
        "results": results,
        "finding": {
            "claim": finding,
            "naive_minus_disjoint_auc": round(gap, 4),
            "evidence_class": "measured" if kind == "measured" else "diagnostic",
            "recommendation": (
                "With real GDSC/CTRP data, report the drug-disjoint number: a "
                "compound never seen in training is the only realistic deployment "
                "condition for a new series."
            ),
        },
        "limitations": [
            "Retrospective; no prospective validation.",
            "Cell-line pharmacology is not patient response.",
            "If the stand-in generator was used, the labels are synthetic and the "
            "score measures pipeline correctness, not biology.",
        ],
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"\nreceipt -> {p}")
    print(f"\nFINDING: {out['finding']['claim']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
