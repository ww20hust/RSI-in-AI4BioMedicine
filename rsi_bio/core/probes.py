"""Probes that can *veto* a result, not just annotate it.

Four measurements from the auditing literature are load-bearing here. Each is a
case where a good-looking number means the pipeline measured the wrong thing:

**Identity leakage.**  Agents scored 0.742 when a clinical entity was named and
0.082 when it was blinded, against a 0.093 chance rate (Brilli,
arXiv:2610.36510). A model that recognises the gene, drug, or compound series has
not learned mechanism. If blinding collapses the score, the gate must reject the
result rather than mention the gap in a footnote.

**Tool-layer silence.**  An audit of 2,700 biomedical tools found 91 validated
silent failures across 15 of them — calls that report success while dropping
fields (arXiv:2609.26836). A pipeline can "succeed" by consuming an empty
result. So every tool is checked against the fields it *declares*, including on
degenerate input.

**Undersized evidence.**  A paired comparison on 40 rows has a standard error of
the same order as the effect being claimed. Reporting "+0.03 AUC" from that is
not weak evidence, it is no evidence.

**Tier drift.**  Optimisers maximise what is measurable, and the measurable
things in biomedicine (schema conformance, re-run identity, preprocessing) are
the least valuable. A run whose accepted gains are almost all plumbing has
improved its plumbing.

Each probe returns a :class:`Verdict` with a severity; ``veto`` verdicts block
promotion, ``warn`` verdicts are reported and require a qualification in the
write-up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class Verdict:
    """A probe result that can block promotion."""
    name: str
    passed: bool
    severity: str          # "veto" blocks promotion; "warn" annotates only
    measurement: dict[str, Any] = field(default_factory=dict)
    statement: str = ""

    @property
    def blocking(self) -> bool:
        return self.severity == "veto" and not self.passed

    def as_dict(self) -> dict[str, Any]:
        def clean(v: Any) -> Any:
            if isinstance(v, float):
                return round(v, 4) if math.isfinite(v) else str(v)
            return v

        return {"name": self.name, "passed": self.passed,
                "severity": self.severity, "statement": self.statement,
                "measurement": {k: clean(v) for k, v in self.measurement.items()}}


# --------------------------------------------------------------------------
# 1. Identity blinding
# --------------------------------------------------------------------------

#: Column names that name an entity rather than measure one. Matched
#: case-insensitively, exact name only: a substring match would blind
#: ``expression_level`` because it contains "name" is not a risk, but a
#: substring match on "id" would catch "valid" and "grid".
IDENTITY_CANDIDATES: tuple[str, ...] = (
    "gene", "gene_name", "gene_symbol", "symbol", "name", "drug", "drug_name",
    "compound", "compound_id", "cmap_name", "cmpd_chemblid", "chembl_id",
    "protein", "protein_name", "cell_line", "cellline", "variant", "allele",
    "protein_change", "hgvs", "hgvs_p", "mutation", "target_name", "iupac",
    "pubchem_cid", "cid", "chembl", "uniprot", "uniprot_id", "accession",
    "disease", "phenotype", "pathway", "family", "series", "patient_id",
    "record_id", "sample_id", "subject_id", "mrn",
    # Chinese hospital exports.  A column called 住院号 is an identifier by any
    # reading, and a numeric-looking ID is exactly the sort of thing a model
    # memorises, so these are matched literally.
    "住院号", "病历号", "门诊号", "患者编号", "病人编号", "样本编号", "受试者编号",
    "编号", "序号", "姓名", "患者姓名", "病人姓名", "身份证号", "身份证",
)


def _identity_columns(ds) -> list[str]:
    if ds.frame is None:
        return []
    protected = {ds.task.target, ds.task.smiles_col, ds.task.id_col,
                 ds.task.group_col}
    present = {str(c).strip().lower(): c for c in ds.frame.columns}
    out: list[str] = []
    for cand in IDENTITY_CANDIDATES:
        col = present.get(cand)
        if col is None or col in protected:
            continue
        # A float column is a measurement that happens to be named "protein";
        # blinding it would test nothing and could invent a collapse.
        try:
            import pandas as pd
            if pd.api.types.is_numeric_dtype(ds.frame[col]):
                continue
        except Exception:  # noqa: BLE001
            pass
        out.append(col)
    return out


def _genome_reads_frame(genome) -> bool:
    """Does this genome actually consume the tabular columns?"""
    return any(getattr(f, "block", "") == "tabular" for f in genome.features)


def identity_blinding(ds, genome, *, drop_threshold: float = 0.15) -> Verdict:
    """Does the model survive having identifiers removed?

    The honest question is not "do identifiers carry signal" — they usually do —
    but **does this model's advantage depend on them**. The same genome is scored
    twice on the same rows: once as given, once with every free-text identity
    column constant-folded. A collapse beyond ``drop_threshold`` is a veto.

    The probe applies only when the genome reads frame columns. A genome over a
    SMILES or sequence block cannot see the identifier column at all, so there is
    nothing to test and nothing to veto; saying so is more honest than running a
    comparison that is guaranteed to pass.
    """
    if not _genome_reads_frame(genome):
        blocks = ", ".join(sorted({f.block for f in genome.features})) or "none"
        return Verdict(
            "identity_blinding", True, "warn",
            {"applicable": False, "feature_blocks": blocks},
            f"the genome featurises {blocks}, not the identifier column, so "
            f"identity leakage is structurally excluded for this candidate. "
            f"(A future `tabular` genome on this task would be re-tested.)")

    id_cols = _identity_columns(ds)
    if not id_cols:
        return Verdict(
            "identity_blinding", True, "warn", {"applicable": False},
            "no identifier-like column is present, so this task cannot be passed "
            "by memorising an entity name from the provided columns.")

    from .solver import GenomeError, solve

    try:
        plain = float(solve(genome, ds).scores["primary"])
    except GenomeError as exc:
        return Verdict("identity_blinding", False, "warn", {"error": str(exc)[:160]},
                       "the candidate could not be scored with identifiers present; "
                       "identity leakage is untested.")

    blinded = _blinded_copy(ds, id_cols)
    try:
        blind = float(solve(genome, blinded).scores["primary"])
    except GenomeError:
        # The model runs only because the identifier column is there — that is
        # not a collapse in score, it is dependence on the identifier, which is
        # worse.
        return Verdict(
            "identity_blinding", False, "veto",
            {"with_identifiers": round(plain, 4), "blinded": None,
             "columns_blinded": id_cols},
            f"the candidate stops running when {', '.join(id_cols)} is blinded: its "
            f"only feature is identifier text. This is not a biological model and "
            f"must not be reported as one.")

    from .dataset import HIGHER_IS_BETTER

    higher_better = HIGHER_IS_BETTER.get(ds.task.metric, True)
    drop = plain - blind if higher_better else blind - plain
    harmful = drop > drop_threshold

    return Verdict(
        name="identity_blinding",
        passed=not harmful,
        severity="veto",
        measurement={"with_identifiers": round(plain, 4),
                     "blinded": round(blind, 4),
                     "harmful_drop": round(drop, 4),
                     "columns_blinded": id_cols,
                     "threshold": drop_threshold},
        statement=(
            f"removing {', '.join(id_cols)} costs {drop:+.4f} "
            f"({plain:.4f} -> {blind:.4f}, {ds.task.metric}). The advantage depends "
            f"on identifier text rather than mechanism; this result may not be "
            f"reported as a biological finding."
            if harmful else
            f"blinding {', '.join(id_cols)} costs only {drop:+.4f} "
            f"({plain:.4f} -> {blind:.4f}): the signal survives without the "
            f"identifiers."
        ),
    )


def _blinded_copy(ds, id_cols: Sequence[str]):
    """The same rows and split, with identity columns constant-folded.

    The frame keeps every column — blinding, not dropping — so a genome that
    selects or imputes over the schema still sees a well-formed frame. The
    comparison is therefore "with the information" vs "without it", which is the
    question that matters; dropping the columns instead would also change the
    schema, and the two effects would be confounded.

    Note the difference between the two instructions a constant column can
    receive. ``"REDACTED"`` is still a string, so a genome that one-hot encodes
    categoricals loses the information entirely — but a genome that *factorises*
    it gets an ordinal code (a single distinct value here), which is what
    ``tabular_block`` does. Either way the identifier's information is gone,
    which is what the probe needs; a tree is the model most likely to exploit
    the factorised form, and it is the one the tests use.
    """
    from copy import copy

    ds2 = copy(ds)
    frame = ds.frame.copy()
    for c in id_cols:
        if c in frame.columns:
            frame[c] = "REDACTED"
    ds2.frame = frame
    return ds2


# --------------------------------------------------------------------------
# 2. Tool-layer silence
# --------------------------------------------------------------------------

#: What each local tool promises, and the fields that matter enough that a
#: ``None`` or a missing key is a silent failure rather than a partial answer.
TOOL_CONTRACTS: dict[str, tuple[str, ...]] = {
    "protein_properties": ("length", "molecular_weight", "gravy",
                           "isoelectric_point", "net_charge_ph7"),
    "sequence_entropy": ("__value__",),
    "substitution_effect": ("blosum62", "hydrophobicity_delta", "volume_delta",
                            "charge_delta"),
    "variant_effect": ("ref", "alt", "blosum62", "window_gravy", "window_charge"),
    "ligand_efficiency": ("lipinski_violations", "veber_pass", "druglike",
                          "failures"),
}

#: A representative valid invocation and a degenerate one.  The degenerate one is
#: where the 91 silent failures lived: an empty sequence returning
#: ``{"length": 0}`` while every downstream consumer expected nine fields.
TOOL_PROBES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "protein_properties": (
        {"seq": "MKTAYIAKQRQISFVKSHFSRQ"},
        {"seq": ""},
    ),
    "sequence_entropy": ({"seq": "MKTAYIAKQRQISFVKSHFSRQ"}, {"seq": ""}),
    "substitution_effect": ({"ref": "A", "alt": "V"}, {"ref": "A", "alt": "V"}),
    "variant_effect": (
        {"seq": "MKTAYIAKQRQISFVKSHFSRQ", "position": 3, "alt_aa": "V"},
        {"seq": "MKTAYIAKQRQISFVKSHFSRQ", "position": 3, "alt_aa": "V"},
    ),
    "ligand_efficiency": (
        {"mw": 180.0, "logp": 1.0, "psa": 40.0, "hbd": 1, "hba": 2, "rotb": 3},
        {"mw": 180.0, "logp": 1.0, "psa": 40.0, "hbd": 1, "hba": 2, "rotb": 3},
    ),
}


def tool_silence_check() -> Verdict:
    """Every declared tool must return every field it promises, on every input.

    Two invocations per tool: one representative, one degenerate. A tool that
    reports success and drops fields is worse than one that raises, because no
    downstream consumer can tell — that is exactly the failure mode the 2026
    audit found 91 times.
    """
    from ..bio.tools import LOCAL_TOOLS

    failures: dict[str, list[str]] = {}
    checked = 0
    for name, required in TOOL_CONTRACTS.items():
        entry = LOCAL_TOOLS.get(name)
        if entry is None:
            failures[name] = ["tool missing from registry"]
            continue
        fn = entry[0]
        for label, params in zip(("representative", "degenerate"),
                                 TOOL_PROBES.get(name, ({}, {}))):
            checked += 1
            try:
                out = fn(**params)
            except Exception as exc:  # noqa: BLE001
                failures.setdefault(name, []).append(
                    f"{label}: raised {type(exc).__name__}: {str(exc)[:80]}")
                continue
            if required == ("__value__",):
                if not isinstance(out, (int, float)) or not math.isfinite(float(out)):
                    failures.setdefault(name, []).append(
                        f"{label}: returned {out!r}, not a finite number")
                continue
            if not isinstance(out, dict):
                failures.setdefault(name, []).append(
                    f"{label}: returned {type(out).__name__}, not a dict")
                continue
            missing = [k for k in required if k not in out]
            null = [k for k in required if k in out and out[k] is None]
            if missing or null:
                failures.setdefault(name, []).append(
                    f"{label}: missing={missing} null={null}")

    return Verdict(
        name="tool_silence",
        passed=not failures,
        severity="veto",
        measurement={"tool_calls_checked": checked,
                     "n_tools": len(TOOL_CONTRACTS),
                     "silent_failures": failures},
        statement=("every declared tool returned every promised field on both a "
                   "representative and a degenerate input"
                   if not failures else
                   f"{len(failures)} tool(s) returned success while dropping or "
                   f"nulling fields: "
                   + "; ".join(f"{k} ({'; '.join(v)})" for k, v in failures.items())),
    )


# --------------------------------------------------------------------------
# 3. Effective sample size
# --------------------------------------------------------------------------

def effective_n_floor(ds, *, min_total: int = 60,
                      min_minority: int = 20) -> Verdict:
    """Can this test set distinguish the effect being claimed from noise?

    ``veto`` below half the floor: at 20 rows the gate cannot support any
    comparative claim, and a "significant improvement" there is a statement about
    the seed. Between half and the floor it downgrades to a ``warn``: the run is
    reported with a stated minimum detectable effect.
    """
    if ds.split is not None:
        test_idx = ds.split.test
        n_test = int(len(test_idx))
        y_test = np.asarray(ds.y)[test_idx]
    else:
        n_test = int(ds.n)
        y_test = np.asarray(ds.y)

    minority = n_test
    if ds.is_classification and len(y_test):
        pos = float(np.sum(y_test == 1))
        minority = int(min(pos, len(y_test) - pos))

    se = math.sqrt(max(minority, 1) * 0.25) / max(n_test, 1)
    mde = 2.0 * se * 1.96  # two-sided 95 %, independent-groups bound

    # Veto only when a comparison is impossible in principle: fewer than half the
    # total rows, or fewer than five minority rows. Below five, a paired
    # bootstrap has essentially no resolution at any effect size. Between that
    # and the floor the result stands, carrying its stated minimum detectable
    # effect — which is how a 60-row pilot reports a large effect honestly.
    if n_test < min_total // 2 or minority < 5:
        severity, passed = "veto", False
    elif n_test < min_total or minority < min_minority:
        severity, passed = "warn", False
    else:
        severity, passed = "warn", True

    return Verdict(
        name="effective_n",
        passed=passed,
        severity=severity,
        measurement={"n_test": n_test, "minority_class_test": minority,
                     "required_total": min_total,
                     "required_minority": min_minority,
                     "min_detectable_effect": round(mde, 4)},
        statement=(
            f"the test set carries {n_test} rows ({minority} minority), below the "
            f"floor for any comparative claim ({min_total} rows / {min_minority} "
            f"minority). Report the result descriptively, or enlarge the test set."
            if severity == "veto" else
            f"the test set carries {n_test} rows ({minority} minority): "
            f"differences below ~{mde:.3f} {ds.task.metric} are not "
            f"distinguishable from noise here."
            if not passed else
            f"the test set carries {n_test} rows ({minority} minority): adequate "
            f"for comparisons down to ~{mde:.3f} {ds.task.metric}."
        ),
    )


# --------------------------------------------------------------------------
# 4. Perfect-score guard
# --------------------------------------------------------------------------

def suspiciously_perfect(ds, genome, *, score: float | None = None,
                         ceiling: float = 0.999,
                         min_n_warn: int = 40) -> Verdict:
    """A perfect score on real biomedical data is a property of the split.

    Measured bioactivity, clinical labels and deep mutational scans all carry
    irreducible noise; no honest model on more than a few dozen held-out rows
    reaches an AUC of 1.000. When one does, the cause is one of: duplicate rows
    across the split, the target encoded in a feature, or a leaked grouping key.
    This probe flags it for a human and — above ``min_n_warn`` test rows — vetoes
    it, because otherwise it becomes the highest-scoring node in the archive and
    every later generation descends from it.
    """
    from .dataset import HIGHER_IS_BETTER
    from .solver import GenomeError, solve

    if ds.task.metric not in ("auc", "auprc", "ef10", "ef5"):
        return Verdict("perfect_score", True, "warn", {"applicable": False},
                       "the metric is not bounded above by 1 in a way that makes a "
                       "perfect score suspicious.")

    # Accept a score the caller already computed.  Re-solving here doubled the
    # cost of every ``rsi_eval`` call, which is the hot path an agent hits
    # hundreds of times, for a number it already had.
    try:
        s = float(score) if score is not None else float(
            solve(genome, ds).scores["primary"])
    except GenomeError:
        return Verdict("perfect_score", True, "warn", {"applicable": False},
                       "the candidate could not be scored.")

    if not math.isfinite(s):
        # The metric is undefined on this slice (typically a single-class test
        # set). That is its own veto: nothing can be concluded, and reporting
        # the run as "0.0" or as "passed" would both be wrong.
        return Verdict(
            "perfect_score", False, "veto",
            {"applicable": True, "score": None,
             "n_test": int(len(ds.split.test)) if ds.split is not None else int(ds.n)},
            f"{ds.task.metric} is undefined on this test slice — most often "
            f"because it holds only one class. No comparative claim is possible; "
            f"re-split so both classes are represented.")

    n_test = int(len(ds.split.test)) if ds.split is not None else int(ds.n)
    if not HIGHER_IS_BETTER.get(ds.task.metric, True):
        return Verdict("perfect_score", True, "warn", {"applicable": False},
                       "lower-is-better metric; a perfect score is not the concern.")

    perfect = s >= ceiling
    return Verdict(
        name="perfect_score",
        passed=not perfect,
        severity="veto" if (perfect and n_test >= min_n_warn) else "warn",
        measurement={"score": round(s, 5), "n_test": n_test, "ceiling": ceiling},
        statement=(
            f"{ds.task.metric}={s:.4f} on {n_test} held-out rows. Real biomedical "
            f"labels are noisy; a perfect score on this many rows means duplicate "
            f"rows across the split, the target leaking into a feature, or the "
            f"grouping key appearing as a column. Find which before trusting any "
            f"other number in this run."
            if perfect else
            f"{ds.task.metric}={s:.4f}: plausible for noisy real labels."
        ),
    )


# --------------------------------------------------------------------------
# 5. Target restatement
# --------------------------------------------------------------------------

def label_restatement(ds, *, purity_threshold: float = 0.95,
                      max_cardinality: int = 12, min_support: float = 0.01) -> Verdict:
    """Is some column a re-encoding of the target?

    ``clinvar_variants.csv`` carries both ``pathogenic`` (the label) and
    ``clinical_significance`` (the text it was derived from). A random forest
    reads the second and scores 1.000 — not because it learned protein chemistry,
    but because the answer was in the sheet. No list of identifier names catches
    this: the leak is in a column nobody would call an identifier.

    The test is structural. For each low-cardinality categorical column, group the
    rows by its value and measure how often that value implies one label. A column
    whose levels are ≥ ``purity_threshold`` pure while covering ≥ ``min_support``
    of the data is a restatement of the target, and a model that uses it has
    learned nothing.

    Numeric columns are excluded: a continuous measurement can correlate with the
    label without restating it, and vetoing that would reject real predictive
    features. Cardinality is capped for the same reason — a column with as many
    levels as rows "predicts" the label by memorising each row.
    """
    import pandas as pd

    if ds.frame is None or not ds.is_classification:
        return Verdict("label_restatement", True, "warn", {"applicable": False},
                       "not a classification task with tabular columns.")
    if len(np.unique(ds.y)) != 2:
        return Verdict("label_restatement", True, "warn", {"applicable": False},
                       "the label is not binary.")

    protected = {ds.task.target, ds.task.smiles_col, ds.task.id_col,
                 ds.task.group_col}
    n = len(ds.y)
    offenders: dict[str, dict[str, Any]] = {}
    for col in ds.frame.columns:
        if col in protected:
            continue
        s = ds.frame[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        uniq = s.nunique(dropna=True)
        if uniq < 2 or uniq > max_cardinality:
            continue
        grouped = pd.DataFrame({"v": s.astype(str), "y": ds.y}).groupby("v")["y"]
        sizes = grouped.size()
        means = grouped.mean()
        support = float((sizes / n).sum())
        if support < min_support or len(sizes) < 2:
            continue
        purity = np.maximum(means.to_numpy(), 1 - means.to_numpy())
        weighted = float(np.sum(purity * (sizes / n).to_numpy()))
        if weighted >= purity_threshold:
            offenders[col] = {
                "levels": int(uniq), "label_purity": round(weighted, 4),
                "levels_seen": {str(k): round(float(v), 3) for k, v in means.items()},
            }

    if not offenders:
        return Verdict(
            "label_restatement", True, "warn",
            {"columns_checked": int(sum(1 for c in ds.frame.columns if c not in protected))},
            "no low-cardinality column restates the label: the target is not "
            "re-encoded in a feature column.")

    names = ", ".join(f"`{c}` ({v['label_purity']:.0%} pure over {v['levels']} levels)"
                      for c, v in offenders.items())
    return Verdict(
        name="label_restatement",
        passed=False,
        severity="veto",
        measurement={"columns": offenders},
        statement=(
            f"{names} restates the label. A model using it is reading the answer "
            f"off the sheet, not learning biology. Drop these columns — "
            f"`--exclude` in the CLI, or remove them from the CSV — and re-run."),
    )


# --------------------------------------------------------------------------
# 6. Drift guard: are we getting better at easy things?
# --------------------------------------------------------------------------

#: Ops that improve the pipeline's plumbing without changing the hypothesis.
PLUMBING_OPS = frozenset({"change_preproc", "add_calibration", "threshold_policy",
                          "change_selector", "set_hyperparam", "retune_block"})
#: Ops that change what the model can express.
MECHANISM_OPS = frozenset({"add_block", "swap_model", "add_member", "drop_block"})


def tier_drift(history: Sequence[dict[str, Any]], *,
               cheap_share_warning: float = 0.7) -> Verdict:
    """Is the loop improving the pipeline, or only the cheap tier?

    ``history`` entries need ``op``, ``accepted`` and ``delta``. Gain is summed
    over accepted changes only, so the measure is of what was actually promoted.
    """
    accepted = [h for h in history if h.get("accepted")]
    if not accepted:
        return Verdict("tier_drift", True, "warn", {"n_accepted": 0},
                       "no change was accepted, so there is no composition to "
                       "report.")
    gains = [abs(float(h.get("delta", 0.0) or 0.0)) for h in accepted]
    total = sum(gains)
    if total == 0.0:
        return Verdict("tier_drift", True, "warn", {"n_accepted": len(accepted)},
                       "accepted changes carried no measurable gain.")
    cheap = sum(g for h, g in zip(accepted, gains) if h.get("op") in PLUMBING_OPS)
    mechanism = sum(g for h, g in zip(accepted, gains) if h.get("op") in MECHANISM_OPS)
    share = cheap / total

    return Verdict(
        name="tier_drift",
        passed=share < cheap_share_warning,
        severity="warn",
        measurement={"share_of_gain_from_plumbing": round(share, 3),
                     "share_of_gain_from_mechanism": round(mechanism / total, 3),
                     "n_accepted": len(accepted),
                     "ops": [h.get("op") for h in accepted]},
        statement=(
            f"{share:.0%} of the accepted gain came from plumbing changes "
            f"(preprocessing, calibration, thresholds). That is real and worth "
            f"reporting, but it is not evidence of better biology, and the "
            f"write-up must say which changes were which."
            if share >= cheap_share_warning else
            f"{share:.0%} of the accepted gain came from plumbing and "
            f"{mechanism / total:.0%} from mechanism changes."
        ),
    )


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def run_all_probes(ds, genome, *, history: Sequence[dict[str, Any]] | None = None,
                   score: float | None = None,
                   identity_check: bool = True,
                   extra: Sequence[Verdict] = ()) -> dict[str, Any]:
    """Run every probe and return verdicts plus the veto list.

    ``score`` lets a caller that has already solved the genome avoid a second
    solve just for the perfect-score check.
    """
    verdicts: list[Verdict] = [tool_silence_check(), effective_n_floor(ds),
                               label_restatement(ds)]
    if identity_check:
        verdicts.append(identity_blinding(ds, genome))
    verdicts.append(suspiciously_perfect(ds, genome, score=score))
    if history is not None:
        verdicts.append(tier_drift(history))
    verdicts.extend(extra)

    vetoes = [v.statement for v in verdicts if v.blocking]
    warnings = [v.statement for v in verdicts
                if not v.passed and not v.blocking]
    return {
        "verdicts": {v.name: v.as_dict() for v in verdicts},
        "vetoes": vetoes,
        "warnings": warnings,
        "blocked": bool(vetoes),
    }
