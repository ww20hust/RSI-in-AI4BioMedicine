# Gotchas that silently corrupt results

Every item here was hit during development of this repository. Each one produces
a **wrong number rather than an error**, which is what makes them dangerous in a
self-improving loop: the gate happily accepts a mutation that exploits them.

## RDKit

**`MurckoDecompose` raises `bad any cast` on RDKit 2026.09.** `MurckoScaffold`
catches nothing, so `_scaffold_of` falls back to `"INVALID:<smiles>"`, and every
molecule becomes its own scaffold group — turning a scaffold-disjoint split into
a random split. Scores rise, leakage returns, nothing warns you.

*Fix:* pin `rdkit==2025.3.5`. Run `rsi-bio doctor`; it reports the version.

**`ExplicitBitVect.GetOnBits(dest_array)` no longer takes a buffer.** Use
`DataStructs.ConvertToNumpyArray(fp, arr)`, which is stable across versions.

**`Chem.Descriptors.FormalCharge` does not exist** (2025+). Compute
`sum(a.GetFormalCharge() for a in mol.GetAtoms())`.

**`GetAtomPairGenerator` takes `minDistance`/`maxDistance`, not `radius`.**
Passing `radius=` raises an argument error.

**`Chem.MolFromSmiles` prints "Explicit valence" warnings to stderr.** They are
noise; `rdApp.*` logging is disabled inside the featurisers.

## pandas

**`pd.factorize(df[cols])` fails on a DataFrame.** Factorize one column at a
time with `df.iloc[:, j]`.

**`to_numpy(dtype=float)` raises on string columns** (`"could not convert 'BRCA1'
to float`). Filter with `dtype.kind in "iufb"` first. ClinVar-derived frames
always have a `gene` string column.

## Data

**BBBP has no numeric columns at all** — only `num`, `name`, `p_np`, `smiles`.
A feature scan over the raw frame returns zero features. Molecular tasks need
RDKit descriptors, not the CSV columns.

**`num` / `index` / `id` columns are not features.** BBBP's `num` correlates with
row order and produced a spurious "association" with p_adj = 0.0 in the first
version of the association scan. Index-like columns are excluded by name.

**MoleculeNet filenames are inconsistent in case and `.gz` suffix.**
`BBBP.csv`, `bace.csv` (lowercase), `tox21.csv.gz` (403 without `.gz`). Hardcode
exact names; `deepchemdata.s3-us-west-1.amazonaws.com` serves them reliably.

**ClinVar `efetch&retmode=json` silently returns an empty result set.** Use
`esummary` JSON, or `efetch&rettype=vcv&retmode=xml`.

**NCBI URL-cache keys must be hashed, not truncated.** The first version keyed on
`url[-160:]`, so all ten gene queries shared one cache file and returned BRCA1's
1,599 IDs ten times. Use `sha256(url)`.

**NCBI is 3 requests/second without a key** (`x-ratelimit-limit: 3`). Sleep 0.35 s.

**HuggingFace is unreachable from some networks** (DNS resolves to a Facebook
IP). Data that lives there needs a mirror: ProteinGym is served directly from
`marks.hms.harvard.edu`.

## Splits

**FreeSolv is fragment-heavy: most molecules have an *empty* Murcko scaffold.**
Lumping all empty scaffolds into one group puts 80% of the dataset in test. Give
each empty-scaffold molecule its own group (`@single_<i>`).

**Scaffold splits are not "shuffle groups until counts match".** Largest
scaffolds first, then assign whole groups; cap the test fraction so one huge
scaffold family cannot swallow the split.

**An unstratified random split can put zero positives in test.** sklearn then
returns NaN for AUC, and two separate places used to rewrite NaN into `0.0`:
`evaluate` (the metric vector) and `TaskResult.primary` (the archive's view of a
task). The run then reports "AUC 0.0" — which reads as "the model is broken"
while actually being "there is nothing to measure". Random splits are now
stratified, `evaluate` keeps NaN, and `perfect_score` vetoes an undefined metric
outright.

## Numpy / scikit-learn

**`random.Random.choice(n, p=probs)` does not exist** — that is
`numpy.random.Generator.choice`. Passing `p=` to the stdlib raises `TypeError`.

**`LogisticRegression` rejects `alpha`.** The `ridge` genome alias carries ridge
parameters; when the task is classification, translate `alpha → C = 1/alpha`
rather than forwarding it.

**Classifiers refuse continuous targets** (`Unknown label type: continuous`).
Selectors and models must branch on the task type. `SelectFromModel` with a
`RandomForestClassifier` on a regression task fails exactly this way, and the
loop counts it as a *candidate error* rather than a bug.

**scikit-learn has no naive-Bayes regressor.** A `naive_bayes` genome on a
regression task falls back to `BayesianRidge`, preserving the mutation's intent.

## The loop

**An ensemble genome's `model` is a mode, not an estimator.** After
`add_member`, `model="ensemble_mean"`; a later `add_block` that keeps the members
must read `genome.base_model()`, or execution fails with `unknown model
'ensemble_mean'`.

**One suite must contain one task type.** A sequence task and a tabular task in
the same suite make the seed genome wrong for half of it, and the aggregate
meaningless. `offline_core` was split accordingly.

**A strong seed hides the loop.** Starting from `hist_gradient_boosting` gives
every mutation a null result — an easy way to fake "the loop does not work".
Seeds are linear baselines, deliberately.

**A column next to the label can be the label.** `clinvar_variants.csv` carries
`pathogenic` (the label) and `clinical_significance` (the text it was derived
from, 4 levels, 100% pure). A random forest reads the second and scores a perfect
AUC 1.0000 — which then becomes the best archive node, so every later generation
descends from a model that read the answer off the sheet. No list of identifier
names catches it: the leak is in a column nobody would call an identifier. See
`label_restatement` in `rsi_bio/core/probes.py`.

**A monitor that rewrites failure into 0.0 makes a crash look like a result.**
`evaluate` and `TaskResult.primary` both turned NaN into 0.0. On a test slice
with one class, AUC is NaN, so the run reported "AUC 0.0" — a *wrong number*
that reads as a broken model rather than an undefined metric. Random splits are
now stratified; both sites preserve NaN; `objective` propagates it; the archive
skips non-finite objectives.

**A stale keyword argument hides behind a long run.** `run_task_rsi` passed
`seed=` to `run_all_probes` after that parameter was removed; the search ran for
a minute, printed its summary, and raised `TypeError` *during the audit*, with no
report written. The test suite exercised the pieces but never that call path.
Any long function whose result is only checked at the end needs at least one test
that runs it end to end on real data.
