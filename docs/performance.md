# Dataset pipeline performance and organization review

The January 2019 sample remains 21 sessions, top 500 and **819,000 observations**.
Candidate definitions, TP/SL policies, execution conventions, missing-bar tolerance
and targets are unchanged. The accepted `foundation_*_v2` artifacts were read as
references and were not rewritten. No raw files were copied, repartitioned or downloaded.

## Measurements and selected batch size

These are single sequential workstation runs using DuckDB's 2GB budget and four
threads, Polars and NumPy. File-cache state was not reset; small timing differences
are not statistically significant. Each measured run generated fresh daily candidate,
primary-barrier and five-horizon artifacts. Every column, dtype, null, validity flag
and return was compared exactly against the accepted artifacts, outside timed work.

| Implementation / extraction | Queries | Candidates | Labels + fixed | Total | Peak process MiB |
|---|---:|---:|---:|---:|---:|
| Original daily | 21 | 9.00s | 81.05s | 90.12s | 615 |
| Selected daily | 21 | 1.66s | 76.80s | 78.53s | 633 |
| Weekly | 5 | 1.66s | 82.47s | 84.20s | 872 |
| Monthly | 1 | 1.63s | 75.91s | 77.60s | 1,431 |

**Daily remains the default.** The selected implementation reduced total runtime
by about **13%**, mainly through cheaper manifest setup and cached source planning.
Monthly extraction saved less than one second compared with selected daily while
using over twice the peak memory. Weekly extraction did not improve throughput.
The daily path uses the established single-session SQL; multi-session paths use
explicit session/membership joins. All modes retain daily output partitions.

The comparisons allowed up to 5,000,000 returned rows per extraction so monthly
really meant one read. The production default is 1,000,000; the measured individual
daily reads are far below either cap. Batch sizing does not allocate that many rows
up front. A monthly mode with the default cap splits into smaller reads. Peak process
memory includes DuckDB, Python, Arrow, NumPy and batch/session frames; DuckDB's memory
setting is not a total-process cap.

An initial shared-reader daily trial using the general join path took 84.86s and
678 MiB. The measured one-session fast path removed that unnecessary join overhead.
No numerical label changes were needed.

## Exclusive stage timings

Timers subtract timed child calls, so target construction does not double-count
missing-bar calculation, and partition checks do not double-count writes/hashes.
Uninstrumented setup, grouping and concatenation remain in the residual.

| Stage | Original | Selected daily |
|---|---:|---:|
| Manifest/universe lookup and coverage selection | 8.39s | 0.71s |
| Input-file checks and dependency provenance | 1.87s | 0.46s |
| Candidate DataFrame construction | 0.06s | 0.06s |
| Minute-bar extraction | 30.51s | 28.10s |
| Price-grid preparation | 2.15s | 2.14s |
| First-touch preparation/calculation | 4.72s | 4.72s |
| Missing-bar calculations | 12.12s | 12.09s |
| Target DataFrame construction | 24.38s | 24.37s |
| Target summaries | 0.34s | 0.35s |
| Parquet writes | 2.04s | 2.20s |
| Artifact metadata and hashes | 0.70s | 0.50s |
| Partition key/schema checks | 0.22s | 0.22s |

The original manifest/universe setup instantiated the ingestion manifest and walked
all raw files to reconcile it. Dataset readers now use the same coverage fingerprint
through a read-only connection. They still fail on absent coverage or missing files;
ingestion reconciliation remains available explicitly through existing ingestion/data
commands. Membership is queried and indexed once per month instead of filtering the
whole requested membership table for each session. Relevant file metadata/stats and
per-session request plans are cached within the monthly work window.

Metadata/hashing was less than 1% of the baseline. Atomic JSON rewriting is therefore
retained. Metadata growth should be measured on the first long build before considering
per-partition manifests or a journal; no generalized registry was introduced.

## Organization and shared historical access

Canonical raw-data responsibilities now live in `data/ingestion`, `data/providers`,
`data/storage`, `data/universe`, `data/calendar.py` and `data/history.py`.
`HistoricalAccess` supplies bounded raw reads with requested columns, indexed coverage,
source provenance, regular-session windows and exact per-day symbol membership. It is
available to future independent feature groups without persisting additional raw data.

`datasets/labels/` separates `barriers.py` and `paths.py` numerical calculations,
`targets.py` DataFrame construction and `build.py` orchestration. `features/` remains a
separate top-level package and has not received new model features. `cli/` colocates
the Typer app, command-specific modules and shared CLI helpers. The console entry
point remains `dead_reckoning.cli:app`. Old Python
module aliases have been removed. Application code, tests and profiling scripts import
the canonical modules directly, including provider fixtures.

Calendar construction is shared by datasets, universe selection and research. Existing
research prior-day support reuses the corrected universe SQL; research sampling and
reporting remain separate. Saved reports/checkpoints are unchanged, and source-aware
research resume continues to reject changed implementation provenance.

The former unanchored `data/` gitignore pattern was changed to `/data/`, so the new
source package is tracked while a root-level local data directory remains ignored.

## Compatibility and validation

Semantic version 1 fingerprints contain dataset meaning, schema, calendar and source
candidate semantics. Extraction settings, implementation hashes and numerical-library
versions are execution provenance. Runs record the implementation version, source
SHA-256 values and environment; new partitions link to that implementation record.
Changing code without changing meaning no longer forces a new artifact identity.
Meaning changes must bump semantic version or configuration and require a new artifact.
Retaining the version requires equivalence/regression checks.

The accepted legacy v2 source-hash sets are explicitly listed in
`datasets/legacy_implementations.json`. They normalize to the new semantic definitions;
their original definition/partition fingerprints remain intact. Unknown historical
implementations are not silently declared equivalent. Existing source-candidate
checksums, raw request/file fingerprints, definition integrity, atomic writes and
output checksums remain enforced.

All measured candidate/target builds compared **exactly** with the accepted reference
columns. Automated tests cover batched membership and extended-hours filtering,
early-close sessions, row-limit splitting, empty resume work, all-mode target
equivalence, execution-independent semantic identity, verified/unverified legacy
definitions, changed source inputs, corrupted outputs and interrupted writes.
The full suite passed **78 tests**, and lint/format checks passed. The final
machine-readable report records these checks and the raw timing receipts.

## Reproduction and remaining concerns

Run one benchmark at a time with a **fresh tag**; existing benchmark IDs resume and
are deliberately rejected as a valid timing run. The script is restricted to a
pre-2024 development month and uses the accepted January reference IDs.

```powershell
python scripts/profile_dataset_pipeline.py --tag review_daily --batch daily --output <report-directory>/daily.json
python scripts/profile_dataset_pipeline.py --tag review_weekly --batch weekly --output <report-directory>/weekly.json
python scripts/profile_dataset_pipeline.py --tag review_monthly --batch monthly --output <report-directory>/monthly.json
```

Select normal production execution in `configs/dataset_v1.yaml`:

```yaml
dataset:
  extraction_batch: daily   # daily, weekly or monthly; no semantic identity change
  max_batch_rows: 1000000
```

Target DataFrame construction and missing-bar calculations still account for a
substantial fraction of runtime, due to per-symbol work. Further vectorization was
deferred: labels are independently cached, the sample is already practical, and
feature engineering should not trigger relabeling. Wider raw columns, warm-up history
and cross-session feature dependencies need their own row/byte budgets and provenance
when features are implemented. Current readers do not claim that a row cap bounds
total process memory or that completed provider requests imply one bar per minute.

No model features, assembly, model training, additional label research or multi-year
dataset generation was performed in this review.
