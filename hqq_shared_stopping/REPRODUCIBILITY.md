# Reproduction and verification for the earlier manuscript

For the WSDM 2027 paper, start with the [evidence map](wsdm2027/README.md)
and [verification guide](RELEASE_GUIDE.md). The build notes below describe
the earlier ACL-format source.

The earlier PDF has four main pages. `SOURCE.zip` includes all typesetting
inputs, saved-record verification entry points and a selected-input reproduction
capsule. The latter supplies code and inputs; checkpoints and the documented
runtime must be installed separately.

The central cache-study source and verification records are available in the
[public repository](https://github.com/ycyoon/LEAST-LM-release).
For a repository download, enter `hqq_shared_stopping/` and run
`python -B restore_records.py` before the record audit below. This assembles
the split archive and checks its hashes. `SOURCE.zip` already contains the
assembled archive.

## Build

Run `make` with Tectonic 0.17.0 on PATH, or set `TECTONIC` to its executable.
The first build may download the TeX bundle; no model, dataset or GPU is needed.
ACL style files, fonts, margins and line spacing remain unchanged.

## Verify the central prospective results

From the extracted source directory:

```sh
python -B core_records/verify.py
```

This uses only Python's standard library. It reads the included ZIP directly,
checks its manifest and original file hashes, and reconstructs all seven
methods' text/token change counts over all 384 planned pairs. For all 170
prospective interventions it checks initial target agreement, tracing,
own-count replay, restoration, donor-count use, schedule coverage, both raw
and reconstructed target cache fingerprints, and complete generated token/text
transfer. There are 60,408 matched target cache events across both directions.
It independently reruns the pinned official arithmetic score and the unchanged
explicit-number extractor on all supplied arithmetic answers. The resulting
cross-tab retains unresolved cases and distinguishes 16 official-pass changes
from 8 numerical-correctness changes.

All original condition JSONs are byte-exact; the reference/score projections
remove machine/config paths without changing prompt, reference or score
content. `core_records/README.md` describes these distinctions. QA score labels
are supplied but not rescored. Token IDs are compared, not newly decoded by a
tokenizer. Hash checks and saved-record agreement do not regenerate tensors or
establish external replication.

## Recompute the archived practical study's existing statistics

```sh
python -B record_summaries/verify_statistics.py
```

Requires NumPy; verified using 2.1.3. The 7,680 supplied paired endpoint records
were checked against the original per-answer score records. The verifier
preserves the original comparison order, continuous seeded RNG stream,
10,000 batch bootstrap resamples per contrast, and 100,000 random sign flips
for the sole primary contrast. It reproduces all 40 contrasts, their reported
intervals and the primary p-value 0.05867941320586794. The primary conclusion
still fails its 0.05 criterion. No new test family or scoring policy is used.
`STATISTICS.json` specifies the statistic, tie tolerance, add-one correction,
percentile calculation and answer-level unresolved assignments before batch
averaging and shared-index resampling.

## Reconstruct archived implementation timing

`record_summaries/README.md` defines the per-plan median and geometric-mean
ratio calculation from `implementation_calls.csv`. The environment JSON and
order CSV disclose the original single A6000 execution, software, method/mode
ordering and contention observations. All 864 call positions match the worker's
seeded shuffle; 4,780 saved telemetry samples contain no foreign-process or
polling-error observation. This is sampled monitoring, not continuous exclusion.
There are two measured calls per plan/method/mode; these reused-question
comparisons do not establish universal performance.

## Provenance and preserved evidence

Original September 22 revision receipts are in the research repository at
`provenance/manuscript_verifiability_revision_2026-09-22/`:
`BEFORE.zip`, `CORE_EXPORT.json`, `CORE_VERIFICATION.json`, `METHOD_AUDIT.json`,
`STATISTICAL_RECHECK.json`, `SEMANTIC_REVIEW.md` and `VALIDATION.json`.
`VERIFIABILITY_LEDGER.json` in this package binds the new artifacts and checks.
The export script reads original records and produces the supplement; it never
modifies completed collection or analysis files.

Earlier review/method ledgers remain dated snapshots. The prior CPU audit of
400 cases includes 16 selected development cases in addition to this package's
384 prospective pairs; its 184 changing cases comprise 170 prospective and 14
development cases. These cohorts are not pooled for incidence estimates.
The September 20 `EVIDENCE_LOCAL.zip` and the original long paper are unchanged.
Their embedded source packages describe that historical release.

`ARTIFACT_MAP.md` identifies the included files and remaining local-only
studies. Collection/source-inspection copies retain their original imports;
their presence is not a fresh-execution environment. Checkpoints, benchmark
acquisition and the recorded runtime are separate requirements. The
expanded weight study described below is a separate, completed collection.

## Expanded weight study — 23 September 2026

The current source package adds `weight_records/`, with every one of the
9,216 planned answers (2,304 B4 calls), inputs, references, quantization
manifests, analysis summaries and the pinned scoring-source copies. The
384 questions are shared across three models, not 1,152 distinct questions.
Use the root release manifest to verify the downloaded files.

```sh
python -I -S -B weight_records/verify.py
python -I -B weight_records/verify_statistics.py
python -I -S -B weight_records/verify_recovery.py
```

The first checks coverage, exact hashes, arithmetic rescoring, saved matrix
controls and all method summaries using Python's standard library. QA scores
are retained. The second uses NumPy (checked with 2.0.2) to repeat all 27
model-specific, B4-cluster descriptive bootstrap intervals, preserving seed
922453 and 10,000 draws. Unresolved correctness remains unknown.

The third verifies an exact repeated four-answer control against the supplied
Qwen prefix. Collection was interrupted after 702 Qwen calls; their files were
preserved, and only 66 missing calls were collected. The recovery checked
original/compressed-weight hashes and runtime metadata before the repeat.
Its four control answers are excluded from the 9,216 research answers. The
original worker exit code is unknown; the recovery exit is zero. A prior
failed recovery check compared in-memory tuples with JSON lists and exited
before collecting any missing research call. JSON-normalized equality fixed
that serialization comparison without changing generation or endpoints.
The failed attempt and original files remain in local provenance.

`EXECUTION_SETTINGS.json` discloses actual runtime, method order, seeds,
grouping and sampling boundaries. The local audit additionally rescored all
QA answers, decoded all 9,216 token sequences including EOS, and matched 700
original BF16 matrices to pinned checkpoints. Its receipt is supplied, but
performing that checkpoint audit requires separately obtained checkpoints.
Neither a saved-record audit nor checkpoint identity establishes external
replication of generated answers.

Current research-repository receipts are in
`provenance/manuscript_weight_extension_2026-09-22/` and
`provenance/hqq_weight_partition_fresh_2026-09-23_recovery_v2/`.
The original configuration, input allocation, analysis endpoints and prior
cache evidence remain frozen. `WEIGHT_FRESH_LEDGER.json` records table hashes at the original weight-study
export. Later editorial caption changes leave every data cell unchanged;
`SOURCE_MANIFEST.json` in the extracted archive records current file hashes.

## Exploratory task differences

`record_summaries/analyze_task_difference.py` uses only Python's standard library
to reconstruct `TASK_DIFFERENCE.json` from the two included raw archives. It
checks their hashes and reads every native pair in the cache and fresh-weight
studies. Per-model/task output-length medians combine both arms and include EOS.
First differing token positions include EOS; the 10/32/64-token prefixes keep
early EOS and do not equalize realized lengths. Initial cache differences and
recompression steps are recorded only before each target ends.

This analysis is exploratory and was requested after main results were known.
It does not establish task- or length-specific causality, independent model
samples, changes in answer correctness, or new model execution. An independent
aggregation of token lengths and first differences cross-checks all ten groups.
Prior experiment records, scores and registered intervals remain unchanged.

The earlier draft has four main pages and supporting appendices. The precision
diagnostics and their controls are identified separately.

The 2 October reviewer additions are checked with
`python -I -B record_summaries/reviewer/verify.py`. This reproduces descriptive
counts, timing dispersion and numerical extraction from saved data. It does
not regenerate tensors or model answers. The standard HQQ-cache example was
checked against the pinned collector API and syntax-checked, not GPU-executed
as a new model experiment.

## Preserved second reviewer revision

The later third-review extension below supersedes its arithmetic subset for
current full-generation summaries; original records remain byte-exact.

The current release includes both-layout, per-task decomposition of every
ordinary-batch method and the raw optimizer-only timings:

```sh
python -I -S -B record_summaries/second_review/analyze_rebatch.py
python -I -S -B record_summaries/second_review/verify.py
python -I -S -B reproduction/run.py --check-inputs
```

The decision-only precision experiment retains FP16 local updates, subtraction
and absolute values, changing only the shared mean to `mean(dtype=float32)`.
The original 384 test pairs supply unconditional initial trajectories; 16
questions per task, ranked by input ID before new inference and reused across
two models, supply 64 full-generation pairs. It is a diagnostic on reused test
inputs, not another independent accuracy benchmark. The new records include
actual reconstruction norms rather than inferring magnitudes from hashes.

`reproduction/README.md` gives executable causal and precision comparisons on
a selected frozen input, exact model revisions, dependency instructions and
explicit GPU admission. All original HQQ and scoring records remain unchanged.
The causal launcher passed an actual GPU smoke test on one QA input, including
tracing, own-count replay, cross-count replay and restoration. Its 14 answers
are separate controls, excluded from scientific totals. `SMOKE_VALIDATION.json`
and `smoke_records.zip` bind the executed code and controls. This is a same-host
test, not independent external replication. The full decision-precision
collection separately passed original-record and repeated-execution checks.

## Third reviewer revision

```sh
python -I -S -B record_summaries/third_review/verify.py
```

This standard-library check covers all 256 arithmetic FP32 pairs and the
512 new target answers, the 9,216-answer test rebatch replication, 64 pairs'
actual endpoint errors and 256 tensor-padding runs. The previous 32 arithmetic
FP32 pairs are repeated exactly and counted once. The earlier 32 QA generation
pairs are retained, giving 288 unique full-generation model/question pairs
across the two precision revisions. Native baselines come from the unchanged
core archive. Controls and auxiliary companion outputs are separate from the
reported target-answer totals.

The verifier independently reconstructs all six seeded permutations and padded
input hashes, checks original target tokens, validates every worker repeat and
common control, reuses unchanged arithmetic scorers, and evaluates new QA
answers with pinned HotpotQA functions. It recomputes per-model/task/layout
text changes, numerical-correctness flips with unresolved coverage, quality
bounds, output lengths and the sole primary seed-level sign-flip contrast.
Inference remains conditional on these fixed questions/models and the stated
symmetry assumption; other metrics are descriptive. Recorded norm sanity
checks do not independently regenerate the hidden states.

`TOKEN_DECODING_CHECK.json` records a separate CPU re-decoding/EOS check with
pinned tokenizers. `EXECUTION_SETTINGS.json`, `RUNTIME.json` and `PROTOCOL.txt`
document the actual allocation and environment. No human labels, altered
scorers, quality-superiority conclusion or production-speed claim is added.

Fourth revision: `python -I -S -B record_summaries/fourth_review/verify.py`
checks actual-KV timing records, original-input bindings and the descriptive
initially-equal-cache cohort analysis. Timing is not full-generation latency.
