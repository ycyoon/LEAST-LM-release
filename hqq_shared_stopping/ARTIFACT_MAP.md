# Artifact map — 23 September 2026 weight-study extension

The supplied `SOURCE.zip` contains self-contained typesetting inputs, anonymous
prospective records, portable record/statistics verifiers and selected source
files for inspection. The separate `reproduction/` capsule provides a runnable
subset entry point; checkpoints and the documented runtime are external.
The central cache-study source and verification records are available in the
[public repository](https://github.com/ycyoon/LEAST-LM-release),
under `hqq_shared_stopping/`. In a repository download, first run
`python -B restore_records.py` in that directory to assemble and hash-check
the split record archive. `SOURCE.zip` already contains the assembled archive.
No external replication is claimed.

## Included in SOURCE.zip

All paths in this section are relative to the extracted `short_paper/` directory.

| Reader task | Included files | What they establish |
| --- | --- | --- |
| Build the review PDF | `main.tex`, `body.tex`, `appendix.tex`, `limitations.tex`, `values.tex`, `references.bib`, ACL style files, `tables/`, `figures/`, `Makefile` | Typesetting needs Tectonic; no data, checkpoint, or GPU needed |
| Inspect the new cross-tabulations | `REVIEW_LEDGER.json`, `tables/pass_value_transitions.tex`, `tables/practical_transitions.tex` | Exact cell counts and SHA256 links; prospective source records are now included in `core_records/`, while practical transition source outputs remain local |
| Inspect existing aggregate provenance | `NUMERICAL_LEDGER.json`, `WEIGHT_CONSISTENCY_LEDGER.json`, `CLAIM_EVIDENCE.md` | Original evidence references; historical hashes identify their respective release snapshots |
| Read full user prompt templates and pinned evaluator revisions | `inspection_sources/PROMPTS_AND_SCORERS.json` | Verbatim QA, document, and arithmetic templates; upstream scoring revisions |
| Inspect official-score dispatch and final-number extraction | `inspection_sources/scripts/general_integrity_score_20260915.py`, `integrity_final_value_20260917.py` in the same directory; `inspection_sources/upstream/gsm8k/dataset.py` | Strict benchmark scoring versus automatic numerical extraction; upstream GSM8K license included |
| Inspect prospective companion selection | `inspection_sources/scripts/integrity_strengthening_prepare_20260917.py` | Seeded hash ranking, old-question/document exclusions, distinct targets and companions selected before output |
| Inspect tokenization, truncation, padding and generation | `inspection_sources/scripts/general_integrity_collect_v2_20260915.py`, `general_integrity_explicit_mask_20260915.py` | Common target layout, explicit attention mask, fixed batch rows, target-EOS clipping |
| Inspect the actual HQQ update and stopping ordering | `inspection_sources/upstream/hqq/optimize.py` and its `LICENSE` | Frozen optimizer source; group-local updates and the tensor-wide continuation decision |
| Inspect count-only intervention | `inspection_sources/scripts/general_integrity_legacy_count_20260915.py`, `integrity_strengthening_collect_v3_20260917.py`, `general_integrity_public_qa_causal_20260915.py`, `kv_hqq_scoped_cache_v2.py`, `hqq_active_request_20260915.py` | AST comparison, own/cross-count execution, per-event fingerprints, schedule coverage |
| Inspect the recorded causal audit | `inspection_sources/scripts/verify_integrity_strengthening_raw_20260917.py` | Verifier logic; requires separate raw records and original config |
| Inspect this revision's reaggregation | `inspection_sources/revision/reaggregate.py` | Counts reconstructed from existing outputs/labels; requires its original repository location and separate raw records |

`inspection_sources/MANIFEST.json` gives the original repository location and
SHA256 of every byte-exact copy. These Python files retain their original imports
and path assumptions. They are supplied for inspection; the selected files do
not constitute a dependency-complete runnable collection pipeline. Do not use
archived GPU assignments or memory limits as settings for a new server.

The official HotpotQA scorer is separately pinned to
[`3635853403a8735609ee997664e1528f4480762a`](https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py).
Its frozen local copy is under
`provenance/general_integrity_development_2026-09-15/data_sources/hotpotqa/hotpot_evaluate_v1.py`
in the research repository; it is not embedded in this source ZIP. Other
benchmark revisions are indexed in `PROMPTS_AND_SCORERS.json`.

## Additional method and result disclosures included in SOURCE.zip

| File | Included information and limits |
| --- | --- |
| `record_summaries/practical_contrasts.json` | All 40 registered contrasts: two candidates × five fixed baselines × two models × two tasks, with endpoints, estimates, stored intervals, and the primary comparison's p-value. The 39 secondary comparisons are descriptive/unadjusted. These are the original results, not new tests. |
| `record_summaries/implementation_calls.csv` | All 864 recorded implementation call times, including 288 warmups and 576 measured calls; method, mode, repetition, plan ID and peak allocation are retained. Full implementation-study generated token arrays and telemetry remain local. |
| `record_summaries/implementation_plans.csv` | The 24 plan definitions: model, task, four benchmark question IDs, padded width and output cap. This indexes the actual inputs; it is not a copy of every tokenized prompt. |
| `record_summaries/prospective_coverage.csv` | All 384 completed prespecified model–question pairs, their two original companion IDs and sealed input-file hashes. Prospective target/companion prompts, target input IDs and generated tokens are now included in `core_records/`. |
| `METHODS_LEDGER.json` | Hashes and checks binding these exports to the stored analysis, allocation and timing records. |
| `inspection_sources/COST_SETTINGS.json` | Exact synthetic distributions, shapes, seeds, precision, optimizer/timing settings, Quanto/HQQ cache axes, and frozen compiler selection. Excludes host-specific execution assignments. |
| `inspection_sources/scripts/kv_hqq_request_schedule.py`, `a6000_chunked_active_20260917.py` | Device-masked full-loop and periodic-host-compaction implementations. The existing `hqq_active_request_20260915.py` defines serial native and per-update compaction. |
| `inspection_sources/scripts/a6000_tensor_inputs_20260917.py`, `a6000_rebatch_cost_20260917.py`, `kv_hqq_qa_cache.py` | Frozen input reload/hash validation, full-compression timer and actual backend axis configuration. |
| `inspection_sources/scripts/hqq_layer_budget_cache_20260919.py`, `hqq_fixed_point_cache_v3_20260920.py`, `hqq_fixed_point_fused_v3_20260920.py`, `hqq_decode_update_20260920.py` | Basic fixed-4, exact quantizer kernel, and eager/compiled/direct cache read/update definitions. |
| `inspection_sources/scripts/hqq_decode_practical_timing_v2_20260920.py`, `analyze_hqq_decode_practical_timing_20260920.py`, `analyze_hqq_practical_fresh_20260919.py` | Actual six-method timing worker, median-ratio aggregation and the 40-contrast analysis. The completed campaign was named v4 but used the pinned v2 worker. |
| `inspection_sources/revision/audit_methods.py` | This revision's saved-record reconstruction and allocation audit. Execute only at its original repository location with the original inputs. |

The included timing CSV permits reconstruction of the six-method implementation table without GPUs or the
separate raw archive; `record_summaries/README.md` gives the aggregation rule.
The new paired-delta file and verifier reproduce the inferential analysis with
NumPy; raw practical-study response text is not supplied. The historical inspection copies are not a complete runtime. The separate
`reproduction/` capsule now provides a selected-input executable entry point
with its transitive local modules, settings and prompts; checkpoints are external.

## Central evidence and portable verification included in SOURCE.zip

| File | Reader-verifiable content |
| --- | --- |
| `core_records/records.zip`, `MANIFEST.json` | All 384 prospective pairs: 5,376 baseline answers and all 170 recorded interventions, complete output text/IDs, call counts, cache fingerprints, controls, reference inputs and stored scores. Original condition/count/plan/seal files are byte-exact; reference and score fields are projected to omit machine paths. |
| `core_records/verify.py`, `README.md` | Standard-library-only verification from relative package paths. Recomputes all control/transfer counts and the arithmetic score/number cross-tab from text. QA labels are supplied without rescoring; token IDs are compared without fresh decoding. |
| `record_summaries/practical_pairs.json`, `STATISTICS.json`, `verify_statistics.py` | All 7,680 paired endpoint differences across 40 contrasts, original resampling settings and portable NumPy recalculation. The exporter checked each paired delta against original answer scores. |
| `record_summaries/IMPLEMENTATION_ENVIRONMENT.json`, `implementation_order.csv` | Same single A6000 for sequential model workers, runtime/driver/CUDA settings, seeded interleaving, complete order and observed absence of other GPU compute jobs. |
| `record_summaries/REQUEST_LOCAL_MAPPING.json` | The full-loop masked implementation is used for prospective quality and whole compression; active compaction/periodic host checking belong to optimizer-only costs. |
| `VERIFIABILITY_LEDGER.json` | Original source hashes, export hashes and central verification/statistical results. |

The central record ZIP is approximately 123 MB (decimal). Its byte-exact original
files have anonymous case paths; no server account, host identifier, GPU UUID
or launch PID is added to the supplement. Original prompt/reference content is
retained. A complete offline record audit does not recompute hidden states or
establish that fresh GPU execution will reproduce them.

## Separate, frozen local evidence archive

Repository location:
`provenance/manuscript_short_2026-09-20/EVIDENCE_LOCAL.zip`.
This is the unmodified September 20 research handoff, retained locally by the
authors. That historical archive is not included in SOURCE.zip. The prospective subset
is now separately packaged and supplied as described above. The historical archive
is not a public or anonymized supplement; it preserves original relative paths and local provenance. Its
`README_EVIDENCE.md` and `SHA256SUMS.json` describe and authenticate its contents.
It includes:

- `artifacts/integrity_strengthening_2026-09-17/analysis_complete/{SCORED_ANSWERS,PAIRS,CAUSAL}.jsonl`, all 400 case seals and their 8,074 referenced condition/input/count files.
- Prospective raw per-case `INPUT.json` records, including the realized target and companion prompts.
- Development/rebatch scored answers, tensor timing samples, practical-study calls, weight-pilot calls/manifests, and frozen analysis summaries at the paths in `CLAIM_EVIDENCE.md`.
- The original numerical renderers/verifiers and `configs/integrity_strengthening_2026-09-17.json` needed for the recorded causal audit.

The original archive does **not** include all collectors, scoring source files,
full prospective selection inputs, or the environment for fresh execution. Its
embedded manuscript and ledgers describe the September 20 snapshot, not the
current revision. This revision does not replace or mutate that archive.

## Repository-only revision receipts and execution inputs

- `provenance/manuscript_review_revision_2026-09-22/REAGGREGATION.json`: both new transition tables, main controls and source hashes.
- `provenance/manuscript_review_revision_2026-09-22/CAUSAL_RAW_RECHECK.json`: rerun CPU audit of saved counts, fingerprints and generated tokens; no GPU recomputation.
- `provenance/manuscript_review_revision_2026-09-22/VALIDATION.json`: current PDF, archive, citation, layout and source-preservation checks.
- `provenance/integrity_strengthening_2026-09-17/FRESH_INPUTS.jsonl` and `JOBS.json`: complete prospective allocation and job plan, with original paths.
- `configs/general_integrity_data_2026-09-15.yaml` and the collection configs: full repository/runtime configuration; local dataset/checkpoint paths are intentionally not copied into the anonymous typesetting package.
- `provenance/general_integrity_development_2026-09-15/data_sources/REMOTE_SOURCES.json`: exact upstream-source hashes and download revisions.

Licensed model weights, benchmark acquisition, runtime installation and actual
GPU execution remain separate requirements. Recorded cache fingerprints are
not saved complete GPU tensors. Auditing them verifies consistency of preserved
records; it does not independently regenerate those tensors or generated answers.

Current methods-revision receipts are in
`provenance/manuscript_methods_revision_2026-09-22/`: `AUDIT.json` checks all
400 allocated cases (384 prospective), matching complete INPUT records to the
original frozen JOBS and FRESH_INPUTS without replacements. `VALIDATION.json`
records the final build and package checks. Admission and model-load retries
are preserved in the original `ADMISSION_RECOVERY_AMENDMENT.json` and
`OOM_RECOVERY_1719.json`; those failures preceded scientific outputs.

The current verifiability revision is recorded in
`provenance/manuscript_verifiability_revision_2026-09-22/`.
`CORE_EXPORT.json` binds anonymous archive entries to byte-exact original paths;
`CORE_VERIFICATION.json` is the portable saved-record audit;
`METHOD_AUDIT.json` checks paired endpoints, order and telemetry;
`STATISTICAL_RECHECK.json` reproduces all 40 existing contrasts;
`VALIDATION.json` records final document/package and clean-build checks.
Older validation receipts remain historical snapshots, not current layout checks.

## Expanded weight-study evidence included in this revision

These files are included in the current package. The root release manifest
identifies the files in this release. The older
weight pilot remains historical evidence outside the rendered paper.

| File | Scope |
| --- | --- |
| `weight_records/records.zip`, `MANIFEST.json` | All 9,216 answers, complete B4 inputs/plans, references, scores and recorded weight manifests for the new 384-question, three-model study |
| `weight_records/verify.py` | Portable standard-library completeness/hash/arithmetic-score and saved-matrix-control audit; QA scores retained |
| `weight_records/verify_statistics.py` | NumPy recalculation of all 27 model-specific descriptive batch-bootstrap intervals |
| `weight_records/EXECUTION_SETTINGS.json` | Runtime, seeds, method order, grouping, sampling exclusions and max input lengths without host assignments |
| `weight_records/RECOVERY_CONTROL.json`, `verify_recovery.py` | Exact repeated Qwen B4 control; excluded from scientific counts; original interrupted exit status remains unknown |
| `WEIGHT_FRESH_LEDGER.json` | New source data and table hashes |
| `inspection_sources/scripts/hqq_weight_partition_fresh_20260922.py` and related fresh/recovery files | Byte-exact source inspection; original imports/paths retained, not a complete fresh-execution kit |
| `inspection_sources/upstream/torchao/` | Inspected quantization source and upstream license |

The local audit rescored QA, re-decoded all outputs and matched 700 original
matrices to checkpoints. Portable verification checks its receipt, not those
external checkpoints. The recovered prefix/suffix files, failed first recovery
attempt, source freezes and final PDF/clean-build validation remain in the
research repository. No model weights or GPU host identifiers are redistributed.

## Exploratory task-difference supplement

`record_summaries/analyze_task_difference.py` and `TASK_DIFFERENCE.json` add
portable, post hoc analysis of already supplied native records. No record
archive, scoring source or original statistical endpoint is changed. The
new appendix reports output lengths, complete/prefix divergence and the limits
of causal interpretation. Source/paper revision receipts are author-local in
`provenance/manuscript_results_clarity_2026-09-23/`.

## Focused appendix scope

The paper has four main pages and appendices A–G; the current release receipt
records page and table counts. `APPENDIX_SCOPE.md`
identifies experiments no longer printed. Their table files, summaries and
verification code remain packaged; a file being present does not mean the
current paper reports that experiment. Current editorial/build receipts are
in `provenance/manuscript_third_review_2026-10-02/`; earlier receipts remain
historical snapshots.

## Saved-record additions, 2 October 2026

`record_summaries/reviewer/` extends the package with native development outputs,
all natural-rebatching outputs, raw tensor-compression timings and the new
reviewer analyses. Its manifest hashes the data; `verify.py` independently
recomputes their reported counts from those outputs and the existing core and
weight archives. Original scoring rules and source archives remain unchanged.

## Second-review additions

- `record_summaries/second_review/`: decision-precision trajectories and full
  outputs, reconstruction norms, both-layout per-task rebatching decomposition,
  raw 72-condition optimizer samples and standard-library verification.
- `reproduction/`: executable causal and precision subset runner; original
  collector modules and dynamic optimizer sources, all 384 input allocations,
  pinned model revisions and environment requirements. It uses explicit GPU
  assignment and new output directories; it never terminates other workloads.
- The practical and implementation studies receive a negative-result summary
  in Appendix D. Their full archived tables/records remain available above.

The root release manifest identifies the distributed files. The September 22
pilot counts in older ledgers predate the expanded weight study.

## Third-review additions

`record_summaries/third_review/` contains the complete 256-pair arithmetic
FP32 ablation (512 new target answers), all 9,216 new test-set natural-rebatch
answers and worker controls, 64-pair fixed-budget reconstruction diagnostics,
and all 256 tensor-padding runs. The earlier 32 arithmetic FP32 pairs repeat
exactly and are counted once; the previous 32 QA pairs remain in the second-
review archive. New QA rebatch answers are portably rescored, while the older
core/weight QA score scope is unchanged.

The standard-library verifier checks manifests, original baselines, subset
continuity, measured norm consistency, seeded plans, original target token IDs,
independently reconstructed padded input hashes, worker repeats, scores and
the six-seed sign enumeration. Collection scripts and exact upstream grouping
source are in `inspection_sources/third_review/`, as inspection copies with
project-relative dependencies. The separately runnable selected-input capsule
remains unchanged. The release guide and manifest identify the downloaded
revision.

## Fourth revision

`record_summaries/fourth_review/` contains the frozen actual-initial-KV cost
protocol, all per-tensor timings/counts, model input identities and controls,
and the initially equal-cache cohort analysis. The six-seed numerical flip
sums in the main table are derived from the unchanged third-review records.
Private author submission notes are excluded from the scientific distribution.
