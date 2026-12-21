# Claims and evidence

Paths below are relative to the research repository. The separate local evidence archive
preserves the primary record paths; `ARTIFACT_MAP.md` identifies repository-only
revision receipts and the files included with the manuscript. The prospective
claims below can now be checked directly from `core_records/records.zip` by
`core_records/verify.py`, without the original repository.

| Manuscript claim | Primary recorded evidence | Interpretation boundary |
| --- | --- | --- |
| Native development changes: 404/960 at two bits, 227/960 at four bits; all matched controls invariant | `artifacts/general_integrity_development_2026-09-15/analysis/complete_v3/SCORING.jsonl` | 192 questions reused across five models; not 960 independent questions or test accuracy |
| Prospective 170/384 text changes, 16 official changes, 9 numeric-value changes, 8 resolved correctness changes, 246/256 arithmetic pairs resolved | `artifacts/integrity_strengthening_2026-09-17/analysis_complete/PAIRS.jsonl` and `SCORED_ANSWERS.jsonl` | Final numbers, not a reasoning-error census; model reuse and unresolved answers remain |
| All 170 prospective text changes transfer bidirectionally under count exchange | `analysis_complete/CAUSAL.jsonl`, case `COMPLETE.json` seals, traced/own/cross/restored condition records | Offline audit checks saved raw/reconstructed tensor fingerprints and full token/EOS records; not fresh GPU recomputation or external replication |
| Request-local stopping does not establish quality superiority | Prospective scored answers and the complete seven-method quality table | Unresolved-output bounds are not confidence intervals; bootstrap contrasts are descriptive and unadjusted |
| Complete compression costs 8.3345 ms native, 3.1205 fixed 4, 7.8219 fixed 20, 12.9050 request-local | `artifacts/a6000_followups_2026-09-17/cost_replay_1/compression/timing/CASES.jsonl` | Geometric means of 36 condition medians, nine timed repeats; not generation latency |
| Rebatching changes BF16 too: shuffle 75/384 BF16, 120/384 native, 103/384 request-local | `artifacts/a6000_followups_2026-09-17/rebatch/analysis/SCORED.jsonl` | Does not isolate shared stopping or estimate its causal excess |

| Official-pass changes split into 5 same-number, 6 different-number and 5 unresolved pairs; 8 correctness changes are not a subset of the 16 official changes | `REVIEW_LEDGER.json`, reaggregated from prospective `SCORED_ANSWERS.jsonl` and cross-checked against `PAIRS.jsonl` | Of 9 value changes, 6 change both judgments, 2 change final-number correctness alone, 1 changes between two wrong values |

| All 384 prespecified prospective pairs retain exactly the frozen target and companions | `METHODS_LEDGER.json`, complete `AUDIT.json` in the methods-revision provenance, and included `record_summaries/prospective_coverage.csv` | Failed execution attempts did not remove or replace a planned pair; this does not make model-reused questions independent |

## Deliberately excluded claims

The paper does not claim a superior quantization algorithm, a compelling need
to choose HQQ over Quanto, widespread affected deployment, all-backend failure,
general batch invariance, information leakage, or a calibrated acceptance
probability. Simple fixed counts and no optimization are valid repairs in the
tested matched setting. Consistent wrong answers are never counted as an
accuracy improvement. Failed gates and interrupted later timing studies are
not represented as successful confirmation.

The original longer manuscript and all earlier experiments are preserved.
Generic numerical examples and abandoned deployment hypotheses are outside the
focused short-paper argument, rather than evidence for broader NLP impact.

## Expanded weight-compression study

The new study is separately specified and does not change the older pilot's
failed four-correctness-changes-per-24 advancement gate.

| Claim | Evidence | Boundary |
| --- | --- | --- |
| Joint/separate compression changes math texts in 162/256, 184/256, 208/256 pairs and QA texts in 7/128, 6/128, 14/128 (Llama/Qwen/Mistral) | `weight_records/records.zip`, `WEIGHT_FRESH_LEDGER.json`; local `artifacts/hqq_weight_partition_fresh_2026-09-22/analysis/SUMMARY.json` | 384 fresh questions shared across three models; same HQQ lineage; BF16 reconstructed-weight inference |
| Confirmed math correctness changes: 7, 3, 7; unresolved pairs: 20, 15, 200 | Same records, frozen explicit-number extractor, `tables/weight_fresh_details.tex` | Both directions occur; unknown answers stay unknown; Mistral coverage prevents general accuracy conclusions |
| 300 exact bidirectional matrix count checks and 500 invariant fixed-budget layer checks | Included quantization manifests and portable audit | Matrix controls, not another full-answer replay or independent GPU replication |
| All 9,216 research answers are present once | Record manifest, portable verifier and `RECOVERY_CONTROL.json` | Original Qwen exit unknown; 702 preserved calls plus 66 recovered calls; four control answers excluded |
| 700 original matrices match pinned checkpoints and all 9,216 outputs decode exactly | Included local checkpoint/token-audit receipt | CPU verification with original checkpoints, not regenerated inference |

Fresh study settings and selection/exposure audit are recorded in
`configs/hqq_weight_partition_fresh_2026-09-22.json`,
`docs/hqq_weight_partition_fresh_protocol_2026-09-22.md`, and the corresponding
provenance directory. Local original outputs remain untouched; the Qwen
assembly has explicit prefix/suffix hashes and an unknown original exit code.

## Exploratory task difference

| Observation | Included evidence | Boundary |
| --- | --- | --- |
| Cache QA length medians are 5/5 tokens, math 202/266.5; 94 of 169 changed math pairs first diverge after token 64 | `record_summaries/TASK_DIFFERENCE.json`, `analyze_task_difference.py`, original native conditions in `core_records/records.zip` | Both native arms, lengths include EOS; post hoc description, not a length intervention |
| Within the first 64 tokens, math changes in 39/128 and 36/128 versus QA 0/64 and 1/64 | Same records and script | Original early EOS retained: common prefix cap does not equalize realized generation lengths or task content |
| All 128 QA pairs have changed initial reconstructed caches; 127 keep the same text | Original native cache fingerprints and outputs | Raw initial target cache hashes match; this does not measure logit margins or prove why the selected token remains unchanged |
| Weight math length medians 216/278/249 versus QA 5/4.5/7; first-64 changes 80/256, 99/256, 114/256 versus 7/128, 6/128, 14/128 | `weight_records/records.zip` and exploratory analysis | Unquantized cache; rolling KV recompression cannot be the sole explanation across both studies; task, prompt and length remain confounded |

## Archived studies outside the rendered paper

These records remain preserved but are not current manuscript claims.
See `APPENDIX_SCOPE.md` for exclusion reasons.

| Historical observation | Evidence | Boundary |
| --- | --- | --- |
| Bottle example transfers 128 target cache events and answers 6 versus 72 | `artifacts/integrity_strengthening_2026-09-17/development_00_llama8b/case_000/` | Selected illustration; excluded from prospective incidence |
| 72 optimizer conditions plus 36 compression conditions yield 7,128 timing samples | Same cost root, `chunked/timing/CASES.jsonl` and `compression/timing/CASES.jsonl` | Different timed regions; loading and warmups excluded |
| Practical key-4/value-0 candidate fails the prespecified criterion, p=0.058679; fixed 8 gives Qwen 241 correct versus 239 | `artifacts/hqq_practical_fresh_scoring_v3_2026-09-19/analysis/SUMMARY.json` and both model `CALLS.jsonl` | 6,912 answers; primary and all secondary contrasts retained; no post hoc best-budget claim |
| Implementation candidate is 22.05% faster than basic fixed 4 but only 2.27% than compiler control; slower than BF16 on 18/24 natural and 24/24 replay plans | `artifacts/hqq_decode_practical_timing_v4_2026-09-20/analysis/SUMMARY.json` and both model `CALLS.jsonl` | 864 calls, 576 measured, 48 reused questions; old runtime, shared CPU, not universal speedup |
| Weight partition changes QKV reconstructions (55/96, 77/108), but correctness flips only 1/24 and 0/24 | `artifacts/hqq_weight_partition_2026-09-20/model_analysis_v3/SUMMARY.json`, model records and manifests | Same HQQ lineage, reused development questions, controlled BF16 reconstruction; no int4 runtime or prevalence claim |
| Joint versus separate weight compression changes 13/24 Llama and 18/24 Qwen arithmetic texts, with 0/24 QA changes per model; 204 matrix count interventions and 340 fixed-method layer checks pass | Appendix-table reconstruction in `WEIGHT_CONSISTENCY_LEDGER.json`, bound to `model_pilot/*/CALLS.jsonl` and `*_WEIGHTS.json` | Final-number correctness resolves for 23/24 pairs per model; packet interventions are matrix-level recorded checks, not additional generation trials |
| Practical Qwen correct count increases 232→239: resolved wrong/correct net +4 and unresolved/correct net +3 | `REVIEW_LEDGER.json`, raw `qwen8b/CALLS.jsonl` under the practical-study root | 3-by-3 state transitions use stored final-number labels; the p-value and failed primary criterion remain unchanged |
| The six implementation methods have natural time ratios 0.7667/1.0000/0.8233/0.8242/0.7976/0.7795 to Basic fixed 4 | Included `record_summaries/implementation_calls.csv` and `implementation_plans.csv`, with source hashes in `METHODS_LEDGER.json` | Ratios use per-plan medians then a geometric mean; BF16 has its own natural outputs; reused plans and two measured calls |
| All 40 planned budget contrasts can be recomputed from included paired deltas | Included `record_summaries/practical_contrasts.json`, `practical_pairs.json`, `STATISTICS.json` and `verify_statistics.py` | Original analysis reproduced; one primary test and 39 unadjusted descriptive contrasts; raw paired answer records remain local |

## Decision-precision diagnostic (second review)

All 384 original test pairs contribute 26,112 initial matched calls; no
selection by answer change is used. Native/FP32 shared means produce
10,543/614 different initial reconstructed caches. A frozen input-only
subset gives 21/16 changed texts out of 64 pairs, respectively, with
FP16 local updates and all generation settings retained. Native initial
fingerprints and all 128 native subset answers match the original archive.

`record_summaries/second_review/PRECISION_SUMMARY.json`, the supplied trajectory
and full-answer records, and `verify.py` bind those claims. Nonzero relative
L2 differences and quantization errors are measured from actual fresh cache
values; offline verification checks stored norms and consistency bounds, not
a new hidden-state computation. Neither general quality/cost superiority nor
independent new-test accuracy follows. The excluded shared-device prefix is
provided for the exact migration control.

## Third-review extension

| Observation | Included evidence | Boundary |
| --- | --- | --- |
| FP32 changes 129/256 math answers versus native 169/256; transitions are 95 both, 74 native-only, 34 FP32-only and 53 neither | `record_summaries/third_review/precision_records.jsonl.gz`, `PRECISION_SUMMARY.json` | All original test math pairs; original native baseline; prior 32 FP32 math pairs repeated exactly and counted once |
| 23/67 pairs with identical initial FP32 caches later change answers; 174 equal-raw rolling calls before output divergence have different counts and reconstructed caches | Same records with per-call norms and common-lifetime checks | Observational per-pair decomposition; post-divergence cache changes are not treated as initial causes; no dose-response or logit-margin claim |
| Native/FP32 numerical-correctness flips are 8/246 and 7/248 resolved pairs | Unchanged reference-blind extractor and supplied raw outputs | Coverage differs; this does not establish accuracy superiority |
| Fixed 20 has lower relative L2 and MAE than fixed 4 in all 4,352 matched target calls | `endpoint_records.jsonl.gz`, `ENDPOINTS_SUMMARY.json` | 64 input-selected pairs; modest reconstruction improvement, not answer quality; k=0 is legacy FP16 initialization, not optimize=False |
| Request-local/fixed-20 attended reconstructions change in 58/96 versus 0/96 padding comparisons | `PADDING_RECORDS.json` | Sixteen synthetic attended tensors, two padding patterns, three nonzero lengths; correlated comparisons, not deployment incidence |
| All 4,053 improving native ties without FP32 continuation already reached the 20-update cap | `PLATEAU_EXPLANATION.json`, independently checked against prior trajectories | Separates failure of the strict test from actual early termination |
| Every original rebatch method has long/short and arithmetic-correctness decomposition | `DEVELOPMENT_TASKS.json` and prior 10,368-answer archive | Existing development layouts; unfavorable short-QA outcomes retained |
| New test rebatching covers 192 fixed questions, two models, three methods, source/sorted order and six shuffles | `rebatch_records.jsonl.gz`, `REBATCH_SUMMARY.json`, plans, token catalog and worker controls | 9,216 answers; only six seed-level units for the sole primary contrast; questions/models reused; no causal isolation of stopping |

The primary native-minus-fixed-20 text-change contrast averages 8.3767 percentage points across six seeds, with exact sign-flip p=0.03125. This assumes symmetric seed-level differences and is conditional on the fixed question set. All other endpoints are descriptive.

## Fourth reviewer revision

- Main natural-rebatch table: unchanged six-seed records; numerical flips
  17/1484 BF16, 64/1501 native, 62/1496 fixed20. Repeated questions are not
  independent samples, and the contrast also changes the update budget.
- Actual initial-KV timings: `record_summaries/fourth_review/COST_SUMMARY.json`
  and `actual_cost_records.jsonl`; 96 tensors,2592 samples. Fixed20/native/noopt
  geometric means 6.22/6.35/0.52ms. Llama QA is slower under fixed20.
- Initial-cache-agreement cohorts: `record_summaries/fourth_review/COHORTS.json`;
  descriptive model differences do not identify why perturbed caches change
  outputs. All prior precision records are unchanged.
