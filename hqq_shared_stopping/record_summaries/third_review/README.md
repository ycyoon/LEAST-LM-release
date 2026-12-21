# Complete arithmetic ablation and test-set rebatching

This extension preserves the original cache/weight records and the earlier
precision diagnostic. It adds four bounded measurements, with the scope and
primary contrast fixed in `PROTOCOL.txt` before new generation.

| Evidence | Allocation | Files |
| --- | --- | --- |
| FP32 shared stopping throughout generation | All 256 original test arithmetic model/question pairs; 512 new answers | `precision_records.jsonl.gz`, `PRECISION_SUMMARY.json` |
| Natural test-set rebatching | 192 questions, two models, three methods, eight layouts; 9,216 answers | `rebatch_records.jsonl.gz`, `REBATCH_SUMMARY.json` |
| Actual reconstruction error after a fixed number of updates | 64 previously input-selected pairs, both companions, k=0/2/4/8/20 and native/FP32 endpoints | `endpoint_records.jsonl.gz`, `ENDPOINTS_SUMMARY.json` |
| Padding sensitivity with fixed attended values | 16 tensors, two padding patterns, four lengths, two methods; 256 runs | `PADDING_RECORDS.json` |

For the arithmetic ablation, native answers come from the unchanged original
core archive. The previous 32 arithmetic FP32 pairs are repeated exactly and
counted once in the complete 256-pair allocation. The earlier 32 QA pairs are
retained in `../second_review/`; they are not newly expanded. Therefore the
updated full-generation evidence covers 256 arithmetic plus 32 QA pairs, not
an additional independent 64-pair sample. Control answers are outside these
totals. The new records include initial and rolling cache norms, restricted in
analysis to the common target lifetime. Equal-raw rolling calls before the
first token difference are distinguished from calls after histories diverge.
These associations are descriptive, not a dose-response intervention.

Natural rebatching uses the frozen test questions, source order, length sorting
and six SHA256-derived shuffle seeds. BF16, native HQQ and fixed 20 each use
their own source-order answer as the reference. The primary contrast is the
native-minus-fixed-20 text-change fraction, averaged over the two models and
all 192 questions, with six seed-level paired observations. Its exact two-sided
64-sign enumeration assumes symmetric seed-level differences, conditional on
the fixed questions/models. No question-level independence or causal isolation
of stopping is asserted. Other metrics and length sorting are descriptive.
`REBATCH_DATA.json`, `REBATCH_PLAN.json`, `REBATCH_JOBS.json` and the compressed
token catalog bind every allocation and input. All worker repeat controls are
retained separately in `rebatch_controls.jsonl.gz` and excluded from totals.

The endpoint k=0 retains the legacy FP16 initialization with zero updates; it
is **not** the optimize=False comparator. Errors are measured from stored BF16
reconstructions. The padding check compares attended reconstructions with the
same tensor without prepended padding. Its correlated synthetic comparisons
are not estimates of production failure frequency. `PADDING_SUMMARY.json`
retains each pattern/length result, including unchanged cases. `GROUP_MAPPING.json`
separately records a contiguous-tensor index check for axes 0 and 1, not
axis-0 generation results.

`DEVELOPMENT_TASKS.json` expands the existing nine-method development rebatch
study; no development answer was regenerated. `PLATEAU_EXPLANATION.json`
reconciles improving FP32 means with actual continuation: all 4,053 improving
ties without continuation had already reached the 20-update cap.

## Saved-record audit

From the source root, run:

```sh
python -I -S -B record_summaries/third_review/verify.py
```

This standard-library audit checks hashes, complete coverage, original baseline
agreement, earlier-subset continuity, worker controls, seeded layouts, original
target token IDs and independently reconstructed padded input hashes. It
recomputes the summaries, arithmetic and HotpotQA scoring, and the sign test.
It checks measured norm records but does not regenerate hidden states or
independently recompute the norms. The original scorers are unchanged; unresolved
numerical answers remain unknown. No human grading is added.

`EXECUTION_SETTINGS.json` contains the original relative configuration references
and scientific settings; `RUNTIME.json` identifies the actual runtime.
The collection sources are in `../../inspection_sources/third_review/`.
Those inspection copies retain project imports and are not standalone launchers.
The separately executable selected-input causal/FP32 capsule remains in
`../../reproduction/`, with its prior GPU smoke controls preserved unchanged.
All upstream source notices and hashes are retained; the copied HotpotQA
functions are identified in `SCORING_PROVENANCE.json`.
