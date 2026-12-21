# Actual KV compression costs and scope corrections

The fixed protocol in `PROTOCOL.txt` adds one bounded compression study, with
no new scientific answer generation. Eight input-selected model/question pairs
(two arithmetic and two QA per model), both companions, and first/middle/last
layers' keys and values yield 96 initial KV batch tensors. Original input,
cache and count bindings match the preceding diagnostic. The scientific
settings, inputs and previous records are unchanged.

`actual_cost_records.jsonl` supplies all 2,592 synchronized wall-time samples,
native count/error traces collected outside timing, output controls and GPU
occupancy observations. `COST_SUMMARY.json` aggregates per-cell medians.
Native/fixed20/no-optimization geometric means are 6.35/6.22/0.52 ms. Fixed20
is slower for Llama QA. Native stops before 20 in 59/96 cells. These are small
initial-cache measurements, not rolling-cache or complete generation timings,
and do not demonstrate that iterative optimization is needed for answer quality.
Both models ran on separately empty A6000 devices; the CPU and bus remained shared.

`COHORTS.json` analyzes the existing 67 FP32 arithmetic pairs with equal initial
caches. It reports later cache differences and generation lengths without
claiming they explain the model gap causally. The main six-seed table reuses
third-review records: native64/1501, fixed20 62/1496 and BF16 17/1484 numerical
correctness changes/resolved comparisons. Questions repeat across seeds.

From the manuscript source root:

```sh
python -I -S -B record_summaries/fourth_review/verify.py
python -I -S -B record_summaries/fourth_review/run_cost.py --check-inputs
```

For fresh GPU timing, first obtain the runtime and checkpoints specified in
`reproduction/README.md`, set its HQQ dependency path, and assign an empty GPU
with at least 33,000 MiB free. The allocator fraction, precision and batch shape
are preserved. The following runs one selected pair; omit `--case` to run all
four pairs for the chosen model. Use a new output directory for every attempt.

```sh
python record_summaries/fourth_review/run_cost.py --model llama8b --case 0 \
  --gpu GPU-REPLACE-WITH-ASSIGNED-UUID --output /absolute/new/output
```

The wrapper resolves the supplied frozen inputs and portable dependency paths;
`collect_actual_cost.py` is the exact collection source. Its original
`COLLECTION_FREEZE.json` describes the research checkout; the portable wrapper
writes a separate freeze for the resolved paths. Verification normalizes only
original author-local `config_path` and `source_file` metadata already removed in the capsule.
Saved-record audits do not recreate hidden tensors. A same-server selected-input
smoke receipt, when present, is separate from the 96 scientific cells.
