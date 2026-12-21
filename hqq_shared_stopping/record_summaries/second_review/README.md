# Second-review evidence

The precision diagnostic covers all 384 original test inputs at initial
compression, plus 64 prespecified model/question pairs for full generation
(32 questions shared across two models). FP16 local updates are unchanged;
only the shared stopping mean is computed in FP32. Initial traces contain
20 steps regardless of the rule’s chosen endpoint. Generated records retain
all 256 scientific answers and eight extra preflight control answers.

The preserved 24-pair shared-device prefix is provided only to verify exact
continuity with the complete collection. It is excluded from research counts.
Original initial cache fingerprints and all 128 native subset answers match
the original core archive. JSON norms were measured from fresh reconstructed
BF16 caches using FP32 differences/norms; the offline verifier checks recorded
values and consistency bounds, not a fresh hidden-state computation.

`REBATCH_TASKS.json` describes every method, task and both layouts from the
existing 10,368 outputs, including official-judgment changes, first differing
token positions and reference-blind final-number checks for GSM8K. It adds no
new shuffle seeds. `optimizer_samples.jsonl` contains the original 72-condition
optimizer-only timings, distinct from full-compression cost.

Run `python -I -S -B record_summaries/second_review/verify.py` from the source
root. The standard-library verifier reads the included compressed records,
checks the manifest, recomputes the reported counts and norm summaries,
verifies the GPU launcher’s saved controls, and compares the native diagnostic
against the immutable original records. No human grading, new statistical
significance claim or deployment-speed claim is added.
