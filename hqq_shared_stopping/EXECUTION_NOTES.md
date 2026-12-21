# Execution and audit details

These operational details supplement the paper's experimental methods. They
are kept outside the rendered manuscript; removing their narrative from the
paper does not alter any experiment, result, failure record, or protocol.
See `REPRODUCIBILITY.md` for executable verification commands and
`ARTIFACT_MAP.md` for the available files and author-local records.

## Cache collection and tensor timing

Incomplete cache test-set execution attempts were retried on the same assigned
pairs. All 384 prespecified pairs are included, none were substituted, and
completed pairs are counted once.

The fixed-20 tensor-timing helper omits unused group-best diagnostic
initialization from the quality wrapper. Four CPU and four GPU controls
verified packet and reconstruction parity. They do not establish equal
wrapper latency; the paper retains this timing-scope distinction.

## Implementation timing

GPU contention was checked at admission, per call, and by two-second polling.
No other GPU compute process was observed; the CPU/server remained shared.
These are sampled observations, not a guarantee of continuous GPU isolation.
The environment and all 864 call positions are supplied in
`record_summaries/IMPLEMENTATION_ENVIRONMENT.json` and
`record_summaries/implementation_order.csv`. Compiler settings were selected from development timing
measurements rather than answer quality. The prespecified 5% reduction target
against the compiler control was not met: the observed reduction was 2.27%.
This ancillary implementation experiment is now outside the rendered paper;
its failure and slower-than-BF16 results remain in the archived records.

## Weight pilot and source audit

Six relevant original function/class syntax trees matched between the
inspected TorchAO revision and version 0.13. This comparison concerns the
HQQ numerical quantizer, not equivalence of complete TorchAO runtimes.

The pilot's operational expansion criterion required four resolved
correctness changes per 24 arithmetic pairs. Neither model met it: Llama
had one and Qwen zero, with 23 resolved pairs each. This was an operational
threshold, not a significance test. The later three-model evaluation used a
separately prespecified design and does not retrospectively satisfy the
pilot's failed criterion. Pilot outcomes are archived; the rendered paper
reports the larger three-model evaluation instead.

The local pilot audit re-decoded 768 outputs and matched 476 original matrices
to pinned checkpoints. Score rechecks after metadata normalization found no
differences. These checks concern stored records and checkpoint identity.

## Weight collection continuity

The three-model evaluation preserved batch size, precision, and length limits
after admission checks and measured longest-input preflights. A Qwen
interruption left 66 calls incomplete. The original 702 calls were preserved;
only the missing suffix was collected after matching original and compressed
weight hashes, runtime metadata, and a repeated four-answer continuity control.
That control is excluded from the 9,216 study answers. The original worker's
exit status is unknown; the recovery worker completed successfully.
`REPRODUCIBILITY.md` also documents the earlier failed recovery check.

The local audit re-scored QA, re-decoded all 9,216 outputs, and matched 700
original matrices to pinned checkpoints. The portable package checks hashes,
coverage, arithmetic scores, statistics, and recorded matrix controls; it
supplies QA scores without re-scoring them. Neither audit regenerates model
outputs or executes an int4 deployment.

## Artifact distribution and exploratory analysis

The source archive contains the weight records and task-difference analysis.
Repository download/assembly instructions remain in `REPRODUCIBILITY.md`.

Task-difference analysis was conducted after the main outcomes were observed.
It changed no questions, generated answers, scorers, or experimental endpoints.
The paper describes it as exploratory and post hoc, and does not attribute
the task difference causally to generation length.

The research repository preserves the exact before/after manuscript changes
and the baseline archive under
`provenance/manuscript_development_note_cleanup_2026-09-23/`.
