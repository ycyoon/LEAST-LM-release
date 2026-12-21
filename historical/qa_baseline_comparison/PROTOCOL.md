# Frozen quality/storage comparison

Prepared on 2026-09-10 before either new full development sweep or new-test inference.

## Inputs and selection history

Development: the original 64 QASPER triples, already inspected. Integration
checks use their first cases and are never counted as a new holdout.

Test: 64 new triples with 192 distinct papers. First, train/dev alone yielded
only 25 admissible triples under complete prior-use exclusions. Before any
test inference, the selection pool was expanded to all three official QASPER
splits. The resulting selection contains 81 train, 20 dev, and 91 test papers,
including donors. It is a project-held-out subset, not the official QASPER
test benchmark. No criterion was relaxed to obtain 64 triples.

All previous document/question/donor uses and matching long paragraphs are
excluded. Permission is assigned by a paper-ID hash before answer eligibility.
The recipe, source archives, input hashes, and exclusion diagnostic are stored
in `artifacts/qa_baseline_holdout_2026-09-10/` and the source configuration.
The selected test inputs are frozen before model inference. Model pretraining
overlap is unknown. The original 64 development cases remain separate.

## Candidate settings and endpoints

The candidate grid is fixed from the prior diagnostic and public implementation
settings: group sizes 16, 32, and 64, all at 4 bits. Evaluate each size with
permission-partitioned KIVI, same-codec per-token KIVI, and native per-token
Quanto. Include closed FP32 and shared KIVI group 32 controls: 11 configurations.
Both checkpoints, templates, compact positions, labels, masks, counterfactual
replacements, FP32 eager computation, and 32-token greedy limit match across
methods. Both restricted worlds are evaluated for every triple.

Native Quanto uses axes 0/0 and residual capacity 128. Group membership is
verified explicitly. This native cache initially quantizes the entire prompt;
capacity 128 governs accumulated generated tokens and does not mean a 128-token
FP32 prompt tail. All three group sizes are included regardless of results.

Primary descriptive comparison: Partitioned KIVI group 32 minus native Quanto
group 64, evaluated separately for Qwen and Llama. The latter is the group size
in the published Hugging Face 4-bit comparison; group 32 is retained as a
controlled arithmetic comparison. This choice is fixed before test inference.
Report all other partitioned/Quanto group-size combinations and all raw means.
No test-set winner is selected for the primary comparison.

Primary quality metric: independently recomputed normalized token F1, averaging
the two worlds within each triple. Resample 64 whole triples with 10,000 draws
and seed 340913, paired across all methods. Report descriptive 95% percentile
intervals. No noninferiority margin or familywise superiority claim is made.
Secondary diagnostics are answer containment, normalized answer-token recall,
response length, and token repetition. These do not replace the primary metric.

Storage: initial resident KV bytes and maximum resident KV bytes during each
ordinary generation, including physical packed data, scales, shifts, tails,
and permission indices. Resident storage is not peak process allocation.
Plot every fixed candidate's mean F1 versus initial storage; identify observed
tradeoffs without treating equal bit width as equal memory.

Security: record maximum absolute paired differences in permitted KV before
compression, permitted KV after compression, logits after the same public
token, and permitted/generated KV after that update. Greedy token equality is
reported separately. A probe runs on an isolated cache fork and cannot alter
the ordinary generation cache. Initial permitted KV/logits must agree before
the quantization comparison is interpreted.

## Execution and reporting rules

Run all candidates on both development and test, with no changes to settings
between splits. A full development sweep documents the candidate grid; it is
not used to conceal unfavorable test settings. Keep all outcomes and attempts.
Any failed or missing record prevents a complete-result claim.

Use one GPU process per model with a per-process allocator cap of 30% of device
memory and a pre-launch free-memory check. Other GPU workloads may be present;
no throughput or timing advantage is inferred from these runs. Report actual
versions and hardware in manifests. Seventeen CPU tests and six GPU
Torch/Triton reconstruction checks cover grouping, storage, and fork isolation.
Both models pass the full paired-logit procedure on the first development case.

The interpretation may favor either method. A useful partitioning result must
be stated at the measured quality/storage point and limited to the tested
models/settings. If a per-token setting offers a better tradeoff, report it as
a valid deployment choice. The security finding remains distinct from this
quality comparison.

Sources: [QASPER official dataset loader and archive links](https://huggingface.co/datasets/allenai/qasper/blob/main/qasper.py),
[Hugging Face quantized-cache comparison](https://huggingface.co/blog/kv-cache-quantization).
