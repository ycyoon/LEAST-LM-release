# Verify the WSDM 2027 short paper results

Use the [evidence map](wsdm2027/README.md) to find the records behind each
table. The [data notices](../DATA_NOTICES.md) identify the upstream sources.

## Offline checks

Download the complete repository and run the commands below from its root.
The first two Python commands restore the records and verify the main results.
The remaining commands check supporting analyses and reproduction inputs.

```sh
cd hqq_shared_stopping
python -B restore_records.py
python -I -S -B core_records/verify.py
python -I -S -B weight_records/verify.py
python -I -B record_summaries/reviewer/verify.py
python -I -S -B record_summaries/second_review/verify.py
python -I -S -B record_summaries/third_review/verify.py
python -I -S -B record_summaries/fourth_review/verify.py
python -I -S -B record_summaries/fourth_review/run_cost.py --check-inputs
python -I -S -B reproduction/run.py --check-inputs
```

Keep every numbered part listed in `ARCHIVES.json`. Restoration verifies each
part, assembles the original payloads byte for byte, and verifies every source
file in the current manifest. The checks above use the Python standard library;
optional bootstrap verifiers listed in `REPRODUCIBILITY.md` require NumPy.
Saved-record verification does not launch models or regenerate cache tensors.

The evidence includes all 960 native development pairs, 384 controlled test
pairs and 170 bidirectional interventions, 10,368 ordinary-batch answers,
9,216 weight-study answers, and the original raw compression timings.
The initial precision diagnostic covers all 384 test pairs. Full generation
now covers all 256 arithmetic pairs, plus the earlier 32 QA pairs; the prior
32 arithmetic subset pairs are repeated exactly and counted once. This revision
adds 512 FP32 arithmetic answers, 9,216 test-set natural-rebatch answers across
six shuffle seeds plus source order and length sorting, actual k-specific
reconstruction errors and a controlled tensor padding check. The unsuccessful 6,912-answer
practical comparison and 864-call implementation study remain available.

`reproduction/README.md` supplies executable selected-input causal and precision
comparisons, frozen prompts, exact model revisions and runtime instructions.
The causal launcher was GPU-tested on one documented QA input, including tracing,
own-count replay, cross-count replay and restoration. This same-server smoke
test is excluded from scientific totals and is not independent replication.
Separately licensed/cached model checkpoints and the stated GPU memory are
required. No weights are redistributed.

## Release contents

The [WSDM timing results](wsdm2027/compression_timing/SUMMARY.json) cover
five HQQ variants and 240 synthetic KV tensors. The older measurements in
`record_summaries/fourth_review/` use 96 tensors produced by the models.

For portability, local server paths in the `source_file` fields of
`record_summaries/third_review/REBATCH_DATA.json` and
`record_summaries/fourth_review/COST_CONFIG.json` have been reduced to the
dataset filename. Original collection receipts describe the files as used
during collection. The local manifests and [release checksums](../RELEASE_FILES.sha256)
identify the distributed copies. The prompts, outputs, scores, and timings
are unchanged.

The LaTeX files in this folder belong to the earlier ACL-format draft.
[Earlier studies](../historical/README.md) have their own verification instructions.
