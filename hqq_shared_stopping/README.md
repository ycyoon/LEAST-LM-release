# HQQ experiments and verification records

**Other Requests in the Batch Can Change an LLM's Answer: Shared Early Stopping in KV Cache Quantization**

[WSDM 2027 short paper results](wsdm2027/README.md) · [Verification guide](RELEASE_GUIDE.md) · [Data notices](../DATA_NOTICES.md)

This directory contains the experiments used in the WSDM 2027 short paper
and additional analyses from earlier versions of the study. The WSDM evidence
map identifies the comparisons that support the accepted paper.

| Evidence | Files |
| --- | --- |
| WSDM compression times and rerun on another GPU | [Timing measurements](wsdm2027/compression_timing/) and [rerun](wsdm2027/fresh_rerun/) |
| All 384 controlled test pairs, seven methods and 170 bidirectional count interventions | `core_records/` |
| All 960 development pairs' native 2/4-bit outputs | `record_summaries/reviewer/development_native_records.jsonl.gz` |
| All 10,368 ordinary-batch answers and both-layout analyses | `record_summaries/reviewer/`, `record_summaries/second_review/` |
| Raw 36-condition complete-compression and 72-condition optimizer timings | `record_summaries/reviewer/compression_samples.jsonl`, `record_summaries/second_review/optimizer_samples.jsonl` |
| All 9,216 weight-study answers, inputs and 300/500 matrix controls | `weight_records/` |
| All-test initial precision diagnostic and earlier full-generation subset | `record_summaries/second_review/` |
| Full arithmetic FP32 ablation, six-seed test rebatching, k-specific errors and padding controls | `record_summaries/third_review/` |
| Actual initial-KV timing and initially equal-cache cohort audit | `record_summaries/fourth_review/` |
| The unsuccessful practical comparison and implementation timings | `record_summaries/practical_*`, `implementation_*` |
| Executable selected-input inference with frozen prompts and causal/precision controls | `reproduction/` |

## Verify results

From this directory, run the following commands with Python 3.10 or later.

```sh
python -B restore_records.py
python -I -S -B core_records/verify.py
```

These checks use saved outputs and cache hashes. For a new run on a GPU,
follow the [inference guide](reproduction/README.md) and obtain the specified
model checkpoints separately.

## Earlier versions

The ACL-format `main.tex`, appendix and dated ledgers document an earlier
version of the study. To build that version, run `make` with Tectonic 0.17.0
on the search path. See the [archived analyses](ARTIFACT_MAP.md) for the
supporting experiments and the [historical directory](../historical/README.md)
for the separate access-control study.
