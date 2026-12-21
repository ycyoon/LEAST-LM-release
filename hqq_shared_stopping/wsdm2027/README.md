# WSDM 2027 short paper

**Other Requests in the Batch Can Change an LLM's Answer: Shared Early Stopping in KV Cache Quantization**

[Verification guide](../RELEASE_GUIDE.md) · [Data and license notices](../../DATA_NOTICES.md) · [Repository overview](../../README.md)

The table links the results in the accepted paper to the saved experiments.
Paths in the last column start at [hqq_shared_stopping](../).

## Where each result comes from

| Paper location | Statement | Records (paths relative to `hqq_shared_stopping/`) |
|---|---|---|
| Abstract and Sec. 1 | Llama-3.1-8B-Instruct answers GSM8K test:439 with 17 or 7 depending on the companion | `core_records/` (restore with `restore_records.py`), case 0019; companions test:614 and test:324 |
| Table 1 | Output changes in 170/384 comparisons (GSM8K 169/256, HotpotQA 1/128); correctness changes 8/246 GSM8K, 0/128 HotpotQA | `core_records/` + `core_records/verify.py`; GSM8K correctness = extracted final number, HotpotQA = official exact match (`scores.json` in each case) |
| Sec. 5, "Other models, datasets, and bit widths", Table 2 | Table 2 reports IFEval, MuSiQue, SQuAD and TriviaQA across five models (160 comparisons per dataset per bit width). The larger archive covers six datasets (960 comparisons per bit width). | `tables/integrity_models_20260917.tex`, `tables/integrity_datasets_20260917.tex`; outputs in `record_summaries/reviewer/development_native_records.jsonl.gz` (`record_summaries/reviewer/verify.py`). No count swapping was run on this set. |
| Table 3 | Swapping update counts reproduces the other run's output and every target cache hash in 170/170 comparisons, both directions; own counts reproduce own output; fixed 4/20, no updates, per-request stopping, BF16 and Quanto change 0/384 | `core_records/` + `core_records/verify.py` |
| Sec. 5, P2 | Fresh rerun of the opening example on a different GPU and PyTorch version transfers in both directions (256 events each); both outputs reach the 512-token limit | `wsdm2027/fresh_rerun/` |
| Sec. 5, side effects | Unmodified HQQ stops before 20 updates in 59/96 real KV tensors (median 18) | `record_summaries/fourth_review/actual_cost_records.jsonl`, `COST_SUMMARY.json`, `tables/reviewer_actual_cost.tex` |
| Sec. 5, side effects | GSM8K final-number accuracy and HotpotQA F1 differences from unmodified HQQ, per method | `tables/strengthening_number_intervals_20260917.tex`, `tables/strengthening_quality_intervals_20260917.tex`; scores in `core_records/` |
| Sec. 5, side effects | Geometric mean compression times on 240 synthetic KV tensors for five HQQ variants, unmodified 23.2 ms, fixed 20 22.0 ms, fixed 4 9.8 ms, no updates 4.1 ms, per-request 31.6 ms; compressed tensors occupy 28.125% of their original size | `wsdm2027/compression_timing/` |
| Sec. 6, precision | FP32 stopping mean: first-call differences 10,543 → 614 of 26,112; GSM8K output changes 129/256 (169 with FP16); 23 diverge after a later call | `record_summaries/second_review/` (initial calls), `record_summaries/third_review/` (full arithmetic ablation, `verify.py`) |

## Additional WSDM experiments

### `compression_timing/`: 240-condition compression timing

- Grid: batch sizes 2/4/8/16 × lengths 128/512/1024/2048/4096 × BF16/FP16 ×
  two value distributions (`normal`; `heterogeneous`, requests scaled by
  0.125/0.5/2/8 and every 257th entry multiplied by 4) × 3 seeds = 240 tensors;
  8 heads, head dimension 128, 4-bit, groups of 64.
- Methods: unmodified HQQ (`native4`), no updates (`none4`), fixed 4 and fixed 20
  updates, per-request stopping (`request_stop4`). Quanto is not included in this
  timing run.
- Protocol: 2 warm-ups and 9 measured repetitions per tensor and method, method
  order shuffled each repetition, CUDA synchronization around each complete
  compression call. One process per RTX A6000 (four GPUs, one shard each);
  PyTorch 2.7.0+cu126, Transformers 5.17.0, HQQ 0.2.8.post1.
- Files: `wsdm_compression_timing_2026-11-17.yaml` (frozen before running),
  `wsdm_compression_timing_20261117.py`, raw per-repetition times and
  reconstruction error in `CASES_shard0-3.jsonl`, `SUMMARY.json` (geometric means
  of per-tensor medians, ratios and bootstrap intervals).
- `wsdm_native_counts_20261117.py`, `NATIVE_COUNTS.jsonl`,
  `NATIVE_COUNTS_SUMMARY.json`: update counts of unmodified HQQ on the same 240
  tensors (median 12; 151/240 below the limit; not reported in the paper).
- These collection commands require the original research directory layout.
  For the recorded measurements, see the [timing summary](compression_timing/SUMMARY.json)
  and the [raw data](compression_timing/).

```sh
# from a checkout of the original research layout, one process per GPU
python scripts/wsdm_compression_timing_20261117.py --config configs/wsdm_compression_timing_2026-11-17.yaml --shard 0
python scripts/wsdm_compression_timing_20261117.py --config configs/wsdm_compression_timing_2026-11-17.yaml --summarize
```

Timings depend on the GPU and on concurrent load; the recorded files, not a new
run, are the evidence for the numbers in the paper.

### `fresh_rerun/`: opening example on different hardware

- `records/`: complete outputs, count traces, own-count, cross-count and
  restoration runs for GSM8K test:439 with Llama-3.1-8B-Instruct, collected on an
  RTX PRO 6000 Blackwell GPU with PyTorch 2.11.0+cu130 (`ENVIRONMENT.json`).
  `COMPLETE.json` records the validity gates and the bidirectional transfer of
  all 256 target cache events in each direction. Absolute paths in `SOURCE.json` were replaced by
  relative ones; all hashes are unchanged.
- `reproduction/`: the runner used for this rerun, with model revisions, inputs
  and a vendored copy of the pinned HQQ optimizer (see its `README.md`).

This single selected case is not part of the 384 comparisons.
