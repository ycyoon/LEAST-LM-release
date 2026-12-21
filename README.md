# Other Requests in the Batch Can Change an LLM's Answer: Shared Early Stopping in KV Cache Quantization

**Accepted at [WSDM 2027](https://www.wsdm-conference.org/2027/) (Short Paper)**

[Results by table](hqq_shared_stopping/wsdm2027/README.md) · [Verification guide](hqq_shared_stopping/RELEASE_GUIDE.md) · [GPU reproduction](hqq_shared_stopping/reproduction/README.md) · [Data and licenses](DATA_NOTICES.md)

With greedy decoding, Llama-3.1-8B-Instruct answered the same GSM8K question
with **17** (correct) in one batch and **7** in another. Only the unrelated
question paired with it changed.

We traced this difference to a shared stopping rule in the Half-Quadratic
Quantization (HQQ) backend for the key-value (KV) cache in Hugging Face
Transformers. In the configuration we tested, each request has its own
quantization parameters. HQQ updates them separately but stops all requests
together when the average reconstruction error across the batch stops
decreasing. Changing one question can therefore change how many updates
another question receives, its cache, and ultimately its answer.

## Main results

We ran each question twice with different companions, holding the target's
tokens, positions, attention mask, and padded batch shape fixed. Each model
(Llama-3.1-8B-Instruct and Qwen3-8B) answered 128 GSM8K and 64 HotpotQA
questions using 4-bit HQQ.

| Dataset | Output text changed | Answer correctness changed |
| --- | ---: | ---: |
| GSM8K | 169 / 256 | 8 / 246 |
| HotpotQA | 1 / 128 | 0 / 128 |
| **Total** | **170 / 384** | **8 / 374** |

We compared GSM8K correctness only when we could extract a final number
from both outputs (246 pairs). We scored HotpotQA by exact match.

**In all 170 pairs with different outputs, swapping the update counts
reproduced the other run's complete output in both directions.** We kept
the original companions in place. The target's cache hashes also matched
the other run's at every quantization call.

With 4 or 20 fixed updates, no updates, or a separate stopping decision for
each request, the output changed in **0 of 384 comparisons** per setting.
Other sources of variation, including changes in padding and numerical
execution, can still affect answers in ordinary serving.

## Verify the saved results

Run these commands from a checkout of this repository. They require Python
3.10 or later and use only the standard library. Keep all numbered archive
parts together.

```sh
cd hqq_shared_stopping
python -B restore_records.py
python -I -S -B core_records/verify.py
```

The verifier checks the saved outputs and cache hashes and rescores the
arithmetic answers. Look for `"passed": true`, `"pairs": 384`, and
`"bidirectional_transfers": 170`. This check runs without model weights or a
GPU. For fresh generation, follow the [GPU instructions](hqq_shared_stopping/reproduction/README.md).

## Explore the evidence

- [The WSDM evidence map](hqq_shared_stopping/wsdm2027/README.md) connects each table to its data and verification scripts.
- [Compression timings](hqq_shared_stopping/wsdm2027/compression_timing/) cover five HQQ variants on 240 synthetic KV tensors.
- [The hardware rerun](hqq_shared_stopping/wsdm2027/fresh_rerun/) repeats the opening example outside the 384 main comparisons.
- [Data sources and license notices](DATA_NOTICES.md) identify the benchmarks, scoring code, and changes to the inputs.

The [full inventory](hqq_shared_stopping/README.md) also includes an earlier
manuscript and supporting analyses. The [historical access-control studies](historical/README.md)
are separate from the WSDM results. [Release checksums](RELEASE_FILES.sha256)
cover the files in this checkout.
