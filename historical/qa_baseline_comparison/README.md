# Independent Per-token comparison

This artifact contains executable inference and independent analysis for the
4-bit QA comparison of permission-partitioned KIVI and native Quanto Per-token
quantization. It includes all fixed group sizes (16, 32, 64), FP32 and shared
KIVI controls, and a Per-token control using the same KIVI codec: 11 methods.
The original 64 inspected triples are development data. Another 64 triples
were selected before inference, excluding previously used papers, questions,
donors, and matching long paragraphs. The two models use both restricted-text
variants of every triple, for 5,632 ordinary responses across both splits.

The new test set is a project-held-out QASPER subset. Its 192 distinct source
and donor papers comprise 81 official train, 20 dev, and 91 test papers. It is
not the official QASPER benchmark. See `PROTOCOL.md`, the recipes, and
`archives.json` for selection rules, exact source URLs, and checksums.

## Install and verify

Use Python 3.10 on Linux. Create a virtual environment and install
`requirements.txt`. Model weights are separately licensed and are not included.
The exact model revisions are in `configs/base.yaml`; inference loads only
locally cached checkpoints. Obtain the checkpoints under their respective
access conditions before running inference. Set `HF_HOME` to the cache location
if necessary. The optional token checks need the tokenizers, not the weights.

Run all commands from this directory:

```bash
python reconstruct.py verify
python reconstruct.py data --download
python reconstruct.py selection --download
python reconstruct.py tokens --download
```

The data command downloads the two official QASPER archives and reproduces both
JSONL files byte-for-byte from their recipes. Existing archives can instead be
placed in `sources/` using the filenames in `archives.json`, or supplied through
`--archive-dir`. Token checks reconstruct the prompts, masks, compact positions,
and counterfactual replacements and compare permitted-view hashes and lengths
with recorded executions. Permission assignments are experimental labels and
do not describe access restrictions on the public QASPER corpus.

The selection command repeats the new-test selection from the complete official
source corpus, fixed eligibility settings, and the published prior-use ledger.
The ledger contains QASPER paper/question IDs and paragraph hashes extracted
from the prior files sealed in the recipe. It does not include new model outputs.
This check reproduces the selection order and all 64 chosen triples; `data`
only reconstructs the already selected triples. The selection command needs
both pinned tokenizers to repeat the length checks, but no model weights.

The 17 cache tests need no model weights. Install `pytest` and run
`python -m pytest -q test_cache.py`. They check token isolation through repeated
native cache flushes, physical packed-storage accounting, all KIVI group choices,
and separation of probe updates from ordinary generation.

## Recalculate the recorded results

```bash
python analyze.py --config configs/analysis.yaml --check-tokens
```

This verifies completion markers and source/output checksums, independently
recomputes every response's F1, checks token IDs against decoded text, and
writes `recorded/analysis/results.json`, `methods.csv`, and quality/storage
plots. Without cached tokenizers, omit `--check-tokens`; text scoring and all
paired statistics still run. Every group-size combination is reported. The
primary comparison was fixed before test inference: Partitioned group 32
minus native Quanto group 64, separately for each model. Intervals use 10,000
paired bootstrap samples of whole triples after averaging the two variants.
They are descriptive intervals, not simultaneous superiority tests or tests
against a predefined noninferiority margin.

## Reproduce inference

```bash
python evaluate.py --config configs/evaluate.yaml --model qwen
python evaluate.py --config configs/evaluate.yaml --model llama3b
```

The portable config defaults to CPU. Both commands run development followed by
test and save new outputs under `reproduced/`. Use `--split test` for test only.
Existing output files are protected against overwriting. To analyze new runs,
pass `configs/evaluate.yaml` to `analyze.py`; for test-only inference also pass
`--splits test`.

For GPU inference, copy `configs/evaluate.yaml`, set `device: cuda`, and choose
an unused output directory. The original execution used H100 GPUs with FP32
eager attention, greedy decoding capped at 32 tokens, and a 30% allocator cap
per process. The runner checks for at least 35% free device memory at load.
Other GPU workloads were present, so wall times do not support throughput
comparisons. CUDA execution uses the public KIVI Triton packer; CPU execution
uses its Torch reference path. Native Quanto may build a CUDA extension and
requires compatible CUDA and C++ build tools (the recorded Qwen execution used
`CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11`). CPU and GPU floating-point execution
need not produce identical output tokens near decision boundaries.

The native Quanto baseline uses axes 0/0 and residual capacity 128. Actual
group membership is checked to stay within tokens. This cache compresses the
whole initial prompt; the residual capacity concerns newly generated tokens,
not an unquantized 128-token prompt tail. Resident KV bytes include packed
storage, scale/shift metadata, residuals, and indices. They exclude model
weights, temporary attention tensors, and diagnostic copies.

## Files and scope

`evaluate.py` retains the evaluated runner's function and class bodies;
dependency imports are redirected to portable copies. `reference.py` collects
unchanged prompt, policy, and scoring definitions. `cache_codec.py` is the
evaluated prefix adapter. The unchanged upstream codec and its MIT license
are in `third_party/`. Paths and output directories in portable configs are
adapted without changing the measured text inputs or quantization settings.
`provenance.json` records original source hashes and these packaging changes.
`recorded/` contains raw response IDs/text, storage measurements, paired cache
and logit audits, and execution/completion manifests.

Qwen test execution is split into predetermined document IDs 0000--0031 on
GPU 0 and 0032--0063 on GPU 7, using identical scientific settings. The split
was chosen to reduce device contention before evaluating the second half.
Its canonical JSONL concatenates the two original byte sequences; the manifest
records both executions and `recorded/shards/` preserves their original files.
Llama test runs on GPU 7. The placement decisions do not use test quality scores.

Per-token quantization is a valid preserving alternative in the tested
configurations. The comparison measures quality/storage tradeoffs under the
specified models, prompt construction, and adapter; it does not establish a
universal advantage for partitioning or a practical secret-recovery attack.
No manuscript PDF or LaTeX source is included. QASPER-derived inputs carry
CC BY 4.0 terms; added code carries MIT terms. See `DATA_LICENSE.md`,
`CODE_LICENSE.txt`, `CITATION.bib`, and the upstream license.
