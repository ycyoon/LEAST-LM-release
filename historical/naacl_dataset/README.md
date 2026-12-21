# Evaluation data for KV-cache information-flow audits

Companion data for *When Attention Masks Are Not Enough: Auditing
Information-Flow Security in KV Cache Quantization* (anonymous manuscript, 2026).
The package provides fixed data, tokenized inputs, permission labels, and
reconstruction scripts for the four principal experiments.

## Contents

| Experiment | Data | Counting unit |
|---|---|---|
| KIVI answer quality | `data/qasper_packets.jsonl`, `data/qa_inputs.json` | 64 packets, 192 distinct source/donor papers; two requests per packet per model |
| KIVI cache updates | `data/rolling_inputs.jsonl` | Two QASPER-derived inputs at two lengths: four paired cases, each with 384 forced continuation tokens |
| Response-based secret inference | `data/observer_records.jsonl`, `data/observer_inputs.json` | 96 calibration pairs and 192 test pairs per model; three fixed questions per pair |
| Quanto grouping and updates | `data/quanto_records.jsonl`, `data/quanto_inputs.json` | 24 synthetic records, each with aligned and crossing layouts: 48 paired layouts per model |

The QASPER paper selection, questions, answers, evidence windows, and donor
assignment are specified in `recipes/qasper.json`. They come from the official
QASPER v0.3 **training split**. They were held out from earlier experiments in
this project; they are not an official QASPER test split and are not claimed
absent from model pretraining. The text records also contain a question about
the restricted source, retained from the original selection artifact. The
paper's principal QA experiment uses only `examples.permitted`.

Synthetic record IDs and private codes are generated experimental values, not
credentials belonging to people or services. The observer calibration and test
splits must remain separate. Questions are fixed and do not adapt to responses.
Quanto layouts share base records and have different public padding; they must
not be counted as 48 independent documents or matched QA examples.

`configs/*.json` provide seeds, templates, model identifiers and full checkpoint
revisions, quantization and continuation settings. The corresponding YAML
files are byte-identical copies of the evaluated configurations. Their original
workspace-relative artifact paths are provenance metadata; the reconstruction
entry point below resolves this package's paths instead. No model weights,
tokenizer assets, executable model files, or historical development archives
are bundled.

## Reconstruct and verify

Run from this directory. Python 3.10 or later is sufficient for data checks and
text reconstruction; no GPU or model access is needed for these commands:

```bash
python reconstruct.py verify
python reconstruct.py synthetic
python reconstruct.py qasper
```

The QASPER command downloads the official train/dev archive, verifies its
SHA-256 and the training member's SHA-256, and reconstructs the 64 selected
packets from the frozen recipe. It compares all resulting bytes with the
supplied data. It does not rerun selection against changing project history.
To use an existing download without network access:

```bash
python reconstruct.py qasper --archive /path/to/qasper-train-dev-v0.3.tgz
```

Token reconstruction additionally needs the pinned tokenizer software and
access to the official tokenizer files for the three model revisions. Install
`requirements-tokenizers.txt` in a separate Python 3.10 environment, then run:

```bash
python reconstruct.py tokens --download-tokenizers
```

The flag permits downloading tokenizer files only; gated repositories require
the reader's own authorized access. Omit it to use an existing local cache.
This command reconstructs **all** supplied tokenized inputs on CPU, including
the four rolling cases and both Quanto layouts. The chat-template date is
fixed to `08 Sep 2026`. Reading and validating the supplied integer token arrays
does not require tokenizer access.

`reference_builders.py` contains the input-building definitions from the
evaluated implementation, extracted without changes to their definitions.
Dependency imports are reduced to avoid loading models, and rolling input
configuration is read through a JSON-backed compatibility reader. Their source
file checksums and the mapping of unchanged data/configuration files appear
in `provenance.json`. `SHA256SUMS` checks every distributed file except itself.

## Token and permission schema

`qa_inputs.json`, `observer_inputs.json`, and `quanto_inputs.json` map `qwen`
and `llama3b` to lists of paired requests. Each `plans` list contains the two
restricted-content variants. `input_ids` are token IDs and `token_authorized`
is a Boolean label at each token: true means permitted for the fixed user.
`compact_position_ids` gives model positions. Physical cache positions are the
array indices. `visible_token_indices` and `hidden_token_indices` select the
two permission classes. Every pair has identical permitted token IDs, labels,
lengths, and positions; changes occur only at restricted positions.

QA `public_probe_ids` contains the single public probe token. Observer
`query_index` is zero-based and selects the corresponding fixed question in
`configs/observer.json`. Code digits are space-separated to control token
length. A first digit in 0–4 represents bit 0; 5–9 represents bit 1.

Quanto `offset0` aligns the restricted boundary with a 32-token group;
`offset16` crosses it. Both restricted and total lengths are multiples of 32.
The original compiled Quanto plans are preserved byte for byte. The QA and
observer token arrays were exported for this release using the evaluated
builders and checkpoint revisions; they are not a new model experiment.

Rolling records instead contain two `worlds` with `ids`, `auth`, and
`positions`, plus the 384-token `continuation`. Public filler is inserted after
the first rendered header token. Restricted-position model IDs follow the
original rolling adapter and may differ from the prompt-cache convention.
Use the supplied arrays rather than substituting another position convention.

## Reproduction scope

This package reconstructs the exact evaluation **data and inputs**. The
validation report distinguishes byte equality with original data, comparison
with recorded input hashes, and newly exported token arrays. It does not rerun
model inference or independently replicate the paper's numerical results.
Model weights and complete inference kernels are not part of this dataset
package. The original inference environment used PyTorch 2.7.0, Transformers
4.51.3, Optimum Quanto 0.2.7, and shared H100 PCIe 80GB devices; the manuscript
describes the remaining settings. Reconstructing inputs on another computer
does not imply bitwise-identical GPU outputs or timing.

## Attribution and terms

See `DATA_LICENSE.md` and `CITATION.bib`. QASPER-derived data retain CC BY 4.0
attribution, source links, and a description of the transformations. Original
synthetic data and added permission annotations use CC BY 4.0. The two Python
reconstruction files use the MIT terms in `CODE_LICENSE.txt`. Model access and
use remain subject to the upstream model terms.
