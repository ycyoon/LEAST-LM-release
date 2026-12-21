# Earlier studies: evaluation data and reproduction code

Companion materials for **When Attention Masks Are Not Enough: Auditing
Information-Flow Security in KV Cache Quantization**.

[WSDM 2027 code and records](../README.md) are maintained separately from these earlier studies.

## Download

- [Independent Per-token comparison](data/qa_baseline_comparison.zip): executable inference,
  all recorded responses, selection/reconstruction code, and paired analysis
- [Comparison documentation](qa_baseline_comparison/README.md)
- [Comparison archive SHA-256](data/qa_baseline_comparison.zip.sha256)
- [Evaluation data package](data/naacl_dataset.zip) (3.6 MB compressed)
- [Archive SHA-256](data/naacl_dataset.zip.sha256)
- [Dataset documentation](naacl_dataset/README.md)

The original evaluation-data archive contains inputs, permission labels, fixed
splits, seeds, model identifiers, reconstruction scripts, and checksums. The
reconstruction code, recipes, configuration files, and license notices can also
be browsed in [naacl_dataset](naacl_dataset/). Large uncompressed token arrays
are distributed inside the archive.

## Experiments

| Experiment | Included data |
|---|---|
| Independent Per-token comparison | Original 64 development packets plus 64 new test packets; 11 fixed configurations; both models and restricted-text variants; 5,632 recorded responses |
| Original KIVI answer quality | 64 QASPER packets from 192 distinct source/donor papers; two requests per packet per model |
| KIVI cache updates | Four paired inputs at 4,093 or 8,191 tokens, each with 384 forced continuation tokens |
| Response-based secret inference | 96 calibration pairs and 192 test pairs per model; three fixed questions |
| Quanto grouping and updates | 24 synthetic records with two permission-boundary layouts each; 48 paired layouts per model |

The original QA packets come from the official QASPER training split. The new
test set uses 192 distinct source/donor papers from all three official splits
(81 train, 20 dev, 91 test), excluding prior project uses. It is a project-held-out
subset, not the official QASPER test benchmark. Both recipes are fixed before
their respective model evaluations. Synthetic codes are experimental values.
Model weights are obtained separately under their upstream terms.

## Reproduce the Per-token comparison

The new package includes native Quanto Per-token and permission-partitioned
KIVI at group sizes 16, 32, and 64, same-codec Per-token controls, FP32, and shared
KIVI. All candidates use the same prompts, checkpoints, masks, positions, and
generation settings. Reported storage includes packed tensors, metadata, and
unquantized tails.

From `qa_baseline_comparison/`, install its pinned requirements and run:

```bash
python reconstruct.py verify
python reconstruct.py data --download
python reconstruct.py selection --download
python analyze.py --config configs/analysis.yaml --check-tokens
```

The analysis recomputes F1 from all recorded text and token IDs and reports
every fixed candidate and paired contrast. Repeating inference requires cached
model checkpoints; see the [execution guide](qa_baseline_comparison/README.md).
The supplied [quality/storage plot](qa_baseline_comparison/figures/quality_storage_test.png)
shows the new-test results for both models.
The [validation record](qa_baseline_comparison/validation.json) records the completed checks.

## Reconstruct the data

After downloading this repository or the individual data archive, run from the
repository root:

```bash
python -m zipfile -e data/naacl_dataset.zip .
cd naacl_dataset
python reconstruct.py verify
python reconstruct.py synthetic
python reconstruct.py qasper
```

Python 3.10 or later is sufficient for these checks. The QASPER command retrieves
the official source archive and verifies its checksum before reconstructing the
selected packets. It compares the reconstructed data byte for byte with the
provided inputs. It can also use an existing archive with `--archive PATH`.

To reconstruct all tokenized inputs on CPU, install the tokenizer requirements
in a separate environment and obtain authorized access to the official tokenizer
files where required:

```bash
pip install -r requirements-tokenizers.txt
python reconstruct.py tokens --download-tokenizers
```

Omit `--download-tokenizers` to use an existing local tokenizer cache. The
supplied token arrays and permission labels can be inspected and verified
without model access. See the [dataset guide](naacl_dataset/README.md) for the
schema, exact model revisions, chat-template date, and experimental controls.

## Validation scope

The original text records and rolling/Quanto compiled inputs are preserved
byte for byte. QASPER and synthetic data reconstruction, tokenized-input
reconstruction, and checks against recorded QA permitted-view hashes and
observer prompt lengths passed. The [validation record](naacl_dataset/validation.json)
specifies those checks.

The original `naacl_dataset` package reconstructs inputs and does not contain
the complete original inference harness. The added `qa_baseline_comparison`
package contains runnable follow-up inference, all response and audit records,
and independent scoring. Neither package includes model weights. Same-host
reproduction checks are not external replication, and shared-device wall times
do not support throughput claims. These earlier packages contain code and data only; their manuscript PDFs and
LaTeX sources are not included. The current HQQ source package above has its own
manuscript sources and does not change the scope of these historical packages.

## Attribution and licenses

QASPER-derived data retain **CC BY 4.0** attribution. Original synthetic records
and added permission annotations also use CC BY 4.0. The input reconstruction
code uses **MIT** terms. See the [data notice](naacl_dataset/DATA_LICENSE.md),
[code license](naacl_dataset/CODE_LICENSE.txt), and [citations](naacl_dataset/CITATION.bib).
