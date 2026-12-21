# Prospective evidence: portable record verification

From any working directory, with Python 3.10 or later:

```sh
python /path/to/short_paper/core_records/verify.py
```

No GPU, checkpoint, network connection or third-party Python package is needed.
The script prints JSON to standard output and does not modify the records.
Keep this folder beside `inspection_sources/` and `record_summaries/` as supplied.

`records.zip` contains every one of the 384 prospective model–question pairs,
all 5,376 baseline answers (seven methods × two companion conditions), and
all 170 recorded prospective interventions. Each intervention includes native,
trace, own-count replay, opposite-count replay and restored conditions, in both
directions. It includes full output texts and token IDs, call-indexed counts,
raw/reconstructed target cache fingerprints and the original control fields.
No prospective case is selected away, including unchanged native cases.

The 7,674 original condition, plan, count and completion files are copied
byte-for-byte. `MANIFEST.json` records their SHA256 values and the archive hash.
Case directories have anonymous numeric names. `reference.json` retains the
target and companion prompt content, public question identifiers, answer
references and original input hash, while omitting original machine/config
paths. `scores.json` projects the stored score/extraction fields without changing
them. The complete original input and scoring files remain preserved locally;
their hashes bind the exports to that snapshot. Hashes protect consistency,
not the truth of an independently unobserved GPU computation.

The verifier checks original seals and condition hashes, allocation coverage,
initial logits/raw-cache agreement, complete control equality, count use and
schedule coverage, both target cache hashes at every recorded target event,
and full token/text transfer to the recorded EOS or cap. It independently
recalculates all supplied arithmetic scores from output text and references,
using the pinned upstream GSM8K functions and unchanged explicit-number
extractor. QA score labels are included but not rescored. It compares stored
token IDs without independently decoding them with a tokenizer.

Expected central results: 170/384 native text changes, 0/384 for each of the
six controls, 170/170 bidirectional full transfers, 9 final-value changes
among 246 jointly resolved arithmetic pairs, 8 numerical-correctness changes,
and 16 official-pass changes. The verifier prints the full numerical cross-tab.

This is an audit of preserved records, not new model inference, tensor
recomputation, external replication or human assessment. Original source
licenses remain under `inspection_sources/upstream/`; the benchmark identifiers
and references are supplied for evaluating these existing outputs. The package
does not grant rights to model checkpoints or a complete benchmark collection.
