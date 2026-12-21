# Saved-record analyses for reviewer questions

Run `python -I -B verify.py` from this directory. No GPU, network, model weights,
or third-party packages are needed. This checks records, not new inference.

- `development_native_records.jsonl.gz`: all 960 original development pairs,
  with native two- and four-bit target texts, token IDs and original scores.
  Exported targets were checked against all sealed original collection shards.
  Other development methods are outside this extract.
- `rebatch_records.jsonl.gz`: all 10,368 answers for nine methods and three
  ordinary batch layouts. Questions are reused and clustered; summaries are
  descriptive, without an independent-pair McNemar test.
- `compression_samples.jsonl`: byte-exact 36-condition timing records, including
  nine repetitions, tensor errors and payload bytes for eight methods.
- `CORRECTNESS_CASES.json`: every confirmed numerical correctness flip, full
  original answers, references and frozen-extractor anchors. No human scoring.
- `TRACE_SUMMARY.json`, `JOINT_COUNTS_BY_LAYER.json`: initial-call count analysis
  of 170 text-changing pairs only. The original errors remain in core_records.
- `UNRESOLVED_TYPES.json`, `UNRESOLVED_EXAMPLES.json`: automatic syntax categories
  and examples, not new semantic judgments or modified extraction.
- `QA_EQUALITY.json`: text, token and score comparisons explaining equal QA F1.

The manifest hashes data. `verify.py` recomputes the additions from packaged
outputs and the preexisting core/weight archives. The original reference-blind
extractor and original score values remain unchanged.
