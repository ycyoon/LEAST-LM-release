# Fresh weight-compression records

Run `python -I -S -B verify.py` from this directory, or supply its absolute path.
The verifier uses only the standard library and the sibling `core_records`
scorer entry point plus the pinned scorer copies in `inspection_sources`.

All planned responses, token IDs, score labels, tokenized inputs and batch
plans are included. The verifier checks their hashes, complete coverage,
padded input hashes, token/EOS lengths, numerical rescoring and method
summaries. QA scores are retained rather than rescored by this portable entry
point. The separate original-checkpoint audit checked decoding and canonical
BF16 original weight hashes; its receipt is included.

Counts, individual scores and hashes are compared exactly. Aggregate QA means
allow an absolute tolerance of 1e-12 for Python-version summation differences.
With NumPy installed, run `python -I -B verify_statistics.py` to also recompute
all model-specific B4-cluster bootstrap intervals from the supplied records.
Zero-event bootstrap intervals are not population upper bounds; unresolved
arithmetic correctness remains unknown.

Quantization manifests are byte-exact worker records. The verifier checks
non-QKV equality, changed reconstructed-weight hashes and the recorded
fixed-partition/count-intervention checks. It does not rerun the quantizer,
regenerate weights or establish external replication. Full weight matrices,
licensed checkpoints and an int4 deployment runtime are not included.

Question/source identifiers and normalization hashes support the fixed cohort.
Questions are shared across models. The prior-exposure audit is author-local;
no document-disjointness or pretraining-independence claim is made.

`EXECUTION_SETTINGS.json` supplies the actual runtime, selection/statistics
seeds, method order and grouping details. `RECOVERY_CONTROL.json` preserves
the exact repeated four-answer Qwen control before collecting the final 66
missing calls. Run `python -I -S -B verify_recovery.py` to check it against the
supplied original record. This control is excluded from the 9,216 answers.
Original Qwen worker exit status is unknown; its 702-call prefix is preserved.
These new records are supplied in SOURCE.zip; external mirror updates are
not implied.
