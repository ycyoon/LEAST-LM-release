# Included recorded-result extracts

These files expose existing results; no new generation or timing was performed.
METHODS_LEDGER.json and VERIFIABILITY_LEDGER.json link the exports to their
original sources. The original statistical analysis is now recalculated from
included paired deltas, without changing its hypotheses or settings.

- `practical_contrasts.json`: all 40 fixed-budget contrasts, one primary and
  39 descriptive secondary comparisons. Stored intervals/p-values are retained.
- `implementation_calls.csv`: all 864 calls, including warmups. To reconstruct
  the six-method implementation table, retain measured=True, group by plan_id/method/mode and take the
  median of the two seconds values. For each plan and mode divide by uniform4's
  median, then take exp(mean(log(ratio))) over all 24 plans. Keep natural and
  replay separate. Candidate comparisons against another method use that
  method's per-plan median as denominator. Do not average percentages or pool
  warmups into measurements. Method IDs: full=BF16, uniform4=Basic fixed 4,
  matched4=Quantizer-only, torch_read4=Eager read/update,
  compiled_read4=Compiled read/update, fused_read4=Fused read/update.
- `implementation_plans.csv`: model/task/question IDs, padded width and cap;
  24 plans use 48 distinct questions, reused by two models.
- `prospective_coverage.csv`: all 384 model–question pairs and original companion
  IDs, with full input-record hashes. No prespecified pair was dropped or replaced.

- `practical_pairs.json`, `STATISTICS.json`, `verify_statistics.py`: all 7,680
  question-level paired deltas underlying the 40 contrasts, exact resampling
  settings and a portable NumPy verifier. The exporter checks every delta
  against the original stored per-answer scores before copying it. Raw practical
  study answer records remain local; these are paired endpoint data.
- `IMPLEMENTATION_ENVIRONMENT.json`, `implementation_order.csv`: historical
  single-device configuration, runtime evidence, contention observations and
  the complete execution order, reconstructed from all 864 calls.
- `REQUEST_LOCAL_MAPPING.json`: correspondence between quality, whole
  compression and optimizer-only methods.

Run `python -B record_summaries/verify_statistics.py` from the extracted source
root (or use its absolute path). NumPy 2.1.3 reproduces all stored estimates and
intervals and p=0.05867941320586794. The RNG stream advances through the same
40 comparisons as the original analyzer; running only the primary contrast
with a fresh RNG is not the original Monte Carlo sequence. The primary test
has 64 batch clusters, 5,867 extreme random sign assignments out of 100,000,
and p=(5867+1)/(100000+1). Ties include a 1e-15 floating tolerance.

Full prospective responses, cache fingerprints and replay records are supplied
separately in `../core_records/`, with a standard-library verifier. Original
implementation telemetry is summarized here; raw telemetry remains local.
None of these files performs independent GPU regeneration.
