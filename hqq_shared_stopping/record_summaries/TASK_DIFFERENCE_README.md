## Exploratory task-difference analysis

`TASK_DIFFERENCE.json` reports native output lengths and first token differences
for the new-question cache study and fresh weight study, separately by model
and task. Recompute from the included record archives using:

```sh
python -I -S -B record_summaries/analyze_task_difference.py
```

Run from the extracted source directory. Python's standard library is sufficient.
The script checks every consumed record hash and archive hash. Length includes
EOS; prefixes at 10, 32 and 64 preserve original early EOS. These are stored
prefix comparisons, not fresh generation with a changed cap. The analysis was
added after inspecting the main results; it does not isolate the causal effect
of task or length, rescore answers, or modify prior statistical endpoints.
