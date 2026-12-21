# Fresh inference on a selected recorded input

This capsule supplies 384 fixed model/question allocations, model revisions,
explicit-mask controls, scoped native/count-replay adapters and the decision-only
FP32 ablation. It addresses fresh execution separately from the offline record
audits. Model weights and an NVIDIA CUDA runtime must be obtained separately.
No credentials are included. Inputs retain the original prompts, companions,
position/padding construction and output caps; machine paths are removed.

Use Python 3.10 and a new environment. Install PyTorch from its CUDA 12.6 index,
then the requirements. For example:

```sh
python -m pip install torch==2.7.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -I -S -B run.py --check-inputs
```

Obtain the exact model/tokenizer revisions in `models.json` under the model
providers' terms and cache them with Hugging Face. Collection uses
`local_files_only=True`; it will not silently substitute revisions or download
checkpoints. The main dependencies are pinned; the installed environment remains
responsible for resolving transitive packages. Full hardware/runtime details
for the recorded run accompany its records.

Select an available GPU explicitly and an output directory that does not exist:

```sh
python -B run.py --model llama8b --case 0 --gpu GPU-REPLACE-WITH-AVAILABLE-UUID --output /absolute/new-output --mode causal
python -B run.py --model qwen8b --case 0 --gpu GPU-REPLACE-WITH-AVAILABLE-UUID --output /absolute/other-output --mode precision
```

Indices 0--191 follow the input-ID hash order per model, not observed output
changes. The causal mode collects BF16, native HQQ and fixed four updates, then
checks tracing, own-count replay, both cross-count directions and restoration.
A new run can have different change incidence on different hardware: read its
`COMPLETE.json` rather than assuming a successful transfer. Precision mode
compares native stock, instrumented FP16 and FP32 shared means. Neither mode
claims end-to-end speed superiority. At least 33,000 MiB of free device memory
is required; no other process is terminated or reconfigured.

The causal entry point was GPU-tested on a Llama QA input selected by prompt
length, independently of answer changes. BF16/native/fixed-four generation,
tracing, own/cross-count replay and restoration passed, including 64 cache
events in each replay direction. `SMOKE_VALIDATION.json` and
`smoke_records.zip` retain the controls. The answer did not change in this
smoke case; it validates execution and is excluded from research totals.
This is a same-server test, not independent external replication.
