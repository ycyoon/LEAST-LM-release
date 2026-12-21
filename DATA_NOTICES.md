# Benchmark data and third-party notices

The WSDM experiments use selected benchmark examples to compare two batches
containing the same target question. The following notices cover the relevant
materials wherever they occur, including the [reproduction inputs](hqq_shared_stopping/reproduction/inputs.json),
the hardware rerun, the saved records, and the split archives.

## HotpotQA

Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan
Salakhutdinov, and Christopher D. Manning. 2018.
[HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://doi.org/10.18653/v1/D18-1259).

The [HotpotQA project](https://hotpotqa.github.io/) distributes the dataset
and its processed Wikipedia text under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).
We selected questions and distractor contexts, numbered and formatted the
documents as prompts, paired questions with companions, and retained source
identifiers and reference answers. The HotpotQA material and our adaptations
of that material are distributed under the same CC BY-SA 4.0 license.
Retain attribution and the license link, indicate changes, and share
adaptations under the same license. The original contributors do not
endorse these experiments.

The [evaluation script](hqq_shared_stopping/record_summaries/third_review/hotpot_evaluate_v1.py)
comes from the [HotpotQA code repository](https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py).
The [Apache License 2.0](hqq_shared_stopping/record_summaries/third_review/HOTPOTQA_LICENSE.txt)
applies to that code.

## GSM8K

Karl Cobbe et al. 2021.
[Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168).

We selected questions and reference solutions from
[OpenAI's grade-school-math repository](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c),
added answer-format instructions, and paired target questions with companions.
The [scoring source](hqq_shared_stopping/inspection_sources/upstream/gsm8k/dataset.py)
matches the [upstream file](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py).
The [OpenAI MIT license](hqq_shared_stopping/inspection_sources/upstream/gsm8k/OPENAI_LICENSE.txt)
includes the copyright and permission notice for this material.
The [EleutherAI notice](hqq_shared_stopping/inspection_sources/upstream/gsm8k/LICENSE.md)
is preserved separately.

## Other materials

- The [source list and prompt templates](hqq_shared_stopping/inspection_sources/PROMPTS_AND_SCORERS.json) identify the scoring revisions used for IFEval, MuSiQue, SQuAD, and TriviaQA. The [references](hqq_shared_stopping/references.bib) give the corresponding citations.
- The included [HQQ](hqq_shared_stopping/inspection_sources/upstream/hqq/LICENSE) and [torchao](hqq_shared_stopping/inspection_sources/upstream/torchao/LICENSE) code retain their upstream licenses.
- The earlier experiments have separate [QASPER and synthetic data notices](historical/naacl_dataset/DATA_LICENSE.md) and [comparison data notices](historical/qa_baseline_comparison/DATA_LICENSE.md).
- Obtain model weights separately from the model providers under their terms. These notices cover the identified materials and do not grant rights to model weights.
