# Data attribution and license

QASPER is distributed under Creative Commons Attribution 4.0 International
(CC BY 4.0), as stated in its [official dataset card](https://huggingface.co/datasets/allenai/qasper).
The [license terms](https://creativecommons.org/licenses/by/4.0/) and
[full legal text](https://creativecommons.org/licenses/by/4.0/legalcode.en)
apply to the QASPER-derived portions of this package.

Credit: Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, and
Matt Gardner. 2021. *A Dataset of Information-Seeking Questions and Answers
Anchored in Research Papers*. NAACL-HLT, pp. 4599–4610.
https://doi.org/10.18653/v1/2021.naacl-main.365

Source archive: https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz

Changes: selection of 192 distinct training-split papers into 64 triples;
selection of evidence windows and short extractive answers; permission
annotation; assembly into paired requests; donor-text substitution; prompt
formatting, tokenization, and public filler for rolling-cache inputs.
Original paper titles appear in the excerpt labels. Paper IDs and question IDs
are retained in the selection recipe. Paper IDs identify arXiv records at
`https://arxiv.org/abs/<paper_id>`. Original authors and dataset creators do not
endorse this evaluation.

The original synthetic records and added permission annotations are licensed
under CC BY 4.0 by the authors of *When Attention Masks Are Not Enough:
Auditing Information-Flow Security in KV Cache Quantization* (anonymous
manuscript, 2026). Attribute that manuscript for the synthetic records and
evaluation construction, and Dasigi et al. (2021) for QASPER-derived content.
When modifying or redistributing these data, preserve attribution and the
license link and describe your modifications. This notice does not relicense
third-party model weights or software. No model weights are distributed here.
