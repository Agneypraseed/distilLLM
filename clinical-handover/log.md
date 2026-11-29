# Initial 12-note handover trial

The [main research report](research-writeup/article.md) covers the subsequent model comparisons and expanded training data.

- Backend is Distil CLI 0.43.0 on Ubuntu WSL. Teacher is GLM 5.3 Low Thinking. Base student is Qwen3.5-2B.
- The trial had a **$15 total cap**. Submitted quotes totaled $2.55. The displayed Distil credit balance fell from $200.00 to $199.58.
- The [use case](../use-case.md) defines the task. The [pilot cases](case-sources.md) cover explicit semantic distinctions and include examples adapted from published reports.
- Training and evaluation run on Distil Labs. Compare its paired teacher runs with the Distil base and tuned student on the same 12 test cases. The test includes eight authored checks and four published cases. Revisit offline deployment after reviewing the cloud results.
- Record valid JSON, source fact retention, unsupported or altered statements, and the model's behavior on the semantic checks. The primary cloud metric is the reference-based judge.
- The previous diagnostic pilot was superseded before any Distil upload or billing.

## Lineage

| Entity | ID | Parent | Cost | Status |
| --- | --- | --- | --- | --- |
| Handover trial dataset | c1b68a1a-4583-4eea-8b2b-5ee1e2db6d86 | None | $0.00 | Uploaded |
| Teacher evaluation 1 | 42d2292b-2742-480c-babb-bd7e91525771 | Handover trial dataset | $0.05 | 94.17% reference-based judge |
| Teacher evaluation 2 | 7bb2ffca-a27d-4420-9f70-c4fe2c52b689 | Handover trial dataset | $0.05 | 94.17% reference-based judge |
| Synthetic data check | 76a1be8a-ca79-44c8-a1ae-950144d59f6d | Handover trial dataset | $0.16 | 138 total train rows, 135 generated, 138 schema-valid |
| Full synthetic training set | 2259066d-ddbf-41fd-aa2f-397297ad1e47 | Handover trial dataset | $1.87 | 1,537 train rows with 1,534 generated |
| Filtered training dataset | c1026ae0-b787-40cf-aa06-1a4a4cd190fb | Full synthetic training set, local filter and fresh upload | $0.00 | 1,535 schema-valid train rows, 12 identical test notes |
| Qwen3.5-2B SFT | 29da7b39-14a6-44f1-9adc-ca67bcd1b355 | Filtered training dataset | $0.42 | JOB_SUCCESS |

## Training ledger

| Model | Training rows | Test rows | Base score | Tuned score | Status |
| --- | ---: | ---: | --- | --- | --- |
| Qwen3.5-2B | 1,535 | 12 | 46.25% | 93.83% | Completed on Distil Labs |

## Cloud evaluation

The tuned student gained **47.58 percentage points** over the base model and scored **0.33 points below the teacher** on the reference-based judge. Both teacher runs scored 94.17%. The judge gives partial credit for preserving facts with the correct clinical context. The tuned student earned full credit on 8 of 12 reports, and all 12 matched the required JSON schema.

| Held-out subset | Notes | Tuned mean |
| --- | ---: | ---: |
| Authored semantic checks | 8 | 95.88% |
| Paraphrased published cases | 4 | 89.75% |

The most consequential error was labeling a medication as current when the input said current use was unclear. The model also omitted an exam finding on one published note and CT findings on another. One report misspelled a past condition. On this pilot, the model preserved the report structure more consistently than it preserved every source fact. The 12-note sample supports a pilot finding. Clinical review and offline evaluation of the trained artifact are pending.

- [Completed model on Distil Labs](https://app.distillabs.ai/slms/29da7b39-14a6-44f1-9adc-ca67bcd1b355)
- [Training dataset on Distil Labs](https://app.distillabs.ai/datasets/c1026ae0-b787-40cf-aa06-1a4a4cd190fb)

## Log

- 2026-11-28. User defined the Offline Clinical Handover Assistant as the project and fixed a $15 trial budget in the preceding turn.
- Prepared a seven-section JSON output and twelve held-out notes with 53 reference facts. The schema was validated locally.
- The user explicitly approved upload to Distil Labs and requested one trained model and its accuracy. Target Qwen3.5-2B because that is the CPU benchmark candidate. The 1,500-row generation quote is $1.87, with the training quote pending the expanded dataset.
- Unmodified laptop baseline produced 5 schema-valid outputs in 12 attempts and matched 4 of 53 reference facts under literal field matching. Median local latency was 15.50 seconds. The Distil evaluation uses a reference-based judge that accepts equivalent wording, so compare cloud base and cloud tuned scores on that metric.
- Both teacher runs returned the same reference-based score. The lowest-scoring example in both concerned conflicting reports of vomiting. The model repeated both accounts in symptoms as well as uncertainty.
- Read eight generation-check rows. All 138 rows passed structural validation. The sample covered the requested distinctions, with occasional differences in how details were assigned to fields. The twelve held-out inputs and reference handovers were unchanged. The hackathon guide substitutes direct review for blind smoke review.
- Dropped generated training rows 276 and 1325 for malformed allergy fields. Kept every other training row and the full test split. The settings follow the hackathon presets for JSON, with a batch size of 4, gradient accumulation of 4, and 2 epochs. The guide skips the GPU memory smoke for this setup.
- Distil reported success. Verified that the downloaded per-note predictions correspond to all 12 original test inputs and reference handovers. The mean per-note judge score matches the saved aggregate score.
