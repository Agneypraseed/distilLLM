# Distilling small language models for clinical handovers

*Cloud benchmark report for the Offline Clinical Handover Assistant.*

A handover can be valid JSON and still change a consequential fact. If a note says a medication appears on an old list and current use is unclear, a report that marks the medication as current makes a stronger claim than the source. The Offline Clinical Handover Assistant turns English notes from healthcare workers into structured drafts for a receiving clinician. The intended setting includes clinics and mobile teams where connectivity may be intermittent. This experiment tests whether cloud fine-tuning helps small models preserve clinical meaning. [Project use case](../../use-case.md) · [AHRQ TeamSTEPPS on clinical handoffs](https://www.ahrq.gov/teamstepps-program/curriculum/communication/overview/index.html)

Qwen3.5-4B led the 5,000-example comparison. Fine-tuning raised its score from 44.03% to 77.64% on Distil's 300-note benchmark. Two teacher runs averaged 87.93%. Distil's initial scheduler failures delayed the 4B evaluation until a matched retry completed. [Verified metrics](results/results.json) · [Run and failure ledger](evidence-ledger.md)

## What a handover must preserve

The handover contains seven arrays for symptoms, history, observations, medications, allergies, uncertainty, and missing information. A denied symptom retains its negation. A family condition stays attached to the relative. A provisional diagnosis retains its uncertainty. A recorded measurement keeps its units and time when supplied. An explicitly unrecorded measurement stays missing. The distinction between the patient and another experiencer also appears in published work on clinical assertion status. [Study prompt and rubric](../study/job_description.json) · [i2b2/VA clinical assertion study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3168320/)

In the 80-note development set, some generated labels put a pending lab result into both observations and missing information. The revised prompt assigns it to missing information alone. It also distinguishes symptoms that were denied from symptoms that were never checked, and keeps a one-time drug administration distinct from ongoing use. These changes fixed the contract before the model comparison.

## How we construct the benchmark

The benchmark contains 200 notes from ACI-BENCH and 100 generated challenge notes. ACI-BENCH contains scripted and role-played encounters. Its encounter notes were generated and then checked or revised by domain experts. We use those notes as inputs to our note-to-JSON task, with the original split labels and case IDs preserved in the manifest. We selected all 120 encounters in the original test splits, 20 in validation, and 60 in training. All 200 are held out from this study's training. The public release makes prior model exposure possible. [ACI-BENCH paper](https://doi.org/10.1038/s41597-023-02487-3) · [Source selection and license](../study/public-source/README.md)

GLM 5.3 Low Thinking labels the seven-section references through Distil. The fresh challenge notes are designed to cover five semantic distinctions, with 20 selected examples of each. The development, challenge, and training jobs have distinct seed notes. The split checks use case-family identifiers, normalized exact matches, and word-trigram similarity. GLM authors the references and also acts as the teacher and reference-based judge, so its errors can be correlated across these roles. [Distil test-set workflow](https://www.distillabs.ai/docs/build/test-set/) · [Dataset checks](../study/prepare.py)

## Response distillation across five students

GLM generates new note–handover pairs. Distil's validator screens the responses for unsupported claims, misattribution, polarity, medication timing, omitted material findings, and schema errors. Local screening checks the schema and catches some duplicate and incompatible category assignments. We reviewed a 128-row preview before each training-generation phase and selected 2,500 accepted examples from each. The intake batch had a 57-word median, and the longer batch had a 123-word median. The public test notes had a 416-word median and the challenges had a 65-word median. Note length and source therefore differ across the two evaluation slices. The five architectures use the same assembled 5,000-example training set and the same preset of two epochs, per-device batch size four, four gradient-accumulation steps, and learning rate 2e-4. The student learns from the teacher's written answers through supervised fine-tuning. [Training configuration](../study/config.yaml) · [Distil training workflow](https://www.distillabs.ai/docs/build/model-training/)

## How we compare the models

We ran the GLM teacher twice on the frozen benchmark. For each completed student, we compared Distil's reference-based judge score with its own base checkpoint and with the mean of the two teacher runs. Distil exposes the base scores as aggregates. We checked all available teacher and tuned predictions against the frozen inputs, computed scores by note source, and validated the seven-section JSON schema. Scores are conditional on the benchmark's mix of public scripted encounters and synthetic challenge cases.

We locked 40 ACI-BENCH and 20 challenge cases before opening the performance outputs. GPT OSS 120B graded the first teacher repeat and each completed tuned model with model identities hidden. It used the source as evidence and the reference as a comparison aid. It labeled supported and unsupported assertions and categorized critical errors and omissions. The script calculated the totals and required valid structure and zero unsupported assertions or critical omissions for a pass. The candidate ranking uses the critical-error rate, pass rate, and then smaller nominal size. [Blinded audit methods](../study/audit/README.md)

In Together AI's translation study, an early run improved Lao and degraded Thai. Measuring both language slices made the regression visible. We follow that reporting pattern by keeping the ACI-BENCH and challenge results available alongside the aggregate and counting audited errors by clinical distinction. [Together AI's distillation study](https://www.together.ai/blog/distilling-kimi-into-qwen)

## Results and running costs

The GLM teacher scored **87.93%** on average across two Distil evaluations. Each export contained all 300 predictions, and each produced 296 schema-valid handovers. Reference-based scores on the public notes stayed within 0.09 percentage points across repeats. The generated challenge scores varied by 3.05 points. [Evidence ledger](evidence-ledger.md) · [Chart and measurement plan](chart-plan.md)

| Teacher repeat | Overall, 300 notes | ACI-BENCH, 200 | Challenge, 100 | Valid handovers |
| --- | ---: | ---: | ---: | ---: |
| GLM repeat 1 | 88.47% | 86.80% | 91.80% | 296/300 |
| GLM repeat 2 | 87.39% | 86.72% | 88.75% | 296/300 |

| Student | Base | Fine-tuned | Gain in points | Tuned minus teacher in points | Valid handovers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 44.03% | 77.64% | +33.61 | −10.29 | 296/300 |
| Qwen3.5-2B | 11.53% | 59.54% | +48.01 | −28.39 | 282/300 |
| Qwen3.5-0.8B | 2.20% | 50.97% | +48.77 | −36.96 | 277/300 |
| Qwen3-0.6B | 11.20% | 49.22% | +38.02 | −38.71 | 290/300 |

![Base and tuned scores for four Qwen students with the GLM mean](results/base-to-tuned.svg)

*The paired chart shows the four completed Qwen students at 5,000 rows. The dashed line is the GLM mean and shading shows its two-run spread. Base scores come from Distil's aggregate exports.*

All four tuned Qwen models scored above 83% on the shorter challenge notes. Their scores on the longer ACI-BENCH notes ranged from 32.20% to 70.00%. Both source and note length differ across the two groups. The split results motivate measuring length effects on matched examples before attributing the gap to context length. [Verified metrics and prediction coverage](results/results.json)

| Tuned student | ACI-BENCH, 200 | Challenge, 100 |
| --- | ---: | ---: |
| Qwen3.5-4B | 70.00% | 92.93% |
| Qwen3.5-2B | 46.43% | 85.77% |
| Qwen3.5-0.8B | 34.28% | 84.35% |
| Qwen3-0.6B | 32.20% | 83.25% |

![Teacher and tuned Qwen score bars by evaluation source](results/source-slices.svg)

*The source bars compare the mean of the two GLM teacher evaluations with each tuned student. ACI-BENCH spans longer scripted encounters. The challenge notes target five individual clinical distinctions.*

A paired bootstrap resampled the 300 notes within source while holding both teacher runs and the tuned checkpoint fixed. For Qwen3.5-2B, the 95% conditional interval for its gap to the teacher was −32.15 to −24.71 percentage points. The interval describes variation across the frozen notes given the observed scores and one trained checkpoint. [Score and interval data](results/results.json)

### Supervised fine-tuning loss

![Logged training loss by epoch for the four completed Qwen students](results/training-loss.svg)

*Distil logged 89 training-loss points per student. The panels show the full traces and a magnified view from epoch 0.25. The separate run averages and worker-log fingerprints are available with the plotted values. The held-out scores above measure handover quality.* [Loss measurements](results/training-loss.json) · [Reproduction script](../study/training_loss.py)

### What the blind audit found

The audit yielded 284 usable verdicts across 300 requested predictions, including the 4B retry. The numbers below use notes for critical error and source-grounded pass, candidate assertions for correctness and unsupported assertions, and the judge's critical source facts for omissions. The evaluator identified different numbers of critical facts across ratings for all 60 notes. A fixed, independently annotated inventory would support a matched omission-rate comparison. [Audit counts and denominators](results/audit-results.json)

| Model | Scored notes | Critical error | Source-grounded pass | Correct assertions | Unsupported assertions | Critical omissions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM, first repeat | 59/60 | 43/59 | 16/59 | 1,008/1,061 | 53/1,061 | 78/909 |
| Qwen3.5-4B | 45/60 | 29/45 | 15/45 | 566/589 | 23/589 | 62/645 |
| Qwen3.5-2B | 60/60 | 47/60 | 12/60 | 847/929 | 82/929 | 211/984 |
| Qwen3.5-0.8B | 60/60 | 48/60 | 12/60 | 680/791 | 111/791 | 328/972 |
| Qwen3-0.6B | 60/60 | 49/60 | 10/60 | 730/866 | 136/866 | 314/965 |

![Counts of audited notes with critical errors by distinction and model](results/critical-errors.svg)

*Each cell counts notes with at least one error of that type. A note can contribute to more than one column. Row labels give the number of usable judgments, and 4B coverage was lower on ACI-BENCH than on challenge notes.*

Qwen3.5-4B and Qwen3.5-2B advanced under the audit ranking. Even if all 15 missing 4B judgments had critical errors, the count would be 44/60, below 2B's 47/60. The smaller Qwen students had 48/60 and 49/60. In one audited foot-ulcer encounter, the source and teacher both recorded a clear bilateral lung exam. Qwen3.5-2B omitted it and labeled the blood-pressure reading as fasting, a qualifier absent from the note. The omission of a recorded observation occurred on three distinct ACI-BENCH cases the teacher passed. The other examples involved reported home blood-pressure readings and a documented normal motor exam. [Blinded audit results](results/audit-results.json) · [ACI-BENCH provenance](../study/public-source/README.md)

### Costs and scheduler recovery

The initial five training quotes totaled $3.55. Submitted quotes for the first wave totaled $53.55, including data preparation, the two replacement jobs, and the audit. The observed prepaid balance moved from $199.58 to $197.91, a net $1.67 draw. Credits applied after the failed attempts. Both replacement jobs reported a managed SkyPilot configuration error. One 4B replacement finished supervised fine-tuning and evaluated the base, with its final evaluation export unavailable. A later 4B retry completed training, evaluation, and export with the same dataset and configuration. The scaling wave used Qwen models only. [Cost and failure records](evidence-ledger.md)

## What remains for deployment

The scores describe the benchmark and automated audit. Human agreement on critical facts and a prospective clinical workflow evaluation are separate evidence needed before patient-facing use. A later benchmark will export the selected checkpoint and measure quality after quantization, cold and warm latency, peak memory, and artifact size on the intended Ryzen 5 5500U laptop with 16 GB RAM. [Offline deployment procedure](../../hackathon.md#run-it-on-the-laptop-fast) · [DECIDE-AI reporting guideline](https://pmc.ncbi.nlm.nih.gov/articles/PMC9116198/)
