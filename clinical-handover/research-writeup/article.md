# Distilling small language models for clinical handovers

*Cloud benchmark report for the Offline Clinical Handover Assistant.*

A handover can be valid JSON and still change a consequential fact. If a note says a medication appears on an old list and current use is unclear, a report that marks the medication as current makes a stronger claim than the source. The Offline Clinical Handover Assistant turns English notes from healthcare workers into structured drafts for a receiving clinician. The intended setting includes clinics and mobile teams where connectivity may be intermittent. This experiment tests whether cloud fine-tuning helps small models preserve clinical meaning. [Project use case](../../use-case.md) · [AHRQ TeamSTEPPS on clinical handoffs](https://www.ahrq.gov/teamstepps-program/curriculum/communication/overview/index.html)

Adding 8,319 teacher-labeled notes from four published sources raised Qwen3.5-4B's reference score from **76.69% to 84.84%** on 585 held-out notes. The GLM 5.3 teacher averaged **85.03%**. Another 1,524 teacher-generated pairs brought the total training set to **19,843** and the score to **84.59%**. The paired interval for that final change spanned both improvement and regression. All three students used the same Qwen architecture, prompt and test set. [Verified final study](results/expanded-study.json) · [Data composition](results/expanded-training-data.svg)

The source-first audit gives a more demanding picture. Kimi found at least one critical error in **38 of 60** handovers for each of the two larger students. Each produced **22 of 60** fully source-grounded passes. The public notes improved both reference agreement and the audit result over the original training set. The extra synthetic batch left the audit totals unchanged. [Independent audit](results/expanded-independent-audit.json)

## What a handover must preserve

The handover contains seven arrays for symptoms, history, observations, medications, allergies, uncertainty, and missing information. A denied symptom retains its negation. A family condition stays attached to the relative. A provisional diagnosis retains its uncertainty. A recorded measurement keeps its units and time when supplied. An explicitly unrecorded measurement stays missing. The distinction between the patient and another experiencer also appears in published work on clinical assertion status. [Study prompt and rubric](../study/job_description.json) · [i2b2/VA clinical assertion study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3168320/)

In the 80-note development set, some generated labels put a pending lab result into both observations and missing information. The revised prompt assigns it to missing information alone. It also distinguishes symptoms that were denied from symptoms that were never checked, and keeps a one-time drug administration distinct from ongoing use. These changes fixed the contract before the model comparison.

## The original 300-note benchmark

The benchmark contains 200 notes from ACI-BENCH and 100 generated challenge notes. ACI-BENCH contains scripted and role-played encounters. Its encounter notes were generated and then checked or revised by domain experts. We use those notes as inputs to our note-to-JSON task, with the original split labels and case IDs preserved in the manifest. We selected all 120 encounters in the original test splits, 20 in validation, and 60 in training. All 200 are held out from this study's training. The public release makes prior model exposure possible. [ACI-BENCH paper](https://doi.org/10.1038/s41597-023-02487-3) · [Source selection and license](../study/public-source/README.md)

GLM 5.3 Low Thinking labels the seven-section references through Distil. The fresh challenge notes are designed to cover five semantic distinctions, with 20 selected examples of each. The development, challenge, and training jobs have distinct seed notes. The split checks use case-family identifiers, normalized exact matches, and word-trigram similarity. GLM authors the references and also acts as the teacher and reference-based judge, so its errors can be correlated across these roles. [Distil test-set workflow](https://www.distillabs.ai/docs/build/test-set/) · [Dataset checks](../study/prepare.py)

## Response distillation at 5,000 examples

The teacher supplies a completed handover for each input note. A response-level supervised objective trains the student to predict the next token of that handover, given the note and the preceding target tokens. For a note $x$, a teacher answer $y_T$ and student parameters $\theta$, the sequence loss takes the form

$$
\mathcal{L}(\theta; x,y_T)=-\sum_{t=1}^{|y_T|}\log p_\theta(y_{T,t}\mid x,y_{T,<t}).
$$

The saved pairs consist of the note and the teacher's answer. The worker's logged training loss measures how well the student fits the answer tokens. Whether a handover preserves a source fact requires a separate evaluation. [Distil training workflow](https://www.distillabs.ai/docs/build/model-training/)

GLM generated new note–handover pairs. Distil's validator screened the responses for unsupported claims, misattribution, polarity, medication timing, omitted material findings, and schema errors. Local checks caught some duplicate and incompatible category assignments. We reviewed a 128-row preview before each training-generation phase and selected 2,500 accepted examples from each. The intake batch had a 57-word median, and the longer batch had a 123-word median. The public test notes had a 416-word median and the challenges had a 65-word median. Note length and source therefore differ across the two evaluation slices.

We submitted five architectures on these 5,000 pairs with two epochs, a per-device batch of four, four gradient-accumulation steps and a learning rate of 2e-4. Four Qwen students completed evaluation. Both attempts with LFM2.5-1.2B-Instruct ended in scheduler failures, so the model-size results below cover the four Qwen students. All subsequent training used Qwen. [Training configuration](../study/config.yaml) · [Scheduler records](evidence-ledger.md) · [Distil training workflow](https://www.distillabs.ai/docs/build/model-training/)

## How we compared the initial checkpoints

We ran the GLM teacher twice on the frozen benchmark. For each completed student, we compared Distil's reference-based judge score with its own base checkpoint and with the mean of the two teacher runs. Distil exposes the base scores as aggregates. We checked all available teacher and tuned predictions against the frozen inputs, computed scores by note source, and validated the seven-section JSON schema. Scores are conditional on the benchmark's mix of public scripted encounters and synthetic challenge cases.

We locked 40 ACI-BENCH and 20 challenge cases before opening the performance outputs. GPT OSS 120B graded the first teacher repeat and each completed tuned model with model identities hidden. It used the source as evidence and the reference as a comparison aid. It labeled supported and unsupported assertions and categorized critical errors and omissions. The script calculated the totals and required valid structure and zero unsupported assertions or critical omissions for a pass. The candidate ranking uses the critical-error rate, pass rate, and then smaller nominal size. [Blinded audit methods](../study/audit/README.md)

In Together AI's translation study, an early run improved Lao and degraded Thai. Measuring both language slices made the regression visible. We follow that reporting pattern by keeping the ACI-BENCH and challenge results available alongside the aggregate and counting audited errors by clinical distinction. [Together AI's distillation study](https://www.together.ai/blog/distilling-kimi-into-qwen)

## Results and running costs at 5,000 training examples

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

An independent Claude Opus 5.5 Thinking regrade covered all 180 requested outputs for the teacher and the two finalists. It flagged 21/60 teacher outputs, 44/60 for 4B, and 49/60 for 2B. Five paired cases had a critical error only in 2B, and none only in 4B. The two audit judges agreed about the presence of a critical error on 28 of 59 comparable teacher outputs. On `D2N069`, Opus credited 4B for reproducing the documented current status of digoxin, while the benchmark reference recorded its status as unknown. The example gives a concrete reason to measure source fidelity alongside reference agreement. [Independent regrade and comparison](evidence-ledger.md#independent-source-first-regrade)

### Costs and scheduler recovery

The initial five training quotes totaled $3.55. Submitted quotes for the first wave totaled $53.55, including data preparation, the two replacement jobs, and the audit. The observed prepaid balance moved from $199.58 to $197.91, a net $1.67 draw. Credits applied after the failed attempts. Both replacement jobs reported a managed SkyPilot configuration error. One 4B replacement finished supervised fine-tuning and evaluated the base, with its final evaluation export unavailable. A later 4B retry completed training, evaluation, and export with the same dataset and configuration. The scaling wave used Qwen models only. [Cost and failure records](evidence-ledger.md)

## Scaling the two Qwen finalists

The 7,000-row training set extends the original 5,000 by 2,000 examples. The 10,000-row set retains all 7,000 rows and adds another 3,000. Each extension draws equally from a broad pool and a pool focused on recorded and missing observations. The expansions preserve the handover schema, GLM judge, and training hyperparameters. We changed the data mixture relative to 5,000, and keeping two epochs increases the number of training updates at larger sizes. The experiment measures performance under that combined recipe. [Dataset construction and run records](evidence-ledger.md#dataset-size-follow-up)

The primary comparison uses the same 300 frozen notes at all three sizes. The four scaling jobs also evaluate on 100 fresh public notes, consisting of 50 clinician-written PriMock57 mock consultation notes and 50 simulated inpatient notes from NHS England Silver. GLM labeled their seven-section references. This fresh set compares 7,000 with 10,000 for both models. [Holdout provenance](../study/scale-holdout/README.md) · [Chart and measurement plan](chart-plan.md)

| Qwen student | Original 300 at 5,000 | Original 300 at 7,000 | Original 300 at 10,000 | Fresh 100 at 7,000 | Fresh 100 at 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 77.64% | 82.98% | 80.59% | 66.55% | 68.00% |
| Qwen3.5-2B | 59.54% | 67.31% | 67.63% | 38.90% | 38.85% |

![Matched scores on the original 300 notes and fresh 100-note holdout](results/qwen-scaling.svg)

*Each panel compares checkpoints on the same notes. The fresh panel starts at 7,000 rows, when that test set was introduced. The dashed line gives the two-run teacher mean for the original 300.*

At 4B, moving from 5,000 to 7,000 examples raised the original score by 5.34 percentage points, with a paired 95% interval of +2.74 to +8.08. Moving from 7,000 to 10,000 changed the original score by −2.40 points and the fresh score by +1.45 points. Both paired intervals span zero. The larger run's fresh gain came from NHS Silver, which rose from 65.10% to 68.00%. On PriMock57, both 4B runs scored 68.00%.

At 2B, the gain was concentrated in the first 2,000 added examples. The reference-based score on the original notes increased by 7.77 percentage points at 7,000 rows. The additional 3,000 rows changed it by 0.33 points, with a paired 95% interval of −3.40 to +4.05. The fresh mean was nearly unchanged. Within it, PriMock57 dropped from 41.80% to 36.80% while NHS Silver rose from 36.00% to 40.90%. The opposing source results are visible even when the aggregate moves by only 0.05 points.

![Grouped reference-score bars for each of four benchmark sources](results/qwen-scaling-sources.svg)

*Bars compare 7,000 and 10,000 rows within each source and model. The intervals resample notes within source and describe these checkpoints. Measuring variation across training seeds requires additional runs.* [Per-source scores and paired intervals](results/qwen-scaling.json)

![Supervised fine-tuning loss at 7,000 and 10,000 rows for both finalists](results/qwen-scaling-loss.svg)

*The two 7,000-row jobs each recorded 97 loss points. The two 10,000-row jobs each recorded 96. The horizontal axis uses fractional epoch to align both epochs across dataset sizes. Held-out behavior is measured separately for each source.* [Training-loss series](results/qwen-scaling-loss.json)

All four cloud jobs completed. The 4B outputs passed the JSON schema on 399/400 notes at 7,000 rows and 400/400 at 10,000. The 2B counts were 380/400 and 384/400. The four jobs drew **$6.53** from the prepaid balance. From the start of the study through their completion, the observed balance moved from $199.58 to $190.46, a net **$9.13** draw. [Verified run records and credit snapshots](evidence-ledger.md#scaling-runs-and-observed-charges)

## Training on independently published clinical notes

The scaling results left a question open. Would the student preserve more facts if it saw the kinds of writing that were difficult at evaluation? We retained the original 10,000 examples and assembled four public sources for the next comparison. MTS-Dialog supplies short de-identified note sections, where the right answer can have six or seven empty arrays. SimSUM supplies respiratory encounters, MedDeID spans six UK and US document types, and Synthetic Hospital supplies longer records from simulated patients. Of the 12,771 eligible source notes sent for labeling or reserved for that purpose, 899 came from MTS-Dialog. The other three collections are synthetic. [Source counts, provenance and split rules](next-experiment.md)

The new evaluation contains 585 notes. We reused the 400 cases that informed the earlier model and dataset-size choices, and added 185 from held-out groups in four new sources. The public-mix checkpoint adds accepted GLM-labeled public notes to the original training data. A second checkpoint adds newly generated GLM scenarios, using examples drawn exclusively from training families. A fresh run on the original data provides a comparison on the new cases. All three use Qwen3.5-4B and the same prompt and hyperparameters. With epochs fixed at two, larger datasets also give the optimizer more updates. [Data preparation and split checks](../study/expanded_mix.py)

The longest public training pair contained 10,601 UTF-8 bytes across input and target. A cloud capacity check on the 128 longest pairs exhausted GPU memory with a batch of four. A repeat completed with one example per device step and 16 gradient-accumulation steps. This kept the effective per-device batch at 16. All three expanded runs used the revised schedule. The fresh 10,000-pair run provides a baseline under both that schedule and the new test population. [Capacity run records](evidence-ledger.md#training-capacity-on-longer-notes) · [Final training configuration](../study/final-4b.yaml)

| Public source | Eligible candidate notes | Accepted training pairs | Distinct accepted source groups | Median input words |
| --- | ---: | ---: | ---: | ---: |
| SimSUM | 1,876 | 768 | 348 clinical profiles | 104 |
| MTS-Dialog | 899 | 385 | 385 sections | 16 |
| MedDeID | 6,462 | 3,887 | 3,887 source families | 208 |
| Synthetic Hospital | 3,534 | 3,279 | 795 patients | 266 |
| **Total** | **12,771** | **8,319** | **5,415 groups** | |

The public mix therefore contains **18,319 training pairs**. The upstream model provider rejected an output in each of two Distil jobs, leaving 2,345 notes without an export. Across successful jobs, 10,417 label rows returned. The checks held 1,986 for potential source-fidelity issues, rejected 106 for invalid output, and excluded six that failed their source or split joins. A held row can contain a valid paraphrase that the checks could not verify. These exclusions measure screening yield.

In each of the 128-note MedDeID and Synthetic Hospital previews, 127 outputs satisfied the strict handover structure check. Inspecting the source text revealed errors that this check could never catch. One teaching example called paracetamol a current medication although the note documented a single administration at 16:20. Another described proposed laboratory investigations as pending. Of the first 48 proposed seed pairs, a nonclinical source review identified 17 with a material status, category or information-preservation issue. We used this review to select seeds for the next generation stage. The 48 pairs were selected for coverage, so that fraction describes the seed pool. [Validation and seed-selection code](../study/expanded_qc.py)

GLM generated **5,034 new note–handover pairs** from the 32 revised seeds. Its export also contained the seeds themselves. Of the new pairs, 309 failed the JSON contract, 802 triggered potential source-fidelity issues, and 177 contained identifier-like text. This left 3,746 candidates. A source-text check of 24 candidates, sampled by a hash rule fixed before the export, found **14 definite material errors**, four uncertain cases and six with no clear error. In one note the son reported that the patient had been independently mobile before a fall. The generated history item assigned that mobility to the son. In another, the note explicitly documented the start of a scheduled antibiotic and the first dose, while the structured medication status was unknown. Both handovers passed the first screen. These were nonclinical checks of generated training labels. [Screening and sampling procedure](../study/expanded_mix.py)

We then gave three reviewers identical source notes, proposed handovers and grading instructions. The 24-case comparison tests how a grader behaves on this calibration sample. The four uncertain cases are outside the two denominators below.

| Training-label reviewer | Cases flagged among 14 with a definite error | Cases passed among 6 with no clear error |
| --- | ---: | ---: |
| GPT-OSS 120B | 6/14 | 4/6 |
| GLM 5.3 High Thinking | 4/14 | 5/6 |
| Qwen3.8 Medium Thinking | 7/14 | 5/6 |

A flag could cite a different concern from the source review. We checked the three additional definite cases that Qwen flagged after GPT-OSS had passed them. Two flags matched the source-supported error. One mistook a one-time medication administration for evidence of ongoing use. We also tested four separate prompts per note. That version flagged 11 of 14 cases with definite errors but passed none of the six without a clear error. Thirty-nine of its 96 subjudgments failed output validation. We retained it as a calibration experiment.

Across all 3,746 candidates the broad GPT-OSS pass returned 2,842 passes, 616 flags and 288 invalid responses. Separate text checks of narrowly defined medication-status errors confirmed 22 cases, two overlapping the original 14. Enforcing all 34 confirmed exclusions left **2,820** original GLM pairs for a second review. Repeating GPT-OSS on the calibration notes within the full run flagged only three of the 14 definite cases, down from six on the first run. Both runs used the same grading instructions. [Training-label review implementation](../study/expanded_label_review.py)

Qwen3.8 Medium reviewed the 2,820 surviving pairs with the same instructions. It passed 1,533, flagged 1,196 and returned 91 invalid judgments. Before seeing Qwen's decisions, two Codex reviewers had checked 40 of these pairs against their source notes. Qwen rejected 16 of the 24 pairs where the reviewers found definite errors and retained 9 of the 10 where they found no clear error. The remaining six were uncertain.

We then examined 24 pairs selected by a fixed hash order among the 1,533 that passed both automated reviews. Nine had a definite material discrepancy, five were uncertain and ten had no clear error. For example, one handover assigned a date to a bleeding episode when the source dated only the subsequent medication stop. Removing the nine definite errors left **1,524 fresh GLM pairs** for final assembly. The 40- and 24-case samples overlap on 22 cases, so pooling their error rates would double-count evidence. These source checks show how often an error could survive two reviewers on the sampled labels. [Selection, verification and exclusion code](../study/expanded_mix.py)

![Training examples from each source in the three Qwen3.5-4B datasets](results/expanded-training-data.svg)

*Every row in a smaller training set appears unchanged in the next larger set. The 19,843-pair upload contains 10,000 original GLM pairs, 8,319 public-source pairs with GLM targets and 1,524 fresh GLM pairs. We downloaded all three datasets from Distil and matched their training, test, configuration and task files byte for byte.* [Frozen dataset sizes, hashes and cloud IDs](results/expanded-data.json)

The independent audit covers 60 preselected notes, with 40 drawn from the seven published sources and 20 from the semantic challenges. Kimi saw only the source when it selected the material facts. Each accepted fact includes an evidence span found in the note. The resulting inventory contains 445 facts, with one to eight per note. The protocol applies the same fact IDs to every checkpoint with model identities masked. This fixes the denominator for critical omissions across models, addressing a problem observed in the earlier GPT-OSS audit. Kimi can still overlook a material fact when choosing its eight, especially in a long record. GLM also supplies both training targets and the native reference grade, so the two evaluations answer different questions. [Fixed-inventory audit procedure](../study/expanded_audit.py)

### How the teacher handles eight sources

GLM scored **85.56%** and **84.49%** on the same 585 notes, for a note-weighted mean of **85.03%**. Giving each of the eight sources equal weight yielded 84.19%. MedDeID was hardest for the teacher under its own rubric, averaging 65.35% across 50 notes. SimSUM averaged 91.50% across 35. Both runs returned all 585 outputs, with 572 and 571 passing the strict JSON schema. [Verified teacher exports and source aggregates](results/expanded-glm-reference-interim.json)

![Two GLM teacher scores on each of eight clinical-note sources](results/expanded-glm-reference-interim.svg)

*Each pair of marks comes from the two cloud evaluations. The differences include variation in both the generated handover and the automated grade. Two repeats measure the observed spread on these notes.*

### What the public notes and extra synthetic cases changed

| Qwen3.5-4B training data | Rows | Base | Tuned | Gain over own base | Tuned minus teacher | Valid handovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original GLM pairs | 10,000 | 48.41% | 76.69% | +28.28 pp | −8.34 pp | 584/585 |
| Original plus four published sources | 18,319 | 47.34% | 84.84% | +37.51 pp | −0.18 pp | 584/585 |
| Public mix plus fresh GLM pairs | 19,843 | 49.13% | 84.59% | +35.46 pp | −0.43 pp | 585/585 |

Each Distil job evaluated its own untuned base. Those scores are available only for the full test. For the tuned models we matched all 1,755 predictions to the frozen notes and references and reproduced the official scores. [Scores, schema checks and export hashes](results/expanded-study.json)

![Base and tuned scores for the three training sets on 585 notes](results/expanded-study-base-to-tuned.svg)

*The open and filled marks show the base and tuned scores from each cloud job. The dashed line marks the mean of the two teacher evaluations.*

Adding the published notes improved the pooled score by **8.15 percentage points**, with a paired 95% interval of **+5.99 to +10.37**. The gain was +6.73 points on the original 400 notes and +11.24 on the 185 additions. MedDeID rose from 65.00% to 80.90%. NHS Silver, which supplied evaluation notes only, rose from 67.10% to 82.40%. The synthetic challenge score moved from 91.44% to 90.00%.

![Reference scores for the teacher and three students across eight note sources](results/expanded-study-sources.svg)

*Each group shows results on the same source notes. The 200 ACI-BENCH cases carry more weight in the pooled score than the 35 SimSUM cases. Giving each source equal weight produced means of 76.60%, 85.95% and 85.38% for the three students.*

The extra 1,524 synthetic examples changed the pooled score by **−0.25 points** with a 95% interval of **−2.05 to +1.54**. PriMock57 rose 2.80 points and the synthetic challenges rose 1.95. MedDeID fell 4.00 points and MTS-Dialog fell 2.40. The three-arm comparison changes data composition, data quantity and optimizer steps together. Each arm has one training run.

![Paired score changes and confidence intervals by intervention and source](results/expanded-study-paired.svg)

*Intervals come from 10,000 paired resamples of notes within source. They quantify uncertainty across these test cases for the observed checkpoints. Replicating training seeds would measure another source of variation.*

### What the workers logged during training

![Logged Qwen3.5-4B training loss across two epochs for three training sets](results/expanded-training-loss.svg)

*The lines use 96, 99 and 99 numeric loss measurements from the Distil workers. Each point retains its logged fractional epoch. The worker-reported whole-run losses were 0.08720, 0.08823 and 0.08779. The 8.15-point held-out gain occurred while whole-run training loss changed by about 0.001.* [Exact loss series and worker-log hashes](results/expanded-training-loss.json)

The three trainers ran for 72.6, 106.5 and 117.4 minutes respectively. The jobs ran concurrently in the cloud. The prepaid balance fell by **$12.741458** across the three submissions. The largest job's individual quote was **$5.609943**. Generating, labeling and auditing data had separate quotes. [Training receipts and billing evidence](evidence-ledger.md)

### Counting critical errors against the source

Kimi K3.1 Pro graded each of four blinded handovers on the same 60 notes and 445 fixed source facts. A critical-error case has at least one omitted or contradicted fixed fact or a critically unsupported handover item. A full pass requires valid structure, preservation of every fixed fact, and support for every listed item. All 240 judgments passed validation after one internally inconsistent response was retried. The earlier 5,000-row Opus audit used a different panel. [Audit definitions and counts](results/expanded-independent-audit.json) · [Native grading-job verification](results/expanded-independent-audit-provenance.json)

| Model on 60 notes | Critical-error cases | Full passes | Supported items | Unsupported items | Omitted fixed facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLM teacher, repeat 1 | 35/60 | 23/60 | 1,065/1,088 | 23/1,088 | 51/445 |
| Qwen, 10,000 pairs | 45/60 | 15/60 | 918/929 | 11/929 | 88/445 |
| Qwen, 18,319 pairs | 38/60 | 22/60 | 1,018/1,026 | 8/1,026 | 69/445 |
| Qwen, 19,843 pairs | 38/60 | 22/60 | 1,010/1,020 | 10/1,020 | 65/445 |

For the largest model, **99.02% of the items it wrote were supported**. The source inventory also revealed 65 omitted facts and two contradicted facts. A model can score highly on the individual statements it chooses to include while leaving a handover incomplete.

On matched notes, the public mix cleared critical errors on seven cases that the original student missed, and introduced zero newly failing cases. The extra synthetic batch cleared two more cases and introduced critical errors on two others. The two larger checkpoints tie under the prespecified ranking by critical errors, full passes and model size. The next data experiment would be better targeted at these omissions than at an arbitrary row-count milestone.

![Kimi source-grounded passes and critical-error cases for four models on the locked 60-note panel](results/expanded-independent-audit.svg)

*The bars count cases. The heatmap groups the 20 challenge notes by their intended distinction, with four notes per group. A case can contain an error in another distinction, so its group label alone cannot identify the error.*

In one audited challenge, the note says **“No fever, eating and drinking normally.”** The largest student recorded fever as absent and left out the normal intake. GLM repeat 1 recorded both. The fixed audit fact included both observations, so Kimi graded it omitted for the student and preserved for the teacher. We checked the note and both native outputs. This was the first qualifying synthetic case under the recorded selection rule. Its designed focus was family attribution, while its observed error was a partial omission. [Case and selection record](evidence-ledger.md#expanded-source-first-audit)

### What the expanded study cost

Across 60 submitted jobs, including generation, screening, grading, capacity checks and training, Distil's dry-run prices totaled **$236.06666307**. Fifty-seven jobs succeeded and three failed. The observed prepaid balance moved from **$190.456072** at the start of this phase to **$186.11012175** after the final audit, a net draw of **$4.34595025**. Along the way the billing page listed two refunds, and the three full training submissions produced the separately observed **$12.741458** debit. The quotes and the posted balance answer different cost questions. Final itemized charges for every generation and grading job were unavailable in the captured records. [Quote-by-job ledger, posted usage and balances](results/expanded-billing.json)

## Running the selected checkpoint offline

We downloaded the 18,319- and 19,843-pair research checkpoints from their successful Distil jobs. Each archive contains a rank-64 LoRA adapter for `Qwen/Qwen3.5-4B`, with 84,934,656 floating-point parameters in 128 matrix pairs. We chose the 18,319-pair arm for the laptop demo. It had the higher cloud reference score, the same critical-error count on the blinded audit, and used 1,524 fewer training pairs. The difference in cloud score was small. We merged the selected adapter into the pinned base, exported the text model and quantized it to Q4_K_M. [19,843-pair checkpoint record](results/expanded-checkpoint.json) · [18,319-pair checkpoint record](results/expanded-public-mix-checkpoint.json) · [Export manifest](../offline/release-manifest.json)

The study account can retrieve the selected native adapter with the recorded Distil job ID.

```sh
distil slm download --destination handover-18319 dfb17e63-6bdd-4f6f-887b-fd372a81ae2b
```

On the Ryzen 5 5500U with 16 GiB installed RAM, the standalone GGUF occupied **2.52 GiB**. The model server reached readiness in **5.74 s** and peaked at **4.55 GiB** of resident memory over six requests. We sent three synthetic notes twice through one CPU slot using six threads, a 4,096-token context and the trained system prompt. Median time to the first visible token was **15.35 s**. Median time to the completed handover was **37.32 s** (range 34.08–42.86 s). All six responses passed the schema check. One draft omitted a requested echocardiogram, and another omitted the childhood rash associated with a reported allergy. The full 585-note benchmark has yet to be repeated after quantization. [Measured timings and memory](results/offline-cpu.json) · [Offline app](../offline/README.md) · [Checkpoint card and availability](../offline/MODEL_CARD.md)

The scores describe the benchmark and automated audit. Clinical use would require evidence of clinician agreement on critical facts, evaluation in the intended workflow, and training-data rights covering that use. Synthetic Hospital explicitly limits its intended use to research and excludes clinical decision-making. [Synthetic Hospital data card](https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/DATA_CARD.md) · [DECIDE-AI reporting guideline](https://pmc.ncbi.nlm.nih.gov/articles/PMC9116198/)

### Can the same 4B write a handover in prose?

We kept the selected weights fixed and changed the inference task. Given numbered excerpts of an English note, the local model writes one to three connected paragraphs and cites excerpts for each. The app displays those paragraphs verbatim, alongside the source. A local check can request one new draft for repeated sentences or an unsupported comparison between accounts. If a comparison remains ambiguous after the second draft, the app identifies that paragraph for source review. An invalid reference or an unmatched numerical finding still prevents display. The original 84.84% cloud score applies to seven-section structured generation.

We used four synthetic notes during development and froze two additional notes before running them. Internal AI review compared the six final reports with the source. The strict rubric passed **3/4** initial reports and **1/2** additional reports. All **39/39** prespecified clinical facts appeared, but two reports dropped who had recorded a fact. For example, the postoperative report retained the ondansetron dose, route and time while omitting its attribution to the medication record. All **46** displayed excerpts were verbatim. Two supported statements lacked the most relevant source excerpt for their paragraph. One minor unsupported workflow phrase remained. These cases informed development and cannot establish clinical accuracy or the effect of distillation on report writing. [Aggregate source review](results/offline-narrative-smoke.json)

Measuring that effect requires training on teacher-written reports and comparing the resulting student with the untouched base under the same prompt on held-out cases. We prepared a separate Distil task and three training seeds for that comparison. [Narrative training objective and evaluation design](../study/narrative/README.md)

## Reproducing the figures

The score plots use grades attached to Distil's exported predictions. The training curves use the workers' numeric loss records. The audit plot counts structured judgments about source facts and candidate items. We preserved the underlying aggregates and generated all figures with Matplotlib. From the repository root, the following command redraws the six final figures locally from the published JSON.

```sh
python clinical-handover/study/expanded_report.py --plot-published clinical-handover/research-writeup/results --out recreated-figures
```

The native verification path additionally checks input hashes, task and judge configuration, successful job receipts, prediction coverage, and the agreement between per-case and reported scores. [Verification and plotting code](../study/expanded_report.py) · [Figure guide](chart-plan.md) · [Evidence ledger](evidence-ledger.md)
