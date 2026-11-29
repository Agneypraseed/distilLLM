# Can a small model write a handover that shows its evidence?

A useful clinical handover gives the next clinician a short account of the case. It keeps the patient's denial separate from a relative's observation and distinguishes a test with a pending result from one that was only discussed. The laptop app can already turn a note into prose and show paragraph-level source excerpts. This study asks whether fine-tuning improves the prose and its fidelity to the source on a newly frozen set of notes. [Offline narrative format](../../offline/narrative.py) · [Narrative task](../../study/narrative/job_description.json)

## The comparison

The design compares Qwen3-0.6B, Qwen3.5-0.8B, Qwen3.5-2B and Qwen3.5-4B with a larger writing teacher. The smallest checkpoint uses the Qwen3 generation. Both parameter count and model generation vary in the four-way comparison. Distil Labs runs supervised fine-tuning on the teacher’s responses. The student learns to write the teacher’s answer tokens from the numbered note. Each answer consists of one to three connected English paragraphs, each with the IDs of its supporting excerpts. The four students share the same approved training and test files. [Run configuration](../../study/narrative/config.yaml) · [Distil training workflow](https://www.distillabs.ai/docs/build/model-training/)

Together AI’s report motivates three choices here. Establish the teacher–base gap before interpreting improvement, check what a higher score can hide, and show the actual logged learning curve and costs. Clinical handovers need their own checks for recorded meaning. Paraphrases can preserve a fact, and a syntactically valid citation can point to the wrong excerpt. [Together AI’s experimental report](https://www.together.ai/blog/distilling-kimi-into-qwen)

## What passed the label intake

From the original 3,000 sources, 2,839 teacher labels passed exact-input and mechanical output checks. That count includes two previews, six successful trace batches and fixed-input recovery for two failed trace batches. After an independent GPT-OSS review and targeted relabeling, the final upload uses 2,546 original first-pass targets, 276 corrected targets from the original pool, and 178 approved reserve targets. GPT-OSS checked those targets against their source excerpts. This process yields 3,000 source-screened pairs for every student. Worker logs will establish the effective training counts wherever the provider reports them.

The upload contains 1,157 MedDeID, 851 MTS Dialog, 571 Synthetic Hospital, 246 SimSUM, 172 Synthea and three ACI-Bench cases. It reuses 1,444 source notes and 400 additional case families from the earlier structured training, with newly written prose targets. The remaining 1,156 have no historical note or family match. The 60-note audit sits inside the held-out test. [Verified dataset composition](results/dataset-composition.json)

![Source composition of the 3,000-note training upload, 200-note test and 60-note audit subset](results/dataset-composition.svg)

## What the test checks

The primary test locks 200 notes from 200 case families. It contains 80 MTS Dialog, 51 Synthetic Hospital, 39 Synthea and 30 MedDeID notes. Source curation found no case-family or word-trigram match at the specified cutoff against the earlier structured cohorts. The audit samples 15 distinct families from each source before viewing model outputs. The same locked sample supports every arm.

GPT-OSS reviewed all 260 test and development reference candidates. A second source check adjudicated the 44 flags or unusable reviews and edited 35 drafts. That pass caught mistakes such as a historical finding borrowing the year from a neighboring entry. It also cleared 14 flags in which the disputed statement was supported by the source. The edited targets preserve their High Thinking provenance and record the internal AI revisions. [Evidence ledger](evidence-ledger.md)

Kimi K3.1 Pro wrote the source-only inventory from the 60 audit notes. The locked inventory contains 971 facts and marks 560 critical. Each fact points to an exact excerpt. The provider reports base and tuned scores alongside the teacher. The blinded candidate audit will identify recoveries and newly introduced errors on matched notes. A fixed selection rule governs the error example. [Evaluation and reproducibility](../../study/narrative/evaluation/README.md) · [Evidence ledger](evidence-ledger.md)

## The teacher baseline

GLM 5.3 High Thinking wrote two sets of handovers from the same 200 notes. Distil's GLM 5.3 Low Thinking judge scored both sets against the same approved references. The native metric is the mean reference-based judge score.

| Run | Reference-based judge score | App-admissible drafts |
| --- | ---: | ---: |
| First teacher run, fixed blind comparator | 95.69% | 159/200 |
| Repeat run | 96.21% | 159/200 |

All 200 pairs returned predictions. Zero pairs had byte-identical output. The repeat improved by 0.52 percentage points overall, with higher scores on 41 notes, lower scores on 49, and the same scores on 110. The difference includes both generation and judging. The first job remains the prespecified blind comparator. [Verified teacher aggregates](results/teacher-baseline.json)

The app's numeric citation check rejected 41 drafts in each run, including 35 of the same notes. Those rejected drafts still averaged 96.24% on the first run and 96.93% on the repeat under the native judge. Restoring the exact ISO dates already present in the cited Synthea excerpts made 25 first-run drafts and 26 repeat-run drafts pass the mechanical checks in a separate probe. The measured counts use the original outputs. On the locked audit, 44 of the 60 first-run teacher drafts are mechanically eligible for grading, including 4 of 15 from Synthea. All 60 contribute to the strict pass denominator. [Verified teacher aggregates](results/teacher-baseline.json)

## Separate actor-dialogue panel

The same mechanical check accepted 18 of the first 20 High Thinking outputs on a separate Google AMIE actor-dialogue panel. In both remaining cases the model wrote a documented numerical rating in words, which the literal check rejected, and assigned unsupported male pronouns. The actor-dialogue panel sits outside the 200-note test and the model-selection audit. [Evidence ledger](evidence-ledger.md)

## Publication status

The teacher results are verified. Student outcomes, final cost reconciliation, and deployment measurements are pending. Narrative judgments are benchmark measures of how well a response represents the source note. Clinical use would require its own evaluation. [Evidence ledger](evidence-ledger.md) · [Figure plan](chart-plan.md)
