# Can a small model write a handover that shows its evidence?

A useful clinical handover gives the next clinician a short account of the case. It keeps the patient's denial separate from a relative's observation and distinguishes a test with a pending result from one that was only discussed. The laptop app can already turn a note into prose and show paragraph-level source excerpts. This study asks whether fine-tuning improves the prose and its fidelity to the source on a newly frozen set of notes. [Offline narrative format](../../offline/narrative.py) · [Narrative task](../../study/narrative/job_description.json)

## The comparison

The 3,000-row screen compares Qwen3-0.6B, Qwen3.5-0.8B, Qwen3.5-2B and Qwen3.5-4B with a larger writing teacher. The smallest checkpoint uses the Qwen3 generation. Both parameter count and model generation vary in the four-way comparison. Distil Labs runs supervised fine-tuning on the teacher’s responses. The student learns to write the teacher’s answer tokens from the numbered note. Each answer consists of one to three connected English paragraphs, each with the IDs of its supporting excerpts. The four students share the same approved training and test files. [Run configuration](../../study/narrative/config.yaml) · [Distil training workflow](https://www.distillabs.ai/docs/build/model-training/)

Together AI’s report motivates three choices here. Establish the teacher–base gap before interpreting improvement, check what a higher score can hide, and show the actual logged learning curve and costs. Clinical handovers need their own checks for recorded meaning. Paraphrases can preserve a fact, and a syntactically valid citation can point to the wrong excerpt. [Together AI’s experimental report](https://www.together.ai/blog/distilling-kimi-into-qwen)

## What passed the label intake

From the original 3,000 sources, 2,839 teacher labels passed exact-input and mechanical output checks. That count includes two previews, six successful trace batches and fixed-input recovery for two failed trace batches. After an independent GPT-OSS review and targeted relabeling, the final upload uses 2,546 original first-pass targets, 276 corrected targets from the original pool, and 178 approved reserve targets. GPT-OSS checked those targets against their source excerpts. This process yields 3,000 source-screened pairs for every student. Worker logs will establish the effective training counts wherever the provider reports them.

The upload contains 1,157 MedDeID, 851 MTS Dialog, 571 Synthetic Hospital, 246 SimSUM, 172 Synthea and three ACI-Bench cases. It reuses 1,444 source notes and 400 additional case families from the earlier structured training, with newly written prose targets. The remaining 1,156 have no historical note or family match. The 60-note audit sits inside the held-out test. [Verified dataset composition](results/dataset-composition.json)

![Source composition of the 3,000-note training upload, 200-note test and 60-note audit subset](results/dataset-composition.svg)

## What the test checks

The primary test locks 200 notes from 200 case families. It contains 80 MTS Dialog, 51 Synthetic Hospital, 39 Synthea and 30 MedDeID notes. Source curation found no case-family or word-trigram match at the specified cutoff against the earlier structured cohorts. The audit samples 15 distinct families from each source before viewing model outputs. The same locked sample supports every arm.

GPT-OSS reviewed all 260 test and development reference candidates. A second source check adjudicated the 44 flags or unusable reviews and edited 35 drafts. That pass caught mistakes such as a historical finding borrowing the year from a neighboring entry. It also cleared 14 flags in which the disputed statement was supported by the source. The edited targets preserve their High Thinking provenance and record the internal AI revisions. [Evidence ledger](evidence-ledger.md)

Kimi K3.1 Pro wrote the source-only inventory from the 60 audit notes. The locked inventory contains 971 facts and marks 560 critical. Each fact points to an exact excerpt. The provider reports base and tuned scores alongside the teacher. The blinded audit ranks models by the fewest critical-error or unusable cases, then by most grounded passes, then by model size with the smaller checkpoint preferred. The two leading sizes advance to a comparison of nested 3,000-, 7,000- and 10,000-row training sets, with all six runs evaluated on the same fresh 100-note holdout. A fixed rule governs the illustrative error from this audit. [Evaluation and reproducibility](../../study/narrative/evaluation/README.md) · [Scaling protocol](../../study/narrative/scaling/protocol.md) · [Evidence ledger](evidence-ledger.md)

## The teacher baseline

GLM 5.3 High Thinking wrote two sets of handovers from the same 200 notes. Distil's GLM 5.3 Low Thinking judge scored both sets against the same approved references. The native metric is the mean reference-based judge score.

| Run | Reference-based judge score | App-admissible drafts |
| --- | ---: | ---: |
| First teacher run, fixed blind comparator | 95.69% | 159/200 |
| Repeat run | 96.21% | 159/200 |

All 200 pairs returned predictions. Zero pairs had byte-identical output. The repeat improved by 0.52 percentage points overall, with higher scores on 41 notes, lower scores on 49, and the same scores on 110. The difference includes both generation and judging. The first job remains the prespecified blind comparator. [Verified teacher aggregates](results/teacher-baseline.json)

The app's numeric citation check rejected 41 drafts in each run, including 35 of the same notes. Those rejected drafts still averaged 96.24% on the first run and 96.93% on the repeat under the native judge. Restoring the exact ISO dates already present in the cited Synthea excerpts made 25 first-run drafts and 26 repeat-run drafts pass the mechanical checks in a separate probe. The measured counts use the original outputs. On the locked audit, 44 of the 60 first-run teacher drafts are mechanically eligible for grading, including 4 of 15 from Synthea. All 60 contribute to the strict pass denominator. [Verified teacher aggregates](results/teacher-baseline.json)

## What fine-tuning changed on the 200-note test

All four students improved on the reference-based GLM judge, with gains of 39.985 to 72.005 percentage points. Distil supplied base scores as aggregates. Every tuned score joins to an export on the same 200 references. A separate app check measures whether the original drafts can render with their citations and numbers. [Native results and verified settings](results/native-scores.json)

| Student | Base judge | Tuned judge | Gain, pp | Tuned minus first teacher, pp | App-admissible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 24.715% | 76.170% | +51.455 | −19.520 | 187/200 |
| Qwen3.5-0.8B | 0.640% | 72.645% | +72.005 | −23.045 | 170/200 |
| Qwen3.5-2B | 12.1325% | 82.635% | +70.5025 | −13.055 | 175/200 |
| Qwen3.5-4B | 55.710% | 95.695% | +39.985 | +0.005 | 198/200 |

![Reference-based GLM judge scores before and after fine-tuning, with the teacher's two-run range](results/native-scores.svg)

The 4B student scored higher than the first teacher on 44 notes, lower on 72 and tied on 84. Its mean difference was +0.005 percentage points, with a 95% source-stratified paired bootstrap interval from −1.835 to +2.095 points. The 10,000 resamples estimate variation across the locked notes, conditional on the observed outputs and judgments. The two native teacher scores and the independently audited source distinctions answer different questions from that interval. [Paired intervals](results/paired-intervals.json)

## What the workers learned over two epochs

The four jobs used the same learning rate of 0.0002, microbatch of one and 16 gradient-accumulation steps. All four completed trainers logged 94 loss points, and the final logged loss was lower than the first in each. The 4B completed attempt fell from 0.516 to 0.152. The workers logged building labels for all 3,000 inputs and a tokenization stage. Post-tokenization effective row counts and truncation counts remain unobserved. [Native settings](results/native-scores.json) · [Exact worker series](results/training-loss.json)

Distil recorded a cluster interruption after the first 4B trainer reached two epochs and began the base evaluation. The same job started a second trainer, which reached deployment and appears in the successful native archive. Its exported worker log contained one exact duplicate of the same transcript. A byte comparison established the replay, and each actual worker attempt retains its own loss series. [Native attempt evidence](results/training-loss.json)

![Native SFT loss through two epochs for four Qwen students and the interrupted first 4B attempt](results/training-loss.svg)

## The 3,000, 7,000 and 10,000-example comparison

The expansion starts with 9,500 source-screened candidates from 7,361 families before label production and review. A separate holdout has 100 new families, 25 each from MedDeID, MTS Dialog, Synthea and Synthetic Hospital. Exhaustive comparisons of the expansion bank with the fresh holdout found zero exact-note, qualifying near-text or family matches across 950,000 pairs. [Expansion source certificate](../../study/narrative/scaling/source-bank.json) · [Scaling protocol](../../study/narrative/scaling/protocol.md)

The three Distil datasets contain 3,000, 6,069 and 8,290 distinct families, respectively. The 10,000-row file starts with the exact 7,000-row file, which in turn starts with the original 3,000 pairs. Both larger sets contain more MedDeID, Synthea, Synthetic Hospital and SimSUM examples. The experiment measures the effect of adding these screened sources at the fixed two-epoch schedule. Training size, source mix and the number of optimizer steps therefore vary together. [Verified training counts and native dataset IDs](results/scale-datasets.json)

GPT-OSS accepted 90 of the 100 draft references on first review and flagged four. Six replies had unverified identifiers. Source rereading covered those ten drafts and 20 cases with attribution flags. In total, 40 references include a documented local AI edit across the mechanical and source-review stages. The first scored High Thinking run on these frozen references averaged 96.32% on the 100 notes. Its original draft met the app's mechanical checks on 76 of them.

The expansion also checked an error that the general training-label reviewer often missed. A lexical screen with source rereading confirmed unsupported patient gender attribution in 30 of 192 sampled original GLM drafts. GPT-OSS had approved 26 of those 30. A narrow language check would have held nine. In a separate 48-case training and development calibration, a Kimi specialist flagged 22 of 30 confirmed positives missed by the narrow check. The adoption threshold was 24 of 30. The specialist produced no false flags on 15 resolved clear controls, with one other clear control unresolved. The expanded training uses the general review and narrow check. [Training attribution audit and calibration](../../study/narrative/scaling/attribution.md)

## Separate actor-dialogue panel

The same mechanical check accepted 18 of the first 20 High Thinking outputs on a separate Google AMIE actor-dialogue panel. In both remaining cases the model wrote a documented numerical rating in words, which the literal check rejected, and assigned unsupported male pronouns. The actor-dialogue panel sits outside the 200-note test and the model-selection audit. [Evidence ledger](evidence-ledger.md)

## Publication status

The native teacher and student outcomes are verified. The complete blinded ranking is pending. Deployment measurements follow the data-scale comparison. Narrative judgments here measure how well a response represents the given note. Clinical use would require its own evaluation. [Evidence ledger](evidence-ledger.md) · [Figure plan](chart-plan.md)
