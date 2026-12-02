# Can a small model write a handover that shows its evidence?

A useful clinical handover gives the next clinician a short account of the case. It keeps the patient's denial separate from a relative's observation and distinguishes a test with a pending result from one that was only discussed. The laptop app can already turn a note into prose and show paragraph-level source excerpts. This study asks whether fine-tuning improves the prose and its fidelity to the source on a newly frozen set of notes. [Offline narrative format](../../offline/narrative.py) · [Narrative task](../../study/narrative/job_description.json)

## The comparison

The 3,000-row screen compares Qwen3-0.6B, Qwen3.5-0.8B, Qwen3.5-2B and Qwen3.5-4B with a larger writing teacher. The smallest checkpoint uses the Qwen3 generation. Both parameter count and model generation vary in the four-way comparison. Distil Labs runs supervised fine-tuning on the teacher’s responses. The student learns to write the teacher’s answer tokens from the numbered note. Each answer consists of one to three connected English paragraphs, each with the IDs of its supporting excerpts. The four students share the same approved training and test files. [Run configuration](../../study/narrative/config.yaml) · [Distil training workflow](https://www.distillabs.ai/docs/build/model-training/)

Together AI’s report motivates three choices here. Establish the teacher–base gap before interpreting improvement, check what a higher score can hide, and show the actual logged learning curve and costs. Clinical handovers need their own checks for recorded meaning. Paraphrases can preserve a fact, and a syntactically valid citation can point to the wrong excerpt. [Together AI’s experimental report](https://www.together.ai/blog/distilling-kimi-into-qwen)

## What the student learned from the teacher

| Step | What happened to one note |
| --- | --- |
| Write a target | GLM 5.3 High Thinking read the numbered excerpts and wrote a handover. Each paragraph included the IDs of the excerpts supporting it. Screening checked the structure, cited numbers and fidelity to the note before a target entered the training set. |
| Teach the student | Given the source note and task instructions, Qwen learned to predict the tokens of the accepted answer. Distil updated a LoRA adapter through supervised fine-tuning (SFT). The released 4B adapter has rank 64 and trained for two epochs on 3,000 pairs. |
| Test a new note | The teacher and students each generated a draft. GLM scored agreement with the reference. On the blind subset, Kimi checked each eligible draft against the note itself. Those judgments helped us select the checkpoint after training. |

This study used response-based distillation. Distil’s optional GRPO stage stayed disabled. The side-by-side examples below show what the models actually wrote. [Model and run details](../../../model/README.md#training-and-evaluation) · [Distil training settings](https://www.distillabs.ai/docs/reference/config/#tuning)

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

The supervised objective is next-token cross-entropy on the teacher's response. For a numbered note $x$ and teacher response tokens $y_1,\ldots,y_T$, it penalizes a student that assigns low probability to those tokens given the note and preceding target tokens.

$$
\mathcal{L}(\theta) = -\sum_{t=1}^{T}\log p_\theta(y_t\mid x,y_{<t}).
$$

The targets include the prose and its citation IDs. The curves below use Distil's logged training loss. The independent audit checks facts and citations on held-out notes.

The four jobs used the same learning rate of 0.0002, microbatch of one and 16 gradient-accumulation steps. All four completed trainers logged 94 loss points, and the final logged loss was lower than the first in each. The 4B completed attempt fell from 0.516 to 0.152. The workers logged building labels for all 3,000 inputs and a tokenization stage. Post-tokenization effective row counts and truncation counts remain unobserved. [Native settings](results/native-scores.json) · [Exact worker series](results/training-loss.json)

Distil recorded a cluster interruption after the first 4B trainer reached two epochs and began the base evaluation. The same job started a second trainer, which reached deployment and appears in the successful native archive. Its exported worker log contained one exact duplicate of the same transcript. A byte comparison established the replay, and each actual worker attempt retains its own loss series. [Native attempt evidence](results/training-loss.json)

![Native SFT loss through two epochs for four Qwen students and the interrupted first 4B attempt](results/training-loss.svg)

## What the independent source audit found

Kimi scored the first teacher run and four tuned students on the same 60 notes. A strict pass requires coherent prose, all inventoried critical facts preserved, zero material unsupported claims and fully supported paragraph citations. Of the 300 model–note pairs, 41 drafts failed the app's admissibility checks and 259 received a verified source verdict. Five verdicts arrived after a fixed reminder of the existing response-format rules. The two finalists stay the same across all possible outcomes for those five cases. [Independent audit counts and native evidence](results/audit-summary.json)

| Model | Adjudicated | Unusable drafts | Critical-error cases among adjudicated | Critical error or unusable | Strict passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLM 5.3 High Thinking | 44 | 16 | 6/44 | 22/60 | 31/60 |
| Qwen3-0.6B | 56 | 4 | 33/56 | 37/60 | 13/60 |
| Qwen3.5-0.8B | 48 | 12 | 28/48 | 40/60 | 16/60 |
| Qwen3.5-2B | 51 | 9 | 17/51 | 26/60 | 27/60 |
| Qwen3.5-4B | 60 | 0 | 8/60 | 8/60 | 49/60 |

![Strict source-grounded passes over all 60 locked notes for each model](results/source-grounded-pass.svg)

The teacher's 16 unusable drafts account for most of its disadvantage on the combined measure. On matched notes, the 4B student alone passed 22 cases, the teacher alone passed four, both passed 27 and neither passed seven. Critical omissions affected six of the 4B drafts, and two drafts contained a material unsupported claim. The grade estimates fidelity to the source note using an AI reviewer. [Errors by clinical distinction](results/critical-error-distinctions.svg) · [Errors by dataset source](results/audit-by-source.svg)

### What a correct citation can still miss

In one synthetic MedDeID case, the source said the clinician would use the follow-up to check **whether the night-time cough had improved** and whether the patient still needed alginate regularly. Both the teacher and the 4B student cited the right excerpt. The teacher kept both questions. The student kept the medication question and wrote that the cough would be clarified, dropping the comparison with earlier symptoms. The blinded reviewer marked that source fact as partially preserved. This is one way a readable handover with a relevant citation can still lose information the receiving clinician needs. [MedDeID data source](../../study/narrative/sources/README.md)

## The 3,000, 7,000 and 10,000-example comparison

The expansion starts with 9,500 source-screened candidates from 7,361 families before label production and review. A separate holdout has 100 new families, 25 each from MedDeID, MTS Dialog, Synthea and Synthetic Hospital. Exhaustive comparisons of the expansion bank with the fresh holdout found zero exact-note, qualifying near-text or family matches across 950,000 pairs. [Expansion source certificate](../../study/narrative/scaling/source-bank.json) · [Scaling protocol](../../study/narrative/scaling/protocol.md)

The three Distil datasets contain 3,000, 6,069 and 8,290 distinct families, respectively. The 10,000-row file starts with the exact 7,000-row file, which in turn starts with the original 3,000 pairs. Both larger sets contain more MedDeID, Synthea, Synthetic Hospital and SimSUM examples. The experiment measures the effect of adding these screened sources at the fixed two-epoch schedule. Training size, source mix and the number of optimizer steps therefore vary together. [Verified training counts and native dataset IDs](results/scale-datasets.json)

GPT-OSS accepted 90 of the 100 draft references on first review and flagged four. Six replies had unverified identifiers. Source rereading covered those ten drafts and 20 cases with attribution flags. In total, 40 references include a documented local AI edit across the mechanical and source-review stages. The first scored High Thinking run on these frozen references averaged 96.32% on the 100 notes. Its original draft met the app's mechanical checks on 76 of them.

The expansion also checked an error that the general training-label reviewer often missed. A lexical screen with source rereading confirmed unsupported patient gender attribution in 30 of 192 sampled original GLM drafts. GPT-OSS had approved 26 of those 30. A narrow language check would have held nine. In a separate 48-case training and development calibration, a Kimi specialist flagged 22 of 30 confirmed positives missed by the narrow check. The adoption threshold was 24 of 30. The specialist produced no false flags on 15 resolved clear controls, with one other clear control unresolved. The expanded training uses the general review and narrow check. [Training attribution audit and calibration](../../study/narrative/scaling/attribution.md)

The independent audit advanced Qwen3.5-4B and Qwen3.5-2B. Distil trained both models at all three sizes and exported scores for the same 100 notes. The 3,000-example controls reran training with the original pairs to obtain results on that fresh benchmark. [Comparison protocol](../../study/narrative/scaling/protocol.md)

| Model | Training pairs | Base reference score | Tuned reference score | Gain, pp | App-admissible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 3,000 | 8.46% | 82.42% | +73.96 | 92/100 |
| Qwen3.5-2B | 7,000 | 7.31% | 87.12% | +79.81 | 87/100 |
| Qwen3.5-2B | 10,000 | 7.39% | 91.27% | +83.88 | 93/100 |
| Qwen3.5-4B | 3,000 | 50.19% | 96.88% | +46.69 | 99/100 |
| Qwen3.5-4B | 7,000 | 55.54% | 97.09% | +41.55 | 98/100 |
| Qwen3.5-4B | 10,000 | 57.155% | 97.22% | +40.065 | 96/100 |
| GLM 5.3 High Thinking | | | 96.32% | | 76/100 |

The largest training set improved 2B’s mean reference score by 8.85 points over its 3,000-example control, with a paired 95% interval of +3.56 to +14.41 points. The corresponding 4B gain was 0.34 points, with an interval of −0.57 to +1.23. The three 4B runs differed by only 0.34 points in mean score and by three cases in app admissibility. Distil reevaluated the base separately within each job, so the base results are each run’s aggregate. [Verified native results](results/scale-native.json) · [Paired intervals and source scores](results/scale-paired-intervals.json)

At 10,000 examples, MTS-Dialog was the lowest-scoring slice for both models. Its 25 notes averaged 81.64% for 2B and 94.08% for 4B. On Synthetic Hospital’s 25 notes, the scores were 95.60% and 98.68%. These slices describe the observed source mix. Both models reached two epochs at every training size. [3,000-example losses](results/scale-loss-3000.svg) · [7,000-example losses](results/scale-loss-7000.svg) · [10,000-example losses](results/scale-loss-10000.svg)

![Reference judge score for both models and the teacher, across four held-out sources](results/scale-by-source.svg)

## Why the 3,000-example 4B checkpoint won

The blinded source audit evaluated six checkpoints and the teacher on the same 60 notes. Kimi verified 384 verdicts. The other 36 drafts failed the mechanical gate and counted as unusable. Four verdicts resolved after the fixed formatting reminder. The **3,000-example Qwen3.5-4B** had the fewest critical-error or unusable drafts and the most strict passes. [Selection and native job ID](results/scale-selection.json) · [Complete blinded audit](results/scale-audit-summary.json)

| Model | Training pairs | Strict passes | Confirmed critical-error cases | Unusable drafts | Critical error or unusable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 3,000 | 52/60 | 6/60 | 0/60 | 6/60 |
| Qwen3.5-4B | 7,000 | 47/60 | 9/60 | 0/60 | 9/60 |
| Qwen3.5-4B | 10,000 | 45/60 | 11/58 | 2/60 | 13/60 |
| Qwen3.5-2B | 3,000 | 20/60 | 18/53 | 7/60 | 25/60 |
| Qwen3.5-2B | 7,000 | 31/60 | 12/50 | 10/60 | 22/60 |
| Qwen3.5-2B | 10,000 | 31/60 | 17/56 | 4/60 | 21/60 |
| GLM 5.3 High Thinking | | 36/60 | 2/47 | 13/60 | 15/60 |

![Reference judge scores and blinded source outcomes across the three training sizes](results/scale-comparison.svg)

Judge scores and source review point in different directions for 4B. Its reference score rose by 0.34 points from 3,000 to 10,000 examples, while its combined error count moved from 6 to 13. The 10,000-example 2B improved from 20 to 31 strict passes over its 3,000-example control. Each size used a single training run, and the added examples changed the source mix. The experiment identifies the best tested checkpoint on this benchmark.

In one synthetic MedDeID note, the teacher preserved that the patient had taken their prescribed inhaler inconsistently in recent weeks. The winning checkpoint omitted that medication-status fact. In total, two of its 60 reports omitted a critical fact and four contained a material unsupported claim. This audit is based on AI review of the supplied notes. [Audited error counts by distinction and source](results/scale-audit-summary.json)

## The same note before and after fine-tuning

What does a 96.88% reference score look like in an actual handover? We took the shortest note from each of the four sources in the locked 60-note audit, with case ID as the tiebreaker. We chose the cases before generating the new base answers. Every model received the same system prompt and the same numbered excerpts for a given case. Each cell below quotes a short span verbatim. [Read the four complete notes and all twelve outputs](example-handovers.md)

| | Foot injury · MTS-Dialog | Wellness visit · Synthea | Lab report · MedDeID | Family history · Synthetic Hospital |
| --- | --- | --- | --- | --- |
| **Source note** | “My foot slipped and I cut my foot on the barnacles.” | “Activity: Exercise therapy” | “Requesting service: [HEALTHCARE FACILITY]” | “No family history of ovarian cancer, breast cancer, or endocrine disorders” |
| **Teacher** · GLM 5.3 High Thinking | “a foot injury sustained today” | “a diabetic diet and exercise therapy as the planned activities.” | “A venous serum specimen was collected on 6 December 2018” | “no family history of ovarian cancer, breast cancer, or endocrine disorders.” |
| **Base control** · Qwen3.5-4B | “his foot slipped on rocks and was cut by barnacles.” | “No other findings, observations, or plans were documented in this record.” | “performed on 2018-12-06 by the requesting healthcare facility” | “no history of ovarian, breast, or endocrine cancers in the family.” |
| **SFT student** · released Qwen3.5-4B | “a cut to the foot sustained at the beach.” | “and it is continuing.” | “requested by the healthcare facility” | “no family history of ovarian cancer, breast cancer, or endocrine disorders.” |

On the **foot injury**, the doctor's “today” refers to the visit. The patient never dates the cut or gives their gender. The teacher assigned the injury to today, and both the teacher and base used male pronouns. The tuned student preserved the mechanism and left those details open.

On the **wellness visit**, base Qwen repeated the same sentence about undocumented findings **36 times** and ended mid-sentence. Its response could not be parsed as JSON. The tuned model wrote two readable paragraphs, but misread the scope of a heading. “CONTINUING” introduces earlier conditions in the note. The student applied it to the care plan as well. This is the kind of mistake a format check misses.

The **lab report** names the service that requested the specimen. Base Qwen assigned the blood draw to that service. The teacher left the collector unspecified and the student preserved the service’s recorded role. In the **family history**, base Qwen narrowed “endocrine disorders” to “endocrine cancers.” Both teacher and student kept the original category.

**Where the base answers came from.** Distil’s original 100-note run exported the teacher and tuned reports through their respective jobs. Its native base evaluation returned only an aggregate. For these four examples we ran a new cloud control at zero learning rate and verified that all 128 LoRA B matrices were zero, so the adapter made no change to the base weights. Its tokenizer and chat template matched the released student’s. These are fresh generations and four deliberately short cases. The full-study scores and blinded audit above retain their original denominators. [Cloud provenance and checks](evidence-ledger.md#four-case-output-comparison) · [Raw final answers](results/example-gallery.json)

## Separate actor-dialogue panel

The same mechanical check accepted 18 of the first 20 High Thinking outputs on a separate Google AMIE actor-dialogue panel. In both remaining cases the model wrote a documented numerical rating in words, which the literal check rejected, and assigned unsupported male pronouns. This was a teacher-only check. Selection uses the locked cloud evaluations. [Evidence ledger](evidence-ledger.md)

## Publication status

The initial 200-note comparison and the matched 100-note cloud study are complete. Checkpoint selection uses the fixed 60-note blinded audit. On-device latency and RAM for the selected prose checkpoint are outside this study’s scope. [Evidence ledger](evidence-ledger.md) · [Figure plan](chart-plan.md)
