# Can a small model write a handover that shows its evidence?

## Abstract

A handover can cite the right sentence and still change what it means. We tested whether a small language model intended for offline use could turn English clinical notes into short reports that preserve who reported a finding, when it occurred and what remains uncertain. We fine-tuned four Qwen students on handovers written by GLM 5.3 High Thinking, then compared the 2B and 4B finalists at 3,000, 7,000 and 10,000 training pairs. On 100 fresh notes, the **3,000-pair Qwen3.5-4B** raised the mean reference-based judge score from **50.19%** for its base to **96.88%** after training. The teacher scored **96.32%**. In a blinded AI review against 60 of those source notes, the selected student earned **52/60 strict passes**, with critical errors on **6/60**. The 10,000-pair 4B scored slightly higher against the references but passed only **45/60** source reviews. We released the 3,000-pair model for research. Clinical validation remains open. [Cloud scores](results/scale-native.json) · [Blinded audit](results/scale-audit-summary.json) · [Released model](../../../model/README.md)

[Study design and data](#study-design-and-data) · [Training and evaluation](#training-and-evaluation) · [Results](#results) · [Example handovers](#the-same-note-before-and-after-fine-tuning) · [Limitations](#discussion-and-limitations) · [Technical appendix](#technical-appendix)

## Study design and data

At shift change, “ECG ordered” tells the receiving clinician something different from “ECG performed.” The model’s task was to turn a single note into one to three connected paragraphs, citing the numbered excerpts that support each paragraph. The reader can open the citations and check the draft against the note. Distil Labs hosted the teacher and student runs. [Handover task and rubric](../../study/narrative/job_description.json) · [How the app displays the evidence](../../offline/narrative.py)

| Phase | Training comparison | Held-out evaluation |
| --- | --- | --- |
| Choose the model sizes | Qwen3-0.6B and Qwen3.5-0.8B, 2B and 4B trained on the same 3,000 pairs. The smallest student also differs in model generation. | 200 notes from 200 case families. We reserved another 60 notes for development. The blind audit used 60 of the 200 test notes. |
| Choose the checkpoint | The 2B and 4B finalists each trained on 3,000, 7,000 and 10,000 pairs. The 3,000-pair jobs were rerun for this phase. | 100 fresh notes from 100 families, with 25 notes per source. A new blind audit used 15 notes per source, or 60 of the 100. |

### How we built the training sets

The first 3,000 pairs contained **1,157 MedDeID, 851 MTS-Dialog, 571 Synthetic Hospital, 246 SimSUM, 172 Synthea and 3 ACI-Bench** notes. GLM wrote a new handover for each selected note. We checked the paragraph format, citation IDs and numerical values, then used GPT-OSS-120B to screen the draft against the source for omissions and unsupported claims. The final set contained 2,546 first-pass targets, 276 revised targets and 178 approved reserve cases. Two failed labeling batches required recovery on the original inputs. [Dataset composition](results/dataset-composition.json) · [Sources, screening and attribution](../../study/narrative/README.md)

![Source composition of the 3,000-pair training upload, the original 200-note test and its 60-note audit subset](results/dataset-composition.svg)

The larger sets kept every earlier training pair and appended screened cases. The 3,000-, 7,000- and 10,000-pair sets contained 3,000, 6,069 and 8,290 distinct case families. Some families contributed multiple encounters. For the fresh holdout, we compared all 9,500 expansion candidates with all 100 test cases and found no exact-note, qualifying near-text or family matches. [Training sets and dataset IDs](results/scale-datasets.json) · [Overlap checks](../../study/narrative/scaling/source-bank.json)

The first test included 80 MTS-Dialog, 51 Synthetic Hospital, 39 Synthea and 30 MedDeID notes. The fresh test gave those four sources equal weight. Both audit subsets were locked before viewing the model outputs. The technical appendix describes earlier training-note reuse and how the evaluation references were checked. [Initial test composition](results/dataset-composition.json) · [Fresh holdout protocol](../../study/narrative/scaling/protocol.md)

## Training and evaluation

**Training.** The student learned to predict the teacher’s handover, including its citations, from the original numbered note. Distil used supervised fine-tuning (SFT) with a LoRA adapter for two epochs, a learning rate of 0.0002, one example per device batch and 16 gradient-accumulation steps. The released adapter has rank 64. The optional GRPO reinforcement-learning stage stayed disabled. [Training configuration](../../study/narrative/config.yaml) · [Selected checkpoint](results/scale-checkpoint.json) · [Distil training settings](https://www.distillabs.ai/docs/reference/config/#tuning)

**Evaluation.** We asked three questions about each draft.

| Question | Measure | How to read it |
| --- | --- | --- |
| Does the draft agree with the reference handover? | GLM 5.3 Low Thinking scored the draft against the approved reference. We report the mean as a percentage. | 96.88% is a mean judge score. Individual handovers can receive partial credit. |
| Can the app display the draft and its evidence? | The app checked the paragraph structure, excerpt IDs and whether numeric literals appeared in the cited excerpts. | A draft can pass these checks and still attribute a fact to the wrong person. |
| Does the handover preserve the source? | Kimi K3.1 Pro inventoried facts from the note, then graded eligible drafts with model identities hidden. | A strict pass required coherent prose, preservation of every inventoried critical fact, zero material unsupported claims and fully supported paragraph citations. Unusable drafts stayed in the denominator. |

We ranked models first by the fewest cases with a critical error or an unusable draft, then by the most strict source passes, then by smaller model size. This rule was set before the comparison. Distil supplied aggregate base scores for each run. Its original per-case exports covered the teacher and tuned students. [Evaluation protocol](../../study/narrative/evaluation/README.md) · [Selection rule](../../study/narrative/scaling/protocol.md)

## Results

### What fine-tuning changed on the 200-note test

The initial 4B student scored **95.695%**, up from **55.710%** for its base. The first teacher run scored 95.69% and a repeat on the same notes scored 96.21%. Comparing the tuned 4B with the first teacher note by note gave a mean difference of +0.005 percentage points and a paired 95% interval of −1.835 to +2.095 points. In the tables, *pp* means percentage points and *app-admissible* means the draft passed the app checks. [Native scores](results/native-scores.json) · [Paired intervals](results/paired-intervals.json)

| Student | Base judge | Tuned judge | Gain, pp | Tuned minus first teacher, pp | App-admissible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 24.715% | 76.170% | +51.455 | −19.520 | 187/200 |
| Qwen3.5-0.8B | 0.640% | 72.645% | +72.005 | −23.045 | 170/200 |
| Qwen3.5-2B | 12.1325% | 82.635% | +70.5025 | −13.055 | 175/200 |
| Qwen3.5-4B | 55.710% | 95.695% | +39.985 | +0.005 | 198/200 |

![Reference-based judge scores before and after fine-tuning, with the teacher’s two-run range](results/native-scores.svg)

The blind audit gave a different view of the same models. Qwen3.5-4B had eight critical-error or unusable cases, followed by Qwen3.5-2B with 26. Those two sizes advanced. Kimi graded 259 of 300 drafts. The other 41 failed the app checks. For the teacher, 16 unusable drafts contributed to its 22 combined errors. [Initial blind audit](results/audit-summary.json)

| Model | Adjudicated | Unusable drafts | Critical-error cases among adjudicated | Critical error or unusable | Strict passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLM 5.3 High Thinking | 44 | 16 | 6/44 | 22/60 | 31/60 |
| Qwen3-0.6B | 56 | 4 | 33/56 | 37/60 | 13/60 |
| Qwen3.5-0.8B | 48 | 12 | 28/48 | 40/60 | 16/60 |
| Qwen3.5-2B | 51 | 9 | 17/51 | 26/60 | 27/60 |
| Qwen3.5-4B | 60 | 0 | 8/60 | 8/60 | 49/60 |

![Strict passes for the teacher and four students on the 60-note subset of the original 200-note test](results/source-grounded-pass.svg)

### The 3,000, 7,000 and 10,000-example comparison

On the fresh 100 notes, increasing the training set from 3,000 to 10,000 pairs improved 2B’s mean reference score by **8.85 percentage points** (paired 95% interval +3.56 to +14.41). For 4B the change was **+0.34 points** (−0.57 to +1.23). Distil evaluated the base separately in each job, which is why the base scores differ across rows for the same architecture. [Native results](results/scale-native.json) · [Paired intervals and per-source results](results/scale-paired-intervals.json)

| Model | Training pairs | Base reference score | Model reference score | Gain, pp | App-admissible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 3,000 | 8.46% | 82.42% | +73.96 | 92/100 |
| Qwen3.5-2B | 7,000 | 7.31% | 87.12% | +79.81 | 87/100 |
| Qwen3.5-2B | 10,000 | 7.39% | 91.27% | +83.88 | 93/100 |
| Qwen3.5-4B | 3,000 | 50.19% | 96.88% | +46.69 | 99/100 |
| Qwen3.5-4B | 7,000 | 55.54% | 97.09% | +41.55 | 98/100 |
| Qwen3.5-4B | 10,000 | 57.155% | 97.22% | +40.065 | 96/100 |
| GLM 5.3 High Thinking | | | 96.32% | | 76/100 |

MTS-Dialog was the lowest-scoring source for both 10,000-pair models. Across its 25 notes, the 2B scored 81.64% and the 4B scored 94.08%. On the 25 Synthetic Hospital notes they scored 95.60% and 98.68%, respectively. [Scores by source](results/scale-paired-intervals.json)

![Reference scores for the two finalists and the teacher across four held-out sources](results/scale-by-source.svg)

### Why the 3,000-example 4B checkpoint won

The selected 4B produced **99/100 app-admissible handovers**. All 60 of its audited drafts could be graded. Of those, 52 met every strict-pass criterion. Two omitted a critical fact and four contained a material unsupported claim. In one MedDeID case, the teacher preserved that the patient had used a prescribed inhaler inconsistently in recent weeks. The student left that out. [Checkpoint selection](results/scale-selection.json) · [Blinded audit and errors](results/scale-audit-summary.json)

| Model | Training pairs | Strict passes | Confirmed critical-error cases | Unusable drafts | Critical error or unusable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 3,000 | 52/60 | 6/60 | 0/60 | 6/60 |
| Qwen3.5-4B | 7,000 | 47/60 | 9/60 | 0/60 | 9/60 |
| Qwen3.5-4B | 10,000 | 45/60 | 11/58 | 2/60 | 13/60 |
| Qwen3.5-2B | 3,000 | 20/60 | 18/53 | 7/60 | 25/60 |
| Qwen3.5-2B | 7,000 | 31/60 | 12/50 | 10/60 | 22/60 |
| Qwen3.5-2B | 10,000 | 31/60 | 17/56 | 4/60 | 21/60 |
| GLM 5.3 High Thinking | | 36/60 | 2/47 | 13/60 | 15/60 |

The denominator for confirmed errors is the number of drafts the reviewer could grade. The combined measure counts critical errors and unusable drafts across all 60 notes per model. The six students and the teacher produced 420 drafts on these notes. Of those, 384 received a source verdict and 36 were unusable. The 10,000-pair 4B earned the highest reference score, but the 3,000-pair 4B had fewer critical-error or unusable cases, six versus 13. [Selection record](results/scale-selection.json)

![Reference judge scores and blinded source-review outcomes at all three training sizes](results/scale-comparison.svg)

## The same note before and after fine-tuning

We took the shortest note from each of the four sources in the locked 60-note audit, with case ID as the tiebreaker. We chose the cases before generating the new base answers. Every model received the same system prompt and the same numbered excerpts for a given case. Each cell below quotes a short span verbatim. [Read the four complete notes and all twelve outputs](example-handovers.md)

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

## Discussion and limitations

For this handover task, the audit changed which model we released. A reference score can reward a fluent paraphrase even when a small wording change alters the clinical history. The wellness example shows the practical consequence. The student produced readable prose with valid citations and extended “continuing” to a care plan whose status the note left open. A receiving clinician still needs the source beside the draft.

- **Clinical validity.** Both references and source reviews used AI. Kimi also produced the fact inventory it used for grading. An independent clinician review on fresh cases is needed to establish which omissions or additions change a handover in practice.
- **Generalization.** The 100-note set informed checkpoint selection. Each training size used one run per architecture. The source mix and number of optimizer steps changed with dataset size. A new test set and repeated training runs would show how consistently the 3,000-pair 4B keeps its lead.
- **Deployment.** The published laptop measurements belong to the separate 18,319-pair structured-handover checkpoint. Latency and peak RAM for the released prose adapter still need to be measured on the target laptop. [Earlier laptop study](../article.md) · [Public adapter and setup](../../../model/README.md)

## Technical appendix

### Training objective and loss curves

Given a numbered note $x$ and accepted teacher response tokens $y_1,\ldots,y_T$, supervised fine-tuning minimizes next-token cross-entropy over the response.

$$
\mathcal{L}(\theta) = -\sum_{t=1}^{T}\log p_\theta(y_t\mid x,y_{<t}).
$$

The four completed training runs each logged 94 loss points. The 4B loss fell from 0.516 to 0.152 on the successful attempt. Its first attempt finished two epochs and was interrupted during base evaluation. The worker restarted training, and the exported log also contained a duplicate transcript. The figure traces each actual attempt once. The logs show label construction for 3,000 inputs and a tokenization stage. They do not expose post-tokenization row counts or truncations. [Recorded losses and attempts](results/training-loss.json) · [Distil training workflow](https://www.distillabs.ai/docs/build/model-training/)

![Logged SFT loss over two epochs, including the interrupted first 4B attempt](results/training-loss.svg)

Both finalists completed two epochs at all three dataset sizes. Distil quoted $15.263100 for the six scaling trainings combined. The ledger records the quote and observed balance change separately from the other study stages. [3,000-pair loss curves](results/scale-loss-3000.svg) · [7,000-pair curves](results/scale-loss-7000.svg) · [10,000-pair curves](results/scale-loss-10000.svg) · [Evidence ledger](evidence-ledger.md)

### Training labels and reference quality

Of the first 3,000 candidate labels, 2,839 matched the exact inputs and passed the mechanical checks before independent review and targeted relabeling. The final training set reused 1,444 notes and 400 additional case families from an earlier structured-handover experiment, each with a new prose target. The remaining 1,156 had no historical note or family match. The expanded candidate bank contained 9,500 notes from 7,361 families. [Training composition](results/dataset-composition.json) · [Expansion sources](../../study/narrative/scaling/source-bank.json)

For the first test and development sets, GPT-OSS reviewed all 260 reference candidates. A second check examined 44 flagged or unusable reviews, edited 35 drafts and cleared 14 flags. The first audit inventoried 971 facts, of which 560 were critical. For the fresh 100-note holdout, GPT-OSS accepted 90 references on first review, flagged four and returned six replies with unverified IDs. Across the mechanical and source-review stages, 40 references received a documented local AI edit. The fresh audit inventory contained 935 facts, including 576 marked critical. [Reference review](evidence-ledger.md) · [First audit](results/audit-summary.json) · [Fresh audit](results/scale-audit-summary.json)

A targeted check found unsupported patient gender attribution in 30 of 192 sampled teacher drafts. GPT-OSS had approved 26 of them. In a separate 48-case calibration, a Kimi reviewer caught 22 of 30 confirmed positives missed by a narrower wording check. The adoption threshold was 24. The expanded training set used the general review and narrow wording check. [Attribution audit and calibration](../../study/narrative/scaling/attribution.md)

### Teacher variation and citation failures

The first two teacher runs returned different text on all 200 notes. The repeat scored higher on 41, lower on 49 and the same on 110. Each run produced 159/200 app-admissible drafts. The other 41 averaged over 96% on the reference judge in both runs. In a separate diagnostic, restoring ISO dates already present in cited excerpts made 25 first-run and 26 repeat-run drafts pass the mechanical checks. The main tables use each model’s original wording. [Teacher runs and date checks](results/teacher-baseline.json)

On the first 60-note audit, the tuned 4B alone earned a strict pass on 22 cases, the teacher alone on four, and both on 27. Neither passed seven. One example shows how an omission can survive a citation check. The source asked whether a night-time cough **had improved** and whether the patient still needed alginate. Both models cited the right excerpt, but the student kept the medication question and omitted the comparison with the earlier cough. [Audit counts](results/audit-summary.json) · [Errors by clinical distinction](results/critical-error-distinctions.svg) · [Errors by source](results/audit-by-source.svg) · [MedDeID source details](../../study/narrative/sources/README.md)

### Separate actor-dialogue panel

On a separate 20-case Google AMIE actor-dialogue panel, 18 teacher drafts passed the mechanical checks. Both remaining drafts wrote a documented numeric rating in words and used unsupported male pronouns. Only the teacher was evaluated on this panel. [AMIE panel and attribution](../../study/narrative/sources/frontier-external/README.md) · [Evidence ledger](evidence-ledger.md)

### Reproducing the comparisons

The study repository includes the prompt, training settings, source revisions, audit rubric, split hashes, per-run aggregate results and figure inputs. The paired intervals use 10,000 resamples of case families within source and describe variability across cases conditional on the observed generations and judgments. The base-to-tuned comparisons, failure examples and logged loss curves follow the reporting approach of Together AI’s distillation study. [Training and data guide](../../study/narrative/README.md) · [Evaluation commands](../../study/narrative/evaluation/README.md) · [Figure plan](chart-plan.md) · [Together AI’s experimental report](https://www.together.ai/blog/distilling-kimi-into-qwen)
