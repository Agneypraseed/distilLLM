# Does a broader training set improve clinical handovers?

The earlier Qwen3.5-4B runs give us a reason to test data composition. The checkpoint trained on 10,000 synthetic pairs scored 2.40 percentage points below the separately trained 7,000-row checkpoint on the original 300 cases and 1.45 points above it on the fresh 100. Both paired intervals spanned zero. The expanded study adds independently published note styles and tests the marginal value of generating additional cases from those styles. [Earlier matched results](article.md)

## Three Qwen3.5-4B training sets

| Training set | Examples |
| --- | --- |
| Original | 10,000 GLM-generated input–handover pairs retained from the scaling study |
| Public mix | 18,319 pairs, including 8,319 new GLM-labeled notes from four published sources |
| Public mix with GLM augmentation | 19,843 pairs, including 1,524 additional GLM-generated notes and handovers seeded only from training families |

All three use the same seven-section task, two training epochs, a learning rate of 0.0002, and the same 585 evaluation notes. The original configuration used a per-device batch of four with four gradient-accumulation steps. On the 128 longest available training pairs, that configuration exhausted a 79.18 GiB cloud GPU. We selected a per-device batch of one and 16 accumulation steps for a second capacity check. Both configurations accumulate 16 examples per device per optimizer update. We kept the long pairs intact. [Original dataset configuration](../study/dataset-4b.yaml) · [Revised Qwen3.5-4B training configuration](../study/final-4b.yaml) · [Distil memory-check workflow](https://www.distillabs.ai/docs/build/model-training/)

Repeating the original-data run lets us score those training data on all eight sources. Its checkpoint is distinct from the historical 10,000-row checkpoint. Rows and update counts both increase across these comparisons. Replicated training seeds and a matched-size sampling control would be needed to estimate the effects of sample count and composition separately.

## What the public sources add

| Source | Eligible training inputs before teacher labeling | Reserved evaluation notes | Relevant distinction |
| --- | ---: | ---: | --- |
| SimSUM | 1,876 | 35 | Simulated respiratory encounters, with one rendering per case, a maximum of 20 notes per training profile, and disjoint evaluation profiles |
| Microsoft MTS-Dialog | 899 | 50 | De-identified clinical note sections from the official training fold, with evaluation split equally between the two official test folds |
| MedDeID | 6,462 | 50 | Synthetic UK and US clinic, referral, emergency, discharge, nursing and laboratory notes with annotated identifiers removed |
| Synthetic Hospital | 3,534 | 50 | Simulated encounters from 800 official training patients and a separate 50-patient sample from the public evaluation split |
| **Total** | **12,771** | **185** | **8,512 training groups** |

SimSUM's 10,000 published records include related scenarios. Both renderings of a scenario and all cases in a reserved clinical profile stayed together. For MTS-Dialog we used only the note sections. Two initially labeled training sections appeared in the publisher's validation set and were excluded. [SimSUM data card](https://huggingface.co/datasets/prabaey/simsum) · [MTS-Dialog paper](https://aclanthology.org/2023.eacl-main.168/)

MedDeID's development release contains 6,700 synthetic notes. Its separate benchmark was left untouched. The 50 study evaluation notes represent 25 UK and 25 US cases across six document types. The preprocessing preserved ages, clinical event timing and clinical units, while excluding 171 notes for residual identifier patterns and 17 for insufficient clinical content. [MedDeID data card](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus)

Synthetic Hospital supplied the encounter text only. The extraction removed provider and administrative date headers, kept patient families within their official splits, and removed five training near-duplicates. Its authors release the training split for research and exclude clinical decision-making from the dataset's intended uses. The MIT license covers the repository code. [Synthetic Hospital v1.3 data card](https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/DATA_CARD.md) · [Release and attribution](https://github.com/sparkcpark/synthetic_hospital/releases/tag/v1.3)

The Google MedGemma report documents public, licensed and synthetic medical data in a different training program. Provenance for our four source corpora comes from their own releases. MIMIC-IV-Note is another relevant collection of actual hospital records. PhysioNet requires credentialing, training and a signed data-use agreement to access it. This study used the four listed sources. [Google MedGemma report](https://arxiv.org/abs/2507.05201) · [PhysioNet access terms](https://physionet.org/content/mimic-iv-note/2.2/)

## Evaluation and reporting

The established 400 notes cover ACI-BENCH (200), synthetic clinical distinctions (100), PriMock57 (50) and NHS England Silver (50). The 185 new notes measure performance on each added source. Each train and test note was screened for normalized exact matches and word-trigram Jaccard similarity of at least 0.8. Where available, patient, encounter and generating-profile identifiers provide an additional split boundary. [Data assembly](../study/expanded_mix.py) · [Earlier holdout provenance](../study/scale-holdout/README.md)

For every checkpoint, we recorded the native GLM grade and its source-specific means, paired changes with denominators and uncertainty intervals, JSON validity, and the numeric loss trace from the Distil worker. We fixed a separate source-first audit panel before viewing predictions. It includes 20 synthetic challenge cases and 40 published cases across the other seven sources. The earlier Opus audit identified a source-supported medication status that the GLM reference graded incorrectly. That motivated the fixed evidence-linked critical facts for the independent audit. [Expanded results](article.md#what-the-public-notes-and-extra-synthetic-cases-changed) · [Earlier judge disagreement](evidence-ledger.md#independent-source-first-regrade) · [Together AI's retained-capability comparison](https://www.together.ai/blog/distilling-kimi-into-qwen)

We average both GLM teacher repetitions for native scores. We designated `glm-reference-1` as the single model output for the four-arm blinded audit before inspecting either repetition's predictions. The split checks establish separation inside this experiment. Prior exposure of the pretrained models to a published dataset is unknown.

The original 400 cases had already informed the choice of Qwen3.5-4B and the earlier training-size comparison. We report them as a reused benchmark. The 185 additional cases came from source groups held out during data assembly. Their inputs and references froze before the expanded training submissions. Reporting both groups preserves the distinction between performance on familiar benchmark styles and performance on the added material.

## Augmentation from reviewed examples

We selected 32 training examples from distinct source groups, eight from each added corpus, after checking their handovers against the notes. The revised generator preview returned 172 new pairs in addition to 32 seed copies, and 123 of the new pairs passed the local checks. Both previews were excluded from training. Production job `69023bfa-a972-47da-9079-9208d9bedb4f` requested 5,000 candidates at a quoted $50.240620 and returned 5,034 new pairs. The local screen retained 3,746, GPT-OSS review with confirmed exclusions retained 2,820, and the Qwen second review retained 1,533. A final source check removed nine additional definite errors. All 1,524 remaining pairs passed the merge checks and extended the public mix to 19,843. [Accepted source counts and screening evidence](results/expanded-data.json)

## Initial quotes and earlier proposal

Distil showed $190.456072 in prepaid credit when this phase began. The first two GLM labeling quotes were $2.601986 for 1,200 training candidates and $0.127160 for 85 diagnostic notes. The remaining SimSUM/MTS batch, the two 128-case label previews, and the two 50-case diagnostic batches together were quoted at $6.273391. The remaining MedDeID and Synthetic Hospital batches were separately quoted at $37.558032 and $27.418960. A quote is recorded when the service prices a job. Changes in the account balance are recorded separately. [Distil billing](https://www.distillabs.ai/docs/getting-started/billing/)

An earlier preflight proposed replacing 1,000 of the original pairs, targeting 650 SimSUM and 350 MTS-Dialog examples. It projected $4.66 using the first two labeling quotes and a $1.9294305 training price from a previous 10,000-row job. The expanded experiment above retains all 10,000 original pairs.
