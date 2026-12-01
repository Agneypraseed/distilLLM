# Offline Clinical Handover Assistant

## Checkpoint and availability

This card describes the **18,319-pair public-mix Qwen3.5-4B checkpoint**, the middle training arm in the expanded study. Its supervised targets encoded symptoms, history, observations, medications, allergies, uncertainty and missing information in seven JSON sections. The local app also prompts the same checkpoint to write handover paragraphs with source references. All report prose comes from the model. A subsequent study trained a separate checkpoint directly on cited prose. [Public narrative adapter](../../model/README.md) · [Narrative study results](../research-writeup/narrative-study/article.md)

This repository supplies the runnable app, an offline installer and a checksum manifest. It uses a separately authorized GGUF. The research owner keeps the original adapter and a local copy of the merged model. Internal recovery copies are distinct from a release to other users. The license in this job's downloaded archive and Distil's posted terms differ on third-party distribution. External distribution of the tuned weights depends on which agreement governs the job and its intended recipients. [Run the app](README.md) · [License and provenance notice](licenses/NOTICE.md) · [Distil hackathon track](https://www.distillabs.ai/hackathons/) · [Distil terms](https://www.distillabs.ai/terms-and-conditions/)

| Artifact | Provenance |
| --- | --- |
| Qwen base used for conversion | `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Distil training | `dfb17e63-6bdd-4f6f-887b-fd372a81ae2b` on dataset `d661e384-4e2a-45cd-ab58-fa802f5bc001`, using GLM 5.3 Low Thinking as the teacher |
| Native LoRA archive | 359,823,360 bytes. SHA-256 `4905267e1b2653b817bb0160fded89e9ae14683091f5362016b9bad7f098e0dd` |
| Local merged GGUF | Q4_K_M, 2,708,804,128 bytes (2.52 GiB). SHA-256 `3aea1d97b087d681b56c16a196576776d815cf050601fe97312626be3a8c5829` |

The exported adapter was merged into the pinned Qwen base and converted into a standalone text-inference GGUF. The six-request structured laptop benchmark used the training prompt and chat template, followed by one source note. Thinking and tools were disabled. The narrative workspace uses the same model and chat template, a separate report prompt and a grammar for paragraphs and references. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-4B) · [Checkpoint evidence](../research-writeup/results/expanded-public-mix-checkpoint.json) · [Structured prompt](../study/job_description.json) · [Narrative prompt](../study/narrative/job_description.json)

## Intended use

Use this checkpoint for research on source-grounded handover generation and local demonstrations with synthetic examples. The output is a draft for comparison with the input. This checkpoint has no validated role in diagnosis, triage, treatment, prescribing, patient monitoring or routine clinical care. Synthetic Hospital's data card also excludes clinical decision-making. [Research report](../research-writeup/article.md) · [Synthetic Hospital data card](https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/DATA_CARD.md#intended-use--limitations)

## Training data and privacy

The checkpoint combines the original 10,000 teacher-generated pairs with 8,319 screened pairs labeled by GLM from four published sources. The additional 1,524 GLM-generated pairs belong to the largest comparison arm. The source counts below reflect the final accepted training rows for this checkpoint. [Verified training composition](../research-writeup/results/expanded-data.json)

| Written source | Pairs | Data provenance |
| --- | ---: | --- |
| SimSUM | 768 | Simulated respiratory encounters. CC BY 4.0. [Pinned data card](https://huggingface.co/datasets/prabaey/simsum/blob/fc27d1bf701bcda21da58e8c1e5b028ec7cf8b53/README.md) |
| MTS-Dialog | 385 | Selected, screened note sections from published de-identified transcription examples. The companion dialogues were simulated. CC BY 4.0 applies to the published collection. [Paper](https://aclanthology.org/2023.eacl-main.168/) · [Collection license](https://github.com/microsoft/clinical_visit_note_summarization_corpus/blob/293e454917c562361409232f65e9d870a45af026/LICENSE) |
| MedDeID English | 3,887 | Synthetic notes from the development corpus. The pipeline used the publisher's spans to mask identifiers and reserved a separate holdout. CC BY 4.0. [Pinned data card](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/tree/ef7e791afe0485babbd15cfc8da4ede81c99577f) |
| Synthetic Hospital v1.3 | 3,279 | Observed encounter-note text from the publisher's training patients. The publisher permits sharing the released synthetic files and excludes clinical decision-making. [Pinned data card](https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/DATA_CARD.md) · [Author redistribution statement](https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/README.md#license--citation) |

The study used generated cases and published source material with screening and masking as documented. Public de-identified notes can still contain potentially identifying clinical details. This study did not measure memorization or re-identification risk. The laptop benchmark processed three frozen synthetic notes over loopback and saved local response records. Use synthetic notes in demonstrations and keep patient records out of the demo and its logs. [Source preparation](../study/expanded-sources/README.md) · [Distil terms on customer data](https://www.distillabs.ai/terms-and-conditions/)

## What was measured

| Evidence | Result for this checkpoint |
| --- | --- |
| Distil cloud evaluation, 585 held-out notes | 84.84% mean reference-based GLM judge score and 584/585 schema-valid responses before local conversion |
| Matched cloud comparison | +8.15 percentage points against the original 10,000-pair 4B control, paired 95% interval +5.99 to +10.37 points. GLM teacher repeats averaged 85.03%. |
| Blinded source audit, 60 notes | Kimi K3.1 Pro marked 22/60 as fully source-grounded and 38/60 as having at least one critical error, using 445 fixed facts per arm. |
| Actual offline smoke test | Three synthetic notes, two seeded passes each. All six responses met the seven-section schema. The two responses for each note matched byte for byte. |
| Inference-only narrative mode | The 4B wrote prose on six synthetic notes. Internal AI review found all 39 specified clinical facts present. Four of the six reports passed the strict rubric. Two lacked a required source attribution. [Narrative results](../research-writeup/results/offline-narrative-smoke.json) |
| Laptop runtime | Ryzen 5 5500U, 6 CPU threads, 4,096-token context, 16 GiB installed RAM. Startup to readiness 5.74 s. Median first visible token 15.35 s, end-to-end request 37.32 s and decode 9.75 tokens/s. Windows recorded 4.55 GiB in peak server-process working set. |

The cloud score measures agreement with stored handovers under an automated judge. The blinded audit was also automated and counted errors of omission, contradiction and unsupported content. The training comparison changes the corpus composition, row count and optimizer steps together, with one training run per arm. The offline test used llama.cpp b11669 and covers one hardware and decoding configuration on three notes. Clinical performance and the effect of quantization on the 585-note benchmark remain unmeasured. [Cloud evidence](../research-writeup/results/expanded-study.json) · [Independent audit](../research-writeup/results/expanded-independent-audit.json) · [Research report](../research-writeup/article.md) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b11669)

## Observed errors

- The rash handover preserved fever denial and family attribution. It omitted the child's normal eating and drinking and the source's statement that no medication was given.
- The breathlessness handover kept the current and stopped medications, completed ECG and pending BNP. It omitted the requested echocardiogram and who reported the snoring.
- The postoperative handover preserved measured haemoglobin, the uncollected urinalysis and the unavailable pregnancy result. It omitted the oral route of paracetamol and the rash reported with the documented penicillin allergy.

The three notes illustrate that valid structure can coexist with material omissions. Review source fidelity before using any experimental output. [Expanded audit methods and example](../research-writeup/article.md)
