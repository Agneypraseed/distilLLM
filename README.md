# Offline Clinical Handover Assistant

At shift change, “ECG ordered” and “ECG normal” tell the next clinician very different things. This app turns a de-identified English note into a handover draft on a laptop. The clinician can read the report, open the exact excerpts cited for each paragraph, and check a table of symptoms, history, observations, medications, allergies, uncertainty and missing information.

Built for the **Distil Labs Going Offline track** at Big Berlin Hack. Distil Labs trained the Qwen students. Optional Google Gemini tools explain the finished handover in six languages, read it aloud, and look up nearby facilities.

**[Try the public Qwen3.5-4B model](model/README.md)** · **[Run the Windows demo](#run-on-windows)** · **[Read the research blog and charts](clinical-handover/research-writeup/narrative-study/article.md)**

![The offline app shows the source note beside its handover. The draft preserves denied chest pain, BP 108/68, and the pending ECG.](docs/handover-demo.png)

*Recorded on the CPU laptop with the 18,319-pair demo checkpoint. The screenshot shows the prose view. The current app also displays the seven-section findings table below it.*

## Partner technologies

| Partner | What it does | Where to check |
| --- | --- | --- |
| Distil Labs | Runs teacher labeling, Qwen fine-tuning, and base and tuned evaluation. The selected 4B model writes handover paragraphs with source citations. | [Released model](model/README.md) · [Training and evaluation](clinical-handover/study/narrative/README.md) |
| Google DeepMind / Gemini | Explains a handover, synthesizes the explanation as speech, and uses Google Maps grounding to find hospitals or clinics in a chosen area. Each online action requires an explicit user choice. | [Online tools, models and measured examples](clinical-handover/offline/README.md#optional-online-tools) |

## Model and results

**The released model is Qwen3.5-4B trained on 3,000 source-cited handovers.** It passed blinded source review on 52 of 60 notes. It made a critical error on six, including one handover that omitted inconsistent use of a prescribed inhaler. Each draft needs review against the original note. [Model card and download](model/README.md) · [Audited errors](clinical-handover/research-writeup/narrative-study/article.md#why-the-3000-example-4b-checkpoint-won)

We screened four Qwen sizes from 0.6B to 4B, then trained the two finalists at three dataset sizes. The final cloud comparison used the same 100 new notes for all six runs. Distil’s GLM judge scored agreement with a reference. Kimi K3.1 Pro checked a locked subset of 60 drafts against the source, with model identities hidden.

| Qwen3.5-4B training pairs | Base reference score | Tuned reference score | Strict source passes | Critical error or unusable draft |
| ---: | ---: | ---: | ---: | ---: |
| **3,000** | **50.19%** | **96.88%** | **52/60** | **6/60** |
| 7,000 | 55.54% | 97.09% | 47/60 | 9/60 |
| 10,000 | 57.155% | 97.22% | 45/60 | 13/60 |

Distil scored the untrained base separately in each job and returned aggregate base scores. The writing teacher, GLM 5.3 High Thinking, scored **96.32%** on the 100 references. Its drafts passed the strict review on **36/60** notes, with **13/60** unusable. We chose the 3,000-pair student because it had the fewest critical errors or unusable drafts. The results are from AI judges. Clinical validation remains open. [Full comparison and training curves](clinical-handover/research-writeup/narrative-study/article.md) · [Underlying results](clinical-handover/research-writeup/narrative-study/results/)

![Cloud reference scores and blinded source-review outcomes for both Qwen sizes at 3,000, 7,000 and 10,000 training pairs](clinical-handover/research-writeup/narrative-study/results/scale-comparison.svg)

Read the teacher, base Qwen and fine-tuned Qwen on the same four notes. Each case includes the original note and the exact wording each model returned. [Compare the handovers](clinical-handover/research-writeup/narrative-study/article.md#the-same-note-before-and-after-fine-tuning)

## What to try in the demo

Choose **Load example**, then **Generate handover**. Open **Review source excerpts** to check the model’s wording. These are details to look for in the draft.

| Built-in example | What to check against the note |
| --- | --- |
| Dizziness and pending ECG | The patient denies chest pain. BP is 108/68. The ECG was ordered and its result is pending. |
| Family history and stopped medication | The father has diabetes. The patient stopped hydrochlorothiazide last month and is unsure when she last took iron. Standing BP was unrecorded. |
| Documented urgent hospital referral | The scan found a mass and the clinician arranged an urgent referral. Malignancy was still suspected at referral. |

## How it works

The app numbers excerpts from the original note. The local model writes one to three paragraphs and returns each paragraph’s supporting excerpt IDs. The app displays the prose and lets the reader inspect those excerpts. It checks citation indices and numeric literals. A second local pass reads the same note to fill the findings table. [Use case](use-case.md) · [Narrative checks](clinical-handover/offline/narrative.py)

**Two checkpoints serve different purposes.** The public adapter learned to write cited prose. The default Windows demo uses a separate 4B checkpoint trained on **18,319 structured handovers** for both the draft and the findings table. Its structured reference score rose from **47.34% to 84.84%** on 585 notes. An independent judge found critical errors on **38/60** audited cases. An internal six-note development check of its prose had **4/6** strict passes. [Structured study and charts](clinical-handover/research-writeup/article.md) · [Prose check](clinical-handover/research-writeup/results/offline-narrative-smoke.json)

## Run on Windows

On a prepared laptop, launch from the repository root and keep the terminal open.

```powershell
.\clinical-handover\offline\start.cmd
```

Open the [local workspace](http://127.0.0.1:8320/). The prompts load automatically. The source note, narrative and findings stay on the laptop throughout the offline workflow.

For a **fresh Windows demo installation**, use Windows x64, Python 3.12, an authorized copy of the 18,319-pair Q4_K_M GGUF and the llama.cpp b11669 Windows CPU ZIP. Supply the paths to those two files, then run the launcher above.

```powershell
python .\clinical-handover\offline\setup.py --model "E:\handover\clinical-handover-qwen3.5-4b-18319-Q4_K_M.gguf" --runtime-zip "E:\handover\llama-b11669-bin-win-cpu-x64.zip"
python .\clinical-handover\offline\setup.py --verify
```

**Starting from a public clone?** The public release contains the narrative adapter. You can try it independently with its Qwen base and bundled client. The two-panel Windows installation also requires the separate findings GGUF. [Public model quickstart](model/README.md#try-the-released-model) · [Windows setup and checksums](clinical-handover/offline/README.md#prepare-another-authorized-windows-laptop)

## Measured laptop performance

The **18,319-pair demo checkpoint** ran on Windows 11 with an AMD Ryzen 5 5500U (6 cores, 12 logical processors), 16 GiB RAM and no dedicated GPU. llama.cpp used six CPU threads and a 4,096-token context.

| Structured handover benchmark | Measured value |
| --- | ---: |
| Q4_K_M model file | 2.52 GiB |
| Startup to server ready | 5.74 s |
| Median time to first visible token | 15.35 s |
| Median request time | 37.32 s (34.08–42.86 s) |
| Median generation rate | 9.75 tokens/s |
| Peak server process working set | 4.55 GiB |

The benchmark covered six requests across three notes. In a separate app run, the dizziness example took **34.5 s** for both the narrative and the findings. The released 3,000-pair adapter has cloud evaluation results only. [Laptop measurements](clinical-handover/research-writeup/results/offline-cpu.json) · [Demo model card](clinical-handover/offline/MODEL_CARD.md)

## Optional Gemini audio and facility lookup

Set `GEMINI_API_KEY` in the checkout’s local `.env`. After generation, open **Optional online tools**, choose English, German, French, Spanish, Italian or Hindi, and confirm sharing the de-identified draft and findings. Gemini 3.8 Flash writes an explanation and Gemini 3.8 Flash TTS reads it aloud. The source note and cited excerpts stay on the device. For a facility lookup, share a town, postcode or approximate device location to see places with Google Maps source links. [Setup, data sharing and model checks](clinical-handover/offline/README.md#optional-online-tools)

## Data and licenses

The **MIT License** covers our original application code, study tools and accompanying documentation. The model weights, source datasets, third-party excerpts and inherited Distil hackathon materials retain their own terms. The adapter’s bundled Distil license covers noncommercial prototyping and research in the U.S. and EEA. Contact Distil Labs at `contact@distillabs.ai` for commercial deployment. [MIT license](LICENSE) · [Model licenses](model/README.md#licenses) · [Dataset notices](clinical-handover/offline/licenses/NOTICE.md#training-source-notices) · [Additional study sources](clinical-handover/study/narrative/sources/README.md)
