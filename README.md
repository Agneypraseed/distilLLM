# Offline Clinical Handover Assistant

Turn an English clinical note into a draft for the clinician taking over care. The app runs a specialized **Qwen3.5-4B** on a laptop. Enter one note to see a model-written report, the source excerpts cited for each paragraph, and a seven-section table of structured findings. Both generations use the original note and run locally. [Use case](use-case.md) · [Model card](clinical-handover/offline/MODEL_CARD.md)

## Run on Windows

On a prepared laptop, run this command from the repository root or double-click `clinical-handover\offline\start.cmd`.

```powershell
.\clinical-handover\offline\start.cmd
```

Choose **Load example** or paste a de-identified English note, then select **Generate handover**. Read the narrative, open **Review source excerpts** to check its claims, and review the structured findings below. Leave the terminal open while using the app. [Local workspace](http://127.0.0.1:8320/)

For a first installation, use Windows x64, Python 3.12, a separately authorized copy of the tuned GGUF, and the official llama.cpp b11669 Windows CPU ZIP. Supply the paths to your two local files, verify them, then run the launcher above.

```powershell
python .\clinical-handover\offline\setup.py --model "E:\handover\clinical-handover-qwen3.5-4b-18319-Q4_K_M.gguf" --runtime-zip "E:\handover\llama-b11669-bin-win-cpu-x64.zip"
python .\clinical-handover\offline\setup.py --verify
```

Setup and inference can both run offline once these files are on the machine. [Setup guide and runtime source](clinical-handover/offline/README.md) · [Artifact checksums](clinical-handover/offline/release-manifest.json)

## Optional Gemini audio and facility lookup

Put `GEMINI_API_KEY` in the checkout’s local `.env` to enable the online tools. Generate a handover and open **Optional online tools** below the findings. Choose German, French, English, Spanish, Italian or Hindi. Confirm sharing the de-identified handover and findings, select **Generate explanation**, then **Generate audio**. The player reads the displayed explanation aloud using Gemini 3.8 Flash TTS. Each action shows the model it uses.

To look up a facility, choose **Hospital** or **Clinic**, enter a town or postcode or select **Use device location**, then choose **Find facilities**. Gemini uses the same key to search Google Maps. The app shows the returned place names and their source links. Only the chosen area or approximate coordinates and facility type are shared for this search. [Setup, model choices and data handling](clinical-handover/offline/README.md#optional-online-tools)

## Model and results

We post-trained Qwen3.5-4B in Distil Labs on **18,319 note-to-structured-handover pairs** using GLM 5.3 Low Thinking as the teacher. On 585 held-out notes, the reference-based judge score rose from **47.34%** for the original Qwen to **84.84%** for the tuned model. In a separate blinded audit against the source notes, Kimi flagged critical errors in **38/60** tuned handovers. [Research report and charts](clinical-handover/research-writeup/article.md) · [Independent audit](clinical-handover/research-writeup/results/expanded-independent-audit.json)

The app prompts the same checkpoint to write prose. In an internal AI review of six synthetic development notes, **4/6** narratives met every criterion. Two reports omitted who had recorded a fact. [Narrative review](clinical-handover/research-writeup/results/offline-narrative-smoke.json)

### Training directly on handover prose

GLM 5.3 High Thinking supplied source-cited prose targets for four Qwen students, from 0.6B to 4B. All four used the same 3,000 screened examples and 200 held-out notes. Qwen3.5-4B and Qwen3.5-2B advanced to a matched cloud comparison at 3,000, 7,000 and 10,000 examples. The fresh test includes Microsoft MTS-Dialog, MedDeID, Synthetic Hospital and MITRE Synthea notes. The laptop measurements below apply to the separately trained 18,319-pair model used by the demo app. [Narrative study and figures](clinical-handover/research-writeup/narrative-study/article.md) · [Datasets and reproduction](clinical-handover/study/narrative/README.md)

**The 3,000-example Qwen3.5-4B won the narrative study.** It passed the blinded source review on 52 of 60 notes, with six critical-error cases and all 60 drafts admissible. Distil’s reference judge scored it at 96.88% across 100 fresh notes. The 10,000-example 4B scored 97.22% on that judge and passed the source review on 45 of 60 notes. [Verified cloud results](clinical-handover/research-writeup/narrative-study/article.md#why-the-3000-example-4b-checkpoint-won) · [Checkpoint download for users with Distil job access](clinical-handover/study/narrative/README.md#download-the-selected-adapter)

## Measured laptop performance

The benchmark ran on **Windows 11**, an **AMD Ryzen 5 5500U** with **6 cores and 12 logical processors**, and **16 GiB RAM**. Inference used six CPU threads and a 4,096-token context. The laptop has no dedicated GPU.

| Structured handover benchmark | Measured value |
| --- | --- |
| Quantized model file | 2.52 GiB, Q4_K_M |
| Startup to server ready | 5.74 s |
| Median time to first visible token | 15.35 s |
| Median request time | 37.32 s (34.08–42.86 s) |
| Median generation rate | 9.75 tokens/s |
| Peak server process working set | 4.55 GiB |

The table covers six structured requests on three synthetic notes, each submitted twice. In a separate app demonstration, the 84-character **Dizziness and pending ECG** example produced both the narrative and the seven-row table in **34.5 s**. That figure is one end-to-end observation. [Structured benchmark measurements](clinical-handover/research-writeup/results/offline-cpu.json)
