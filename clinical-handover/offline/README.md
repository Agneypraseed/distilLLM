# Run the clinical handover workspace

The workspace shows the English source note beside a handover written by a local model in connected clinical prose. Below the handover, a seven-section table lists findings extracted from the note. By default, the 18,319-pair Qwen3.5-4B checkpoint performs both tasks through llama.cpp on the CPU. The instructions, examples, scripts and styles all load locally.

## Start on a prepared laptop

Double-click `start.cmd` in this directory, or run the following from the repository root.

```powershell
.\clinical-handover\offline\start.cmd
```

The launcher opens [the local workspace](http://127.0.0.1:8320/). A second launch with the same version and model configuration opens that workspace. Keep the terminal running while using it. Press **Ctrl+C** in the launch terminal to stop the app and release the model's memory.

1. Choose **Load example** or paste a de-identified English note into **Source note**. The examples cover family history, stopped medication, possible allergies and a documented urgent referral.
2. Select **Generate handover**. The app supplies the instructions automatically. You can read and copy the draft as soon as it appears. Open **Review source excerpts** to see which lines the model cited for each paragraph.
3. Read **Extracted findings** beneath the draft. A second local pass reads the original note and lists symptoms, history, observations, medications, allergies, uncertainty and missing information. An empty row reads *No item extracted.* The elapsed time below the note covers both passes.
4. **Copy text** copies the narrative and any app review notes. Editing the source or selecting **Clear** removes the draft, its excerpts and the table.

The app numbers excerpts from the source and asks the 4B to generate report paragraphs and source indices in one request. It displays the model's paragraph text verbatim. It checks the response structure, that the cited excerpts exist, and that digit-based measurements in a paragraph occur in its cited text. These checks can miss an incorrect attribution, a change in meaning or an omission. A truncated or malformed response produces an error. Inference uses loopback, and the app does not log note or report text. The note limit is 8,000 characters within a 4,096-token context shared with instructions and output space.

The workspace calls `POST /api/report` for the narrative, then `POST /api/handover` for the findings table. Each request uses the same source note. If either pass fails, its section shows an error and the other result can still be reviewed. The original cloud study evaluated the structured output. The subsequent narrative study compared students trained directly on cited prose and released the selected 4B adapter. [Narrative evaluation](../research-writeup/narrative-study/article.md) · [Public adapter](../../model/README.md)

A repeated sentence or wording that compares different accounts can trigger one local redraft. If the second draft still uses a relationship the app cannot verify from the wording alone, **Review needed** appears beside that paragraph, its excerpts open, and the clipboard text includes a labeled app review note. Both drafts are written by the same local model.

### Use the narrative study export

Launch with Python 3.12 and pass the verified export directory containing `export-manifest.json`, the GGUF, the native task description and the archived chat template. Install the original findings checkpoint and pinned CPU runtime first. [Build the study export](../study/narrative/offline/README.md)

~~~powershell
.\clinical-handover\offline\start.cmd --narrative-artifact 'D:\Private\narrative-export'
~~~

The study model writes the draft with citations. The original 4B extractor independently reads the same note for the seven findings sections. The panels show each model's name. Both models stay loaded and generate in sequence on the CPU. If a workspace with different models already occupies port 8320, stop it with **Ctrl+C** or use `--port 8321`. The optional Gemini actions continue to use their separate consent controls.

## Optional online tools

To enable Gemini, copy the repository’s [.env.example](../../.env.example) to a new `.env` beside the top-level README and fill in `GEMINI_API_KEY`. If the file already exists, edit its existing entry. A process environment variable of the same name also works. The local Python server reads the key and sends it to Google in an HTTPS request header. Git ignores the filled-in file. The offline handover, excerpts and findings work with this field empty or the laptop disconnected.

**Read or listen to an explanation.** Once the draft and seven findings rows are ready, open **Optional online tools**, select a language and confirm sharing the de-identified research material. **Generate explanation** sends the displayed handover, its app review notes when present, and the findings to Gemini. The source note and cited excerpts stay on the laptop. **Generate audio** sends the displayed explanation and its language to the speech model. Use the audio player to pause or replay. Editing or clearing the note removes its online results and audio from the page.

**Look up a hospital or clinic.** Choose a facility type, enter a town or postcode or select **Use device location**, confirm location sharing, then choose **Find facilities**. The directory sends the facility type and selected area or rounded coordinates to Gemini with Google Maps grounding. It displays place names with Google's source links and includes an address when the citation covers it. If Google supports only part of an address, the app can request a fresh list of names. A direct **Search Google Maps** link is also available. Travel times, current capacity and medical suitability are outside the directory’s scope. [Gemini Maps grounding](https://ai.google.dev/gemini-api/docs/maps-grounding) · [Google Maps search links](https://developers.google.com/maps/documentation/urls/get-started)

Try **Load example → Documented urgent hospital referral** for a note adapted from Afonso H. Cardal’s published case. It stops at the time of referral, when the CT had shown a mediastinal mass and malignancy was still suspected. The credit and license appear below the note, outside the input sent to the local model. [Cardal, *Cureus* (2026)](https://pubmed.ncbi.nlm.nih.gov/41773153/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The app quotes an explicit referral locally when both the note and model output record it. The directory receives only the chosen area and facility type. Google restricts Gemini use in clinical practice and Maps grounding in emergency-response services. For distribution in the EEA, Switzerland or the UK, check Google’s paid-service requirement. [Gemini API terms](https://ai.google.dev/gemini-api/terms) · [Maps grounding requirements](https://firebase.google.com/docs/ai-logic/grounding-google-maps?api=dev#prohibited-activity-and-territories)

### Model selection and live checks

The app uses **Gemini 3.8 Flash** for the explanation and **Gemini 3.8 Flash TTS** for speech. Google describes the full TTS model as its highest-fidelity option for narration and difficult pronunciation. The app offers German, French, English, Spanish, Italian and Hindi. The draft panel identifies the local Qwen checkpoint, and each online action displays its Gemini model ID. [Speech model comparison](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash-tts) · [Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash)

Google’s authenticated catalog listed five speech generation models supporting `generateContent` for this project on November 29, 2026. [Models API](https://ai.google.dev/api/models)

| Available TTS model | Role in this project |
| --- | --- |
| `gemini-3.8-flash-tts` | Default read-aloud model |
| `gemini-3.8-flash-lite-tts` | Faster alternative tested on the same text |
| `gemini-3.1-flash-tts-preview` | Earlier Flash preview |
| `gemini-2.5-flash-preview-tts` | Earlier Flash preview |
| `gemini-2.5-pro-preview-tts` | Earlier Pro preview |

We sent the same short text in each language to both speech models using the Kore voice. Each cell below is the wall-clock time for one request to return a complete, playable 24 kHz mono WAV. An automated transcription matched the input words and numbers on all four recordings after ignoring case and punctuation. Human listeners have yet to assess pronunciation or clinical translation quality.

| Language | Gemini 3.8 Flash TTS | Gemini 3.8 Flash-Lite TTS |
| --- | ---: | ---: |
| German | 4.11 s | 3.52 s |
| French | 3.88 s | 2.89 s |

On a separate French explanation check, 3.6 Flash took 2.33 s and 3.8 Flash took 2.86 s. Each preserved afternoon dizziness, denied chest pain, pulse 96, a clinician-documented transfer and the missing reason. Both described the nurse as having measured the pulse, although the note established only who recorded it. We revised the instructions to preserve that distinction. In one repeat on the same case, 3.8 Flash correctly attributed the recording to nursing staff and took 3.68 s.

The directory uses `gemini-3.5-flash-lite`. In a lookup for clinics in Lyon, both that model and `gemini-3.8-flash` returned three Maps-sourced facilities after a second request for names. Flash-Lite took 3.35 s in total and Flash took 24.26 s. These times cover one search per model on the same public area.

To compare models, set `GEMINI_TEXT_MODEL` or `GEMINI_TTS_MODEL` in the launch process environment before starting the app. The UI shows the effective selection. The two 3.8 TTS models above support this app’s speech request format.

## Prepare another authorized Windows laptop

Use Windows x64 with Python 3.12 (the tested version) and a browser. The benchmark used 16 GiB installed RAM. There are no pip or Node dependencies. On an air-gapped machine, bring the checkout, Python if needed, the authorized GGUF and the official CPU runtime ZIP on local media. Setup reads the supplied files without making a network request.

| Input | Expected file |
| --- | --- |
| Model | Authorized copy of `clinical-handover-qwen3.5-4b-18319-Q4_K_M.gguf`, exactly 2,708,804,128 bytes |
| Runtime | [llama.cpp b11669 Windows CPU x64 ZIP](https://github.com/ggml-org/llama.cpp/releases/download/b11669/llama-b11669-bin-win-cpu-x64.zip) |

From the repository root, substitute your local input file paths.

```powershell
python .\clinical-handover\offline\setup.py --model "E:\handover\clinical-handover-qwen3.5-4b-18319-Q4_K_M.gguf" --runtime-zip "E:\handover\llama-b11669-bin-win-cpu-x64.zip"
python .\clinical-handover\offline\setup.py --verify
.\clinical-handover\offline\start.cmd
```

Setup verifies the GGUF and runtime, extracts the exact embedded chat template, and installs them in the Git-ignored `assets` directory. The base Qwen model has different weights. Availability of this tuned checkpoint depends on the applicable Distil job terms. [Checksums](release-manifest.json) · [Model card](MODEL_CARD.md) · [License notice](licenses/NOTICE.md)

### Recover the owner's model backup

The project owner can use the encrypted checkpoint backup in the repository's unpublished GitHub draft release. Download the four numbered parts, `backup-manifest.json` and `restore_backup.py` into one folder. On the owner's machine, install or locate GnuPG 2.2 or later. From that folder, use the recovery key stored separately from GitHub.

```powershell
python .\restore_backup.py --key-file "E:\owner-keys\recovery-key.txt" --output ".\clinical-handover-qwen3.5-4b-18319-Q4_K_M.gguf"
```

The helper checks the encrypted parts and the restored model's SHA-256 before writing the final GGUF. Pass this file to the installer above. The recovery key is required even if someone obtains the encrypted files. Leave the draft unpublished while the trained model's third-party distribution terms are unresolved.

## Research scope

This is a research demo. In the independent source audit, the judge flagged at least one critical error in 38 of 60 cloud-checkpoint handovers. Six local benchmark responses met the output schema, and the qualitative review found omissions. Review each draft against its source. [Model evaluation and observed limitations](MODEL_CARD.md) · [Laptop measurements](../research-writeup/results/offline-cpu.json)
