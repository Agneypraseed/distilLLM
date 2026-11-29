# Run the clinical handover workspace

The workspace shows the English source note beside a handover written by the local model in connected clinical prose. Below the handover, a seven-section table lists the findings the same model extracted from the note. The laptop runs the 18,319-pair Qwen3.5-4B checkpoint through llama.cpp on its CPU. The instructions, examples, scripts and styles all load locally.

## Start on a prepared laptop

Double-click `start.cmd` in this directory, or run the following from the repository root.

```powershell
.\clinical-handover\offline\start.cmd
```

The launcher opens [the local workspace](http://127.0.0.1:8320/). A second launch opens the existing workspace. Keep the terminal running while using it. Press **Ctrl+C** in the launch terminal to stop the app and release the model's memory.

1. Choose **Load example** or paste an English note into **Source note**. The examples are fictional and include family history, stopped medication, and uncertain allergies.
2. Select **Generate handover**. The app supplies the instructions automatically. You can read and copy the draft as soon as it appears. Open **Review source excerpts** to see which lines the model cited for each paragraph.
3. Read **Extracted findings** beneath the draft. A second local pass reads the original note and lists symptoms, history, observations, medications, allergies, uncertainty and missing information. An empty row reads *No item extracted.* The elapsed time below the note covers both passes.
4. **Copy text** copies the narrative and any app review notes. Editing the source or selecting **Clear** removes the draft, its excerpts and the table.

The app numbers excerpts from the source and asks the 4B to generate report paragraphs and source indices in one request. It displays the model's paragraph text verbatim. It checks the response structure, that the cited excerpts exist, and that digit-based measurements in a paragraph occur in its cited text. These checks can miss an incorrect attribution, a change in meaning or an omission. A truncated or malformed response produces an error. Inference uses loopback, and the app does not log note or report text. The note limit is 8,000 characters within a 4,096-token context shared with instructions and output space.

The workspace calls `POST /api/report` for the narrative, then `POST /api/handover` for the findings table. Each request uses the same source note. If either pass fails, its section shows an error and the other result can still be reviewed. The original cloud study evaluated the structured output. A separate teacher–student task is prepared for measuring improvement in narrative reports. [Training objective and planned comparison](../study/narrative/README.md)

A repeated sentence or wording that compares different accounts can trigger one local redraft. If the second draft still uses a relationship the app cannot verify from the wording alone, **Review needed** appears beside that paragraph, its excerpts open, and the clipboard text includes a labeled app review note. Both drafts are written by the same local model.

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

This is a research demo for synthetic notes. In the independent source audit, the judge flagged at least one critical error in 38 of 60 cloud-checkpoint handovers. Six local benchmark responses met the output schema, and the qualitative review found omissions. Review every draft against the source. [Model evaluation and observed limitations](MODEL_CARD.md) · [Laptop measurements](../research-writeup/results/offline-cpu.json)
