# Run the clinical handover workspace

The workspace shows the English source note and a seven-section, plain-text handover side by side. The laptop runs the 18,319-pair Qwen3.5-4B checkpoint through llama.cpp on its CPU. The browser, prompt, examples, scripts and styles all load locally. The app has no cloud inference fallback.

## Start on a prepared laptop

Double-click `start.cmd` in this directory, or run the following from the repository root.

```powershell
.\clinical-handover\offline\start.cmd
```

The launcher opens [the local workspace](http://127.0.0.1:8320/). A second launch opens the existing workspace. Keep the terminal running while using it. Press **Ctrl+C** in the launch terminal to stop the app and release the model's memory.

1. Choose **Load example** or paste an English note into **Source note**. The examples are fictional and include family history, stopped medication, and uncertain allergies.
2. Select **Generate handover**. Each note starts a fresh inference request. The app supplies the system prompt and its training-time chat template automatically.
3. Compare the draft with the source and select **Copy text** to put the handover on the system clipboard. An empty section reads *No item extracted.* Editing or clearing the source also clears the draft.

The app makes loopback requests and does not write note or report text to disk. It validates the model's internal JSON and formats the values locally. A truncated or malformed response produces a message asking for another attempt or a shorter note. The note limit is 8,000 characters and the model context is 4,096 tokens including instructions and output space.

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

## Research scope

This is a research demo for synthetic notes. In the independent source audit, the judge flagged at least one critical error in 38 of 60 cloud-checkpoint handovers. Six local benchmark responses met the output schema, and the qualitative review found omissions. Review every draft against the source. [Model evaluation and observed limitations](MODEL_CARD.md) · [Laptop measurements](../research-writeup/results/offline-cpu.json)
