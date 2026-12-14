# Live scoring with the public model

[Handover Lab](README.md) runs its saved benchmark, practice cases and review queue with Python alone. These setup steps add scoring of new text and generation of new drafts. They merge the existing 3,000-pair LoRA with its official Qwen3.5-4B base and quantize the result to Q4_K_M. They do no training.

Read the [adapter license and scope](../../model/README.md#licenses) before using the weights. The public adapter is for noncommercial prototyping and research in the U.S. and EEA. Keep the weights local. Use synthetic text only.

## Ubuntu x86-64 CPU

Start at the repository root with Git, curl, Python 3.12 and venv support installed. Allow about 10 GB of downloads plus Python packages, 16 GiB RAM and 35 GiB of free space. The example uses a new directory next to the repository. The build downloads inputs. The app runs offline after setup.

```bash
work="$PWD/../handover-build"
python3.12 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
"$py" -m pip install numpy==2.2.6 transformers==4.57.6 tokenizers==0.22.2 \
  Jinja2==3.1.6 safetensors==0.8.0 sentencepiece==0.2.3 protobuf==4.25.9
"$py" clinical-handover/evaluator/prepare_linux.py "$work"
```

Append `--preflight` to the last command to check the tokenizer first, skipping the large base shards. Run the command again without that flag for the full build. The helper reuses verified downloads. It refuses to overwrite an existing output directory. A failed conversion leaves logs under `$work/artifact` or `$work/preflight` for diagnosis.

Once it finishes, use a standard Python interpreter to run the app.

```bash
python3.12 clinical-handover/evaluator/run.py serve --artifact "$work/artifact"
```

Open [127.0.0.1:8321](http://127.0.0.1:8321/). The **Check a handover** tab now scores new text and offers **Generate draft**. The benchmark tabs still show the saved run unless you choose a new one with `--run`.

The [helper](prepare_linux.py) fetches the [published adapter](../../model/README.md), [pinned Qwen files](../study/narrative/offline/qwen-bases.json) and [llama.cpp b11669](https://github.com/ggml-org/llama.cpp/releases/tag/b11669). It checks each downloaded file against the release checksum or Git blob ID and checks the llama.cpp commit. The [shared exporter](../study/narrative/offline/export.py) verifies the archived tokenizer, merges the 128 adapter matrices, builds the language model without the multimodal projector or next-token prediction head, then repeats the tokenizer checks on the quantized GGUF. The Ubuntu archive is unpacked inside the artifact after SHA-256 verification. Inspect `export-manifest.json` for exact inputs and hashes.

## Windows x64 CPU

Use the existing [narrative study exporter](../study/narrative/offline/README.md) with the public 3,000-pair job. Its Windows CPU build takes the extracted b11669 runtime via `--runtime-dir`. For this evaluator you can omit the timing panel and its `--probe-cases` argument. The separate 18,319-pair findings model is unnecessary.

```powershell
python .\clinical-handover\evaluator\run.py serve --artifact "D:\handover\artifact" `
  --runtime "D:\handover\runtime\llama-server.exe"
```

## Bring a local model

Use only artifacts and executables you trust. Manifest checks can detect accidental changes to local files. They cannot authenticate the publisher. For a different model or a locally prepared GGUF without the study manifest, provide the assets explicitly.

```bash
python3 clinical-handover/evaluator/run.py serve \
  --model /path/to/narrative-Q4_K_M.gguf \
  --chat-template /path/to/adapter/chat_template.jinja \
  --runtime /path/to/llama-server --alias local-experiment
```

The runtime must be b11669 with the matching archived Jinja template. The verifier expects five specific single-token words and llama.cpp post-sampling scores. A different tokenizer may fail those checks. The draft task is specific to the narrative model. If using a trusted server that is already running on this machine, supply `--backend-url http://127.0.0.1:PORT` in place of `--runtime`. The app checks the alias, absolute model path, template, runtime build, context size and single slot before use.

## Run a fresh benchmark

```bash
lab=clinical-handover/evaluator/run.py
python3 "$lab" benchmark --artifact "$work/artifact" --out "$work/scores.json"
python3 "$lab" report --run "$work/scores.json" --split evaluation --threshold 90
python3 "$lab" serve --run "$work/scores.json" --artifact "$work/artifact"
```

For experiments, start with `benchmark --split development`. Use a separate output file for evaluation. An interrupted CPU run writes a sibling `.progress` file. Repeat the same benchmark command with `--resume` to continue. Changes to the model, template, prompt, cases or labels invalidate that progress. Completed runs are never overwritten. A failed model response is recorded as unresolved and routed to a person.

The model, prompt and tokenizer are pinned for the bundled run. CPU kernels and prompt caching can change floating-point results across machines, especially close decisions. Compare labels and routing as well as file hashes.
