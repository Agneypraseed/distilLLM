# Offline grounded-narrative export

This directory rebuilds and measures the grounded-narrative study's selected Distil adapter on a Windows CPU. The study's Q4_K_M export has its own scratch directory, task descriptor and case lock. The earlier clinical-handover GGUF and app can continue to use their own files.

For Ubuntu x86-64, follow the [Handover Lab CPU build](../../../evaluator/BUILD.md). The same exporter accepts the pinned b11669 Ubuntu archive through `--linux-archive`. The Windows timing harness below still uses the extracted Windows runtime.

## Inputs

- The selected 3,000-pair Qwen3.5-4B adapter archive, trained task descriptor and independently recorded archive SHA-256. The public release contains the original Distil adapter. Download it to a working directory outside the source checkout. [Public model and download](../../../../model/README.md) · [Task descriptor](../job_description.json) · [Checkpoint checksum](../../../research-writeup/narrative-study/results/scale-checkpoint.json)
- The [official Qwen base](qwen-bases.json) corresponding to the adapter. The table pins a Hugging Face commit, exact lengths and LFS SHA-256 or Git blob IDs. Fetch only the chosen base's listed files at its pinned revision. A strict check covers every merged shard and every listed metadata file. When the checkpoint identifies the base repository without a revision, the export records that limitation. [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- The clean llama.cpp source at commit `620d2225cc436ab0b001e3200e590e3b286ef9ab` and the extracted official Windows x64 CPU b11669 runtime containing `llama-server.exe`, `llama-tokenize.exe`, `llama-quantize.exe` and their sibling DLLs. Runtime bytes are checked against the shared [release manifest](../../../offline/release-manifest.json). [llama.cpp b11669](https://github.com/ggml-org/llama.cpp/releases/tag/b11669)
- Python 3.12 and Git. Conversion uses the pinned llama.cpp Python dependencies. The prior CPU environment used CPU PyTorch 2.11.0, NumPy 2.2.6, Transformers 4.57.6, tokenizers 0.22.2, Jinja2 3.1.6 and safetensors 0.8.0. The timing harness uses the standard library.
- Separate scratch space. A 4B build reserves about 29 GiB for the merged shards, conversion intermediates and quantization. The script checks free space before the merge.

## Build and measure

Use absolute local paths. In PowerShell, set the variables for the chosen job, installed runtime and study inputs.

~~~powershell
$tool = 'clinical-handover/study/narrative/offline'
python "$tool/cases.py" --dataset-manifest $lockedDatasetManifest --out "$scratch/panel"
& $buildPython "$tool/export.py" --model $officialQwenRepo --job-id $distilJobId `
  --checkpoint $checkpointArchive --checkpoint-sha256 $archiveSha256 --descriptor $nativeJobDescription `
  --base $pinnedBaseDirectory --llama-source $pinnedLlamaSource --runtime-dir $pinnedWindowsRuntime `
  --probe-cases "$scratch/panel/cases.jsonl" --out "$scratch/artifact"
python "$tool/benchmark.py" --artifact "$scratch/artifact" --runtime-dir $pinnedWindowsRuntime `
  --cases "$scratch/panel/cases.jsonl" --selection "$scratch/panel/selection.json" `
  --out "$scratch/cpu-benchmark" --repeats 2
~~~

The build can run with `--preflight` and a separate output directory to check the archived tokenizer before downloading the base's full weights. This checks the local base metadata but skips the merge. Leave `--probe-cases` in the final build command to bind the exact benchmark inputs. The benchmark also accepts `--case-id <id> --repeats 1` for one selected generation. The decoded output appears in `01-model.txt`.

## Write a handover from your own note

~~~powershell
python "$tool/handover.py" --artifact "$scratch/artifact" --runtime-dir $pinnedWindowsRuntime --note 'D:\Private\example.txt'
~~~

Pass `--note -` to read UTF-8 from standard input. The command checks the export and starts its own local CPU process. It prints the model's paragraphs alongside the original excerpts it cites. The app's evidence checks permit one model-written revision when needed and show a separate review note for unresolved relationship wording. Invalid or unfinished output produces a diagnostic and a nonzero exit. The single-note path writes no note or predictions to disk. If the archived tokenizer uses NFC and the runtime needs help with decomposed Unicode, the command normalizes the model input and displays the original excerpt text.

For a separate, local research batch, provide JSONL with one unnumbered `note` and unique `case_id` per line. Optional `source_type` and `note_sha256` fields carry source identity and bind the note bytes. For a frozen external panel, use `--batch-sha256` to verify the complete input file.

~~~powershell
python "$tool/handover.py" --artifact "$scratch/artifact" --runtime-dir $pinnedWindowsRuntime `
  --batch $externalPanel --batch-sha256 $externalPanelSha256 --batch-out "$scratch/external-predictions.jsonl"
~~~

The batch writes each model attempt, validated report or error, and a separate count-and-checksum summary. Keep private reports and their cited excerpts outside the repository. External batch results are separate from the four-source study and timing outcomes.

## What is verified

The exporter merges the checkpoint's named LoRA pairs into the pinned base in FP32, checks independent dot-product samples and rounds to the tensor's storage dtype. It streams the large embedding by rows through the upstream converter, then quantizes the merged model to Q4_K_M. The language model conversion omits the separate multimodal projector and the Qwen3.5 next-token prediction head.

An adapter-only GGUF uses its base GGUF's vocabulary and tokenizer. The pinned adapter converter explicitly skips writing a vocabulary. The previous Distil 4B archive had additional tokens and a different pre-tokenizer from its official base, so this builder takes the vocabulary, special token IDs, BPE merges and Jinja directly from the job archive. It selects the pinned native pre-tokenizer by the archived regex, proves full token sequences on the locked timing notes before and after quantization, and checks that the live server's input token count agrees. Standalone Unicode diagnostics are recorded separately. Native b11669 can tokenize some decomposed Unicode differently even when the archive has NFC normalization. Case text is kept verbatim and an exact prompt mismatch stops a benchmark. [Pinned llama.cpp adapter converter](https://github.com/ggml-org/llama.cpp/blob/620d2225cc436ab0b001e3200e590e3b286ef9ab/convert_lora_to_gguf.py) · [Pinned CPU tokenizer](https://github.com/ggml-org/llama.cpp/blob/620d2225cc436ab0b001e3200e590e3b286ef9ab/src/llama-vocab.cpp)

The four CPU cases are selected by input length before model outputs, one from each frozen test source. The harness uses one server and one slot at `127.0.0.1`, six threads each for prefill and generation, a 4,096-token context and a 1,200-token completion cap. It uses greedy decoding and JSON object mode, then validates the model's own paragraph structure and citation IDs. It uses the original numbered input and task description. The first request after native readiness has its own summary. Later requests use the loaded process with prompt caching disabled. OS file caches can survive this launch.

The private timing folder contains each raw response stream, decoded text and the measured result. It includes HTTP finish reasons, visible time to first token, native prefill and generation throughput, and 50 ms Windows working-set and private-commit samples. A separate peak working set comes from the operating system's process-lifetime counter. These memory measures cover the server process. Citation and format checks are separate from the study's factual audit, and the four cases measure deployment behavior.
