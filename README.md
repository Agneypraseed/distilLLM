# Offline Clinical Handover Assistant

**[Try Handover Lab](clinical-handover/evaluator/README.md)** · **[Public Qwen3.5-4B model](model/README.md)** · **[Windows demo](#run-on-windows)** · **[Research blog and charts](clinical-handover/research-writeup/narrative-study/article.md)**

## Practice reviewing a handover

[Handover Lab](clinical-handover/evaluator/README.md) has 250 short answers from 50 simulated notes. Decide what the handover lost or added, compare your judgment with the reference and the existing model, then move the review threshold to see which errors slip through. The saved benchmark runs locally with Python 3.11+ and needs no model download.

```bash
python3 clinical-handover/evaluator/run.py serve
```

Open [the local lab](http://127.0.0.1:8321/). To score new simulated answers, use the [public model CPU setup](clinical-handover/evaluator/BUILD.md). This is an educational experiment with no clinical validation.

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

The benchmark covered six requests across three notes. In a separate app run, the dizziness example took **34.5 s** for both the narrative and the findings. [Handover Lab](clinical-handover/evaluator/README.md) evaluates the released 3,000-pair adapter separately on a fact-checking task. [Laptop measurements](clinical-handover/research-writeup/results/offline-cpu.json) · [Demo model card](clinical-handover/offline/MODEL_CARD.md)

## Data and licenses

The **MIT License** covers our original application code, study tools and accompanying documentation. The model weights, source datasets, third-party excerpts and inherited Distil hackathon materials retain their own terms. The adapter’s bundled Distil license covers noncommercial prototyping and research in the U.S. and EEA. Contact Distil Labs at `contact@distillabs.ai` for commercial deployment. [MIT license](LICENSE) · [Model licenses](model/README.md#licenses) · [Dataset notices](clinical-handover/offline/licenses/NOTICE.md#training-source-notices) · [Additional study sources](clinical-handover/study/narrative/sources/README.md)
