# Offline Clinical Handover Assistant

Paste an English clinical note into the offline workspace. The local **Qwen3.5-4B** writes a clinician-to-clinician handover in connected prose. The screen keeps the original note beside the draft, lets you inspect the source excerpts cited for each paragraph, and copies the report as plain text. [Setup and usage](clinical-handover/offline/README.md)

The selected **Q4_K_M** checkpoint was trained on **18,319 note-to-structured-handover pairs**. Those targets teach clinical distinctions such as family attribution, denied symptoms, stopped medicines and pending tests. The demo asks the same checkpoint to compose a narrative at inference time. The completed cloud study measured structured handovers. A separate, prepared experiment targets narrative report writing directly. [Original study task](use-case.md) · [Narrative distillation task](clinical-handover/study/narrative/README.md)

## Open the offline app

On a Windows laptop with the model and runtime already set up, run this from the repository root.

```powershell
.\clinical-handover\offline\start.cmd
```

Choose **Load example** or paste a note, then select **Generate handover**. The app supplies the report instructions automatically. The interface, model and evidence checks run on the same computer. GitHub contains the app, setup code, checksum manifest and study results. The tuned weights require a separately authorized local copy. [Model card and availability](clinical-handover/offline/MODEL_CARD.md)

## Study results

We trained and evaluated in the Distil Labs cloud. GLM 5.3 Low Thinking supplied the targets. Qwen3.5-4B led the four completed Qwen size comparisons. Its selected 4-bit export occupies **2.52 GiB**. On a Ryzen 5 5500U with 16 GiB RAM, the median completion took **37.3 s** across six local benchmark requests and the model server peaked at **4.55 GiB** of resident memory. [Cloud experiments and laptop benchmark](clinical-handover/research-writeup/article.md)

On 585 held-out notes, the 10,000-pair student scored **76.69%** on reference agreement. Adding 8,319 notes from four published sources raised its score to **84.84%**. Adding another 1,524 GLM-generated pairs yielded **84.59%** and valid JSON on **585/585** notes. The GLM teacher averaged **85.03%** across two evaluations. [Verified scores](clinical-handover/research-writeup/results/expanded-study.json) · [Training-data composition](clinical-handover/research-writeup/results/expanded-training-data.svg)

On the locked 60-note source audit, Kimi flagged critical errors in **38/60** handovers for each larger student, and **22/60** were fully source-grounded. This prototype is for research demonstrations with synthetic notes. Clinical validation remains open. [Independent audit](clinical-handover/research-writeup/results/expanded-independent-audit.json) · [Selected checkpoint record](clinical-handover/research-writeup/results/expanded-public-mix-checkpoint.json)

| Explore the study | Contents |
| --- | --- |
| [Experiments and results](clinical-handover/research-writeup/article.md) | Model sizes, training-set scaling, training loss, factual errors and an eight-source benchmark |
| [Evidence ledger](clinical-handover/research-writeup/evidence-ledger.md) | Run IDs, split hashes, failures, quotes and observed credit changes |
| [Expanded training data](clinical-handover/research-writeup/next-experiment.md) | Four published sources, GLM-generated cases, and controls for comparing their contribution |
| [Figure guide](clinical-handover/research-writeup/chart-plan.md) | What each chart measures and which measurements are still needed |
| [Study implementation](clinical-handover/study) | Dataset assembly, source screening, evaluation and plotting |

The organizers' [hackathon guide](hackathon.md) and [example projects](examples) provide the Distil workflow. Historical material includes the [early handover pilot](clinical-handover/log.md) and the [retired second-read proposal](archive/medical-second-read/log.md).
