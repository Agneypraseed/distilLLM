# Offline Clinical Handover Assistant

This research project distills an English note-to-handover task into a small Qwen model. A healthcare worker supplies observations in free text. The model drafts seven JSON sections covering symptoms, history, observations, medications, allergies, uncertainty and missing information. A receiving clinician can trace the draft back to the note. [Task and examples](use-case.md)

We trained and evaluated in the Distil Labs cloud. GLM 5.3 Low Thinking supplied the targets. Qwen3.5-4B led the four completed Qwen size comparisons, so we selected it for a larger study and a later CPU benchmark on a Ryzen 5 5500U laptop with 16 GB RAM. [Model-size results and final report](clinical-handover/research-writeup/article.md)

On 585 held-out notes, the 10,000-pair student scored **76.69%** on reference agreement. Adding 8,319 notes from four published sources raised its score to **84.84%**. Adding another 1,524 GLM-generated pairs yielded **84.59%** and valid JSON on **585/585** notes. The GLM teacher averaged **85.03%** across two evaluations. [Verified scores](clinical-handover/research-writeup/results/expanded-study.json) · [Training-data composition](clinical-handover/research-writeup/results/expanded-training-data.svg)

On the locked 60-note source audit, Kimi found critical errors in **38/60** handovers for each larger student, and **22/60** were fully source-grounded. Both trained research adapters were downloaded for a future offline benchmark. Clinical validation remains open. [Independent audit](clinical-handover/research-writeup/results/expanded-independent-audit.json) · [Largest checkpoint record](clinical-handover/research-writeup/results/expanded-checkpoint.json)

| Explore the study | Contents |
| --- | --- |
| [Experiments and results](clinical-handover/research-writeup/article.md) | Model sizes, training-set scaling, training loss, factual errors and an eight-source benchmark |
| [Evidence ledger](clinical-handover/research-writeup/evidence-ledger.md) | Run IDs, split hashes, failures, quotes and observed credit changes |
| [Expanded training data](clinical-handover/research-writeup/next-experiment.md) | Four published sources, GLM-generated cases, and controls for comparing their contribution |
| [Figure guide](clinical-handover/research-writeup/chart-plan.md) | What each chart measures and which measurements are still needed |
| [Study implementation](clinical-handover/study) | Dataset assembly, source screening, evaluation and plotting |

The organizers' [hackathon guide](hackathon.md) and [example projects](examples) provide the underlying Distil workflow. The [early handover pilot](clinical-handover/log.md) records the initial trial separately.
