# Offline Clinical Handover Assistant

This research project distills an English note-to-handover task into a small Qwen model. A healthcare worker supplies observations in free text. The model drafts seven JSON sections covering symptoms, history, observations, medications, allergies, uncertainty and missing information. A receiving clinician can trace the draft back to the note. [Task and examples](use-case.md)

We train and evaluate in the Distil Labs cloud. GLM 5.3 Low Thinking supplies the training targets. Qwen3.5-4B led the four completed Qwen size comparisons, so we selected it for the final study and a later CPU benchmark on a Ryzen 5 5500U laptop with 16 GB RAM. The reported scores measure agreement with an automated judge. [Research report and figures](clinical-handover/research-writeup/article.md)

| Explore the study | Contents |
| --- | --- |
| [Experiments and results](clinical-handover/research-writeup/article.md) | Model sizes, training-set scaling, training loss, factual errors and an eight-source benchmark |
| [Evidence ledger](clinical-handover/research-writeup/evidence-ledger.md) | Run IDs, split hashes, failures, quotes and observed credit changes |
| [Expanded training data](clinical-handover/research-writeup/next-experiment.md) | Four published sources, GLM-generated cases, and controls for comparing their contribution |
| [Figure guide](clinical-handover/research-writeup/chart-plan.md) | What each chart measures and which measurements are still needed |
| [Study implementation](clinical-handover/study) | Dataset assembly, source screening, evaluation and plotting |

The organizers' [hackathon guide](hackathon.md) and [example projects](examples) provide the underlying Distil workflow. The [early handover pilot](clinical-handover/log.md) records the initial trial separately.
