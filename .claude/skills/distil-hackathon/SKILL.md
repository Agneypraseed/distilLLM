---
name: distil-hackathon
metadata:
  version: "2.0.0"
description: >
  Train and evaluate specialized offline clinical assistants on Distil Labs. Use
  this workflow to define a clinical task, acquire suitable data, run cloud
  experiments and compare candidates with simpler alternatives and prior models.
---

# Distil Labs clinical training workflow

A nurse finishing a shift needs to tell the receiving practitioner what happened, what has been observed and what still needs attention. Train the model to write the handover they could read aloud. Keep the source note beside the draft so the clinician can check its evidence. [Project use case](https://github.com/Agneypraseed/distilLLM/blob/main/use-case.md)

This project can run beyond the hackathon. Choose the training-set size from the available sources and measured clinical performance. A dataset of 100,000 accepted pairs or more is in scope. Use the live prepaid balance for authorized cloud work and quote paid stages before submission. The original organizers’ weekend workflow remains available for teams following that event. [Original hackathon guide](https://github.com/Agneypraseed/distilLLM/blob/50b8c599055100fbcb0ee97b4d7ec5203248aaa7/hackathon.md)

## Define the clinical task

Start with a decision a practitioner makes, the documents available at that moment and who acts on the result. Name the unit of training and the independently observable outcome. Pick a simple comparison that could already solve the task. For a new use case, collect examples of the decision before adapting an existing dataset or buying a training run. For example, checking which medicines need a follow-up call after discharge requires multiple dated records and verified dispositions. [Medication reconciliation product proposal](https://github.com/Agneypraseed/distilLLM/blob/main/docs/medication-reconciliation.md)

Record the source note, the intended reader, the expected handover and the errors that would change the next clinician’s understanding. Preserve the reason for handover, relevant course, observations, medication changes, attribution, uncertainty and documented actions still pending. Use only facts in the note. For direct-prose runs, the assistant writes connected English paragraphs with bracketed source references. The app can link these references to the original note. Keep the original instructions for any repeat of a published experiment. [Published task and rubric](https://github.com/Agneypraseed/distilLLM/blob/main/clinical-handover/study/narrative/job_description.json)

## Build the dataset

1. Inventory source-authored notes, dialogues, handovers and any existing reviewed training pairs. For Hugging Face sources, inspect the original data card, authorship, source license, release revision, splits, and relevance to a shift handover. Record whether each source is clinical, role-played or generated, and the permissions for cloud processing and redistribution.
2. Split by patient or source-case family before labeling. Protect official test splits and previously published benchmarks. Check for cross-split exact and near duplicates, shared cases across datasets and repeated templates. Keep a separate source of nursing handovers for a transfer test when available.
3. Build a development set for prompt and label revisions. Freeze the final source notes, rubric, family IDs, comparison examples and scoring rule before examining model outputs. Record hashes. Once a test has informed checkpoint selection, use a fresh evaluation for the next claim.
4. Sample a preview from each new source or generation recipe. Read the records and their proposed targets together. Check pending actions, critical omissions, unsupported facts, medication status, timing, quantities, negation, and who said or experienced each finding. Repair or exclude weak targets and record attrition by source.
5. Size each training wave around a hypothesis. Retain the successful baseline, version accepted pairs, and track unique families and templates alongside row counts. Expand sources or task coverage when evidence suggests it will help. A new copy of the same encounter adds little information. [Source bank and split checks](https://github.com/Agneypraseed/distilLLM/blob/main/clinical-handover/study/narrative/scaling/README.md)

## Train on Distil

Use the installed Distil CLI and the project’s receipt-based job runner. Upload the dataset including its task description, training pairs, and held-out examples. Verify the archive and record its ID. Run paid operations against the quoted configuration and check the available balance before launch.

```bash
distil billing balance
distil slm create-from-dataset --dry-run --config student.yaml <dataset-id>
distil slm create-from-dataset --config student.yaml <dataset-id>
distil slm status <slm-id>
distil slm logs <slm-id>
```

Start from the appropriate saved configuration for the experiment. Keep the same student, teacher, evaluation judge, decoding protocol and held-out notes across comparisons unless one of them is the factor under test. Document training exposure when the platform reserves a fraction of the parent dataset for GRPO. Use the worker logs to verify which stages ran and how much data they used. Track separate attempts, queue or worker failures and retries. The laptop is a later deployment target. For a cloud-only request, use Distil for all model training, generation and judging. [Cloud job runner](https://github.com/Agneypraseed/distilLLM/blob/main/clinical-handover/study/narrative/distil_jobs.py) · [Distil training settings](https://www.distillabs.ai/docs/reference/config/)

## Choose the checkpoint

Compare the existing release and candidate reports on the same notes. Count cases with a critical factual error or an unusable report first, then complete source-grounded passes. Keep unreadable outputs in the denominator. Report paired improvements and regressions, reviewer identity, source-specific performance, and uncertainty. Check whether a busy practitioner can find the patient’s current situation and the documented outstanding actions. An AI judge can screen drafts; independent practitioner review is needed to establish clinical usefulness.

Inspect the costly errors and the cases that got worse. Change the data mix, quality controls or training stage according to that evidence. Continue while a further experiment can address a measured weakness within available credits. Preserve the stronger checkpoint if a larger run regresses. [Evaluation protocol](https://github.com/Agneypraseed/distilLLM/blob/main/clinical-handover/study/narrative/evaluation/README.md) · [Research article and examples](https://github.com/Agneypraseed/distilLLM/blob/main/clinical-handover/research-writeup/narrative-study/article.md)

## Record and release

Keep the versions, native IDs, quotes, split and export hashes, actual training metrics and matched example outputs in the study evidence ledger. Separate training logs, held-out judge scores and clinician review. Clinical handovers should go through practitioner review before use in care. Publish authorized artifacts with source attribution, checkpoint terms and instructions for independent reproduction. For an explicitly requested local deployment, follow the project’s model and app guides. [Model setup](https://github.com/Agneypraseed/distilLLM/blob/main/model/README.md) · [Offline app](https://github.com/Agneypraseed/distilLLM/blob/main/clinical-handover/offline/README.md)
