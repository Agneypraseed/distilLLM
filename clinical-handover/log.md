# Offline Clinical Handover Assistant

- Backend is Distil CLI 0.43.0 on Ubuntu WSL. Teacher is GLM 5.3 Low Thinking. Base student is Qwen3.5-2B.
- The trial has a **$15 total cap**. Distil account balance at sign-in was $200.00. Cloud spend is $0. Price every billed job before submission.
- The [use case](../use-case.md) defines the task. The [pilot cases](case-sources.md) cover explicit semantic distinctions and include examples adapted from published reports.
- Trial compares the scheduled teacher with the unmodified CPU baseline on the same 12 test cases. The paired teacher evaluations measure variation. The test includes eight authored checks and four published cases. Report these as a pilot sample.
- Record valid JSON, source fact retention, unsupported or altered statements, and the model's behavior on the semantic checks. The primary cloud metric is the reference-based judge.
- The previous diagnostic pilot was superseded before any Distil upload or billing.

## Lineage

| Entity | ID | Parent | Cost | Status |
| --- | --- | --- | --- | --- |
| Handover trial dataset | Pending | None | $0 | Local preparation |

## Training ledger

Training and its uplift are pending the baseline comparison and pricing.

## Log

- 2026-11-28. User defined the Offline Clinical Handover Assistant as the project and fixed a $15 trial budget in the preceding turn.
- Prepared a seven-section JSON output and twelve held-out notes.
