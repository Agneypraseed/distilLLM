# Archived medical second-read proposal

The [Offline Clinical Handover Assistant](../../clinical-handover/log.md) superseded this pilot before any upload or charge.

- Entry B uses sourced historical cases in the repository. Backend is the Distil CLI on Ubuntu WSL.
- Task type is question-answering. Teacher is `zai.glm-5.3-low-thinking`. CPU reference is 4-bit Qwen3.5-2B.
- Use normalized exact match as the primary metric. Report the `needs_review` cases separately.
- The abandoned trial had a $15 allowance and incurred $0 in cloud charges.
- The [original use case](https://github.com/Agneypraseed/distilLLM/blob/0d116b1/use-case.md) defines the scope. Labels are provisional pending clinical review. The trial checks execution and output behavior on retrospective cases.
- Start with a free local CPU benchmark and the hackathon's paired teacher evaluations if the Distil session and quoted fees allow it. Review these results before a training decision.

## Lineage

| Entity | ID | Parent | Cost | Status |
| --- | --- | --- | --- | --- |
| Pilot Dataset | Pending | None | $0 | Local preparation |

## Training ledger

Training is pending the baseline results.

## Log

- 2026-11-28. User requested a trial of this use case with a $15 total cap.
- Installed Distil CLI 0.43.0 and the Distil CLI skill 16.4.0 inside the existing Ubuntu 20.04 WSL distribution. Distil account sign-in is pending.
- Reused the three attributed, paraphrased seed examples from the use-case document. Their reports are excluded from the held-out evaluation.

- Confirmed the Distil CLI sign-in. The account balance was $200.00. The trial cap remains $15 and spending is still $0.
- Validated three seed rows and 12 held-out rows with no overlap across the splits. The test covers all five outputs. See [case sources](case-sources.md).
- The GitHub repository and push take priority before any Distil upload or billed job.
