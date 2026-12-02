# Proposed product: medication reconciliation after hospital discharge

**At the first contact after discharge, help a clinic nurse or pharmacist answer one question: which medicines still need a callback before the clinic can confirm what the patient is taking?** The product is an offline review assistant. A practitioner confirms the outcome of each question and signs off the medication list.

## What the practitioner does

The nurse opens one patient’s dated discharge instructions, the clinic’s existing medication list and, when available, the patient’s or caregiver’s account of what they actually take. The assistant aligns references to the same medicine across those sources. For each unresolved difference it shows the evidence, identifies the missing fact and drafts a specific question for the person who could answer it. The reviewer can record a verified answer or leave the issue open with an owner.

The product distinguishes prescribed intent, the clinic record and reported use. A documented hold can have an unknown restart status. A dispensing record alone cannot establish what the patient took. The prescriber retains authority over medication changes. The workflow reflects how medicines reconciliation is performed across transitions of care. [AHRQ MATCH toolkit](https://www.ahrq.gov/patient-safety/settings/hospital/match/index.html) · [NICE quality statement on reconciliation after discharge](https://www.nice.org.uk/guidance/qs120/chapter/quality-statement-5-medicines-reconciliation-in-primary-care)

## What the nurse would see

Illustrative case and expected behaviour, written for the specification.

| Source | Relevant wording |
| --- | --- |
| Monday’s discharge letter | “Amlodipine stopped during this admission.” |
| Wednesday’s clinic repeat list | “Amlodipine — active.” |
| Wednesday’s patient call | “I took everything in my old blister pack this morning. I’m not sure what was in it.” |

> **Amlodipine needs verification.** The discharge letter records a stop. The clinic still lists it as active. The patient used an older pack and could not identify its contents. **Question for the dispensing pharmacy:** Was amlodipine included in the pack used on Wednesday morning?

That question can be answered and closed. The software opens all three source passages. If the pharmacy confirms the pack contents, the clinician records that evidence and assesses the difference. If the records already agree and the patient reports the same regimen, the assistant should leave the callback list empty. A missing document should remain visible to the reviewer.

## What to train

One training example is a **transition of care**. It contains two or more dated sources about the same patient, the relevant medication mentions, documented changes, unresolved questions and their supporting passages. Include cases with no discrepancy, explicitly explained changes, stale lists, holds with and without a documented restart, ambiguous names, and differences in dose, frequency or formulation. Include paired cases where changing a single dated statement changes the correct next question. Keep both versions and all encounters from a patient in the same split.

Use deterministic matching for exact identifiers, documented synonyms and equivalent dose expressions. Train Qwen on the part that needs text interpretation: whose account it is, when it applies, which differences the documents explain and which question would resolve the rest. The visible output is a short review item in ordinary language. The original handover pairs can benchmark the old model’s language ability. They do not supply a verified answer about medication intent or actual use across records.

Select datasets by whether they contain the paired sources and a justified answer. Nurse or pharmacist review of an independent test set is essential for a claim about clinical usefulness. Use explicitly synthetic pairs for training and development when they preserve the relevant distinction. Report them separately from authentic, authorized cases. A 100,000-pair dataset is an option if coverage continues to improve on development data. Distinct patients, sources, discrepancy types and verified outcomes are more informative than row count alone.

The public 100-patient MIMIC-IV-on-FHIR demo contains linked emergency and inpatient medication records. It can test whether the software aligns medicines and quotes the correct source. It lacks the clinic callback and independently confirmed post-discharge outcome required for the proposed primary endpoint. TonicAI’s synthetic conversations can exercise patient-reported medication use. The EzMedRec researchers compared their admission tool with expert pharmacist judgments on 52 real admissions. We could verify their method but could not verify an open release of those case-level judgments. We have yet to identify a public set of 100,000 adjudicated transitions for this task. [PhysioNet data description](https://physionet.org/content/mimic-iv-fhir-demo/2.1.0/) · [TonicAI data card](https://huggingface.co/datasets/TonicAI/synthetic_clinical_conversations) · [EzMedRec evaluation](https://pmc.ncbi.nlm.nih.gov/articles/PMC8075547/)

## How to decide whether it earns a place in a clinic

1. **Verify the need.** Ask a nurse and pharmacist to walk through recent de-identified reconciliation cases. Identify the documents actually available, who owns callbacks and where verified answers are recorded. This checks whether the proposed workflow fits their setting.
2. **Freeze a reference standard.** Two qualified reviewers independently identify discrepancies that truly require clarification, documented intentional differences, the supporting sources and acceptable questions. Resolve disagreements and retain the evidence. Include quiet cases where no callback is warranted, missing records and independently sourced cases from a different site.
3. **Compare on identical cases.** Test an ordinary list-difference tool with normalized drug names and units, prompted base Qwen, the existing handover checkpoint, a larger prompted general-purpose model and the task-trained 4B. Give each the same records available at review time. Withhold later pharmacist answers from all inputs. Report missed consequential discrepancies, false callbacks per patient, unsupported assertions and cases in which the assistant falsely treats a question as resolved.
4. **Test workflow benefit.** In a counterbalanced offline study, have clinicians review comparable cases with and without the assistant. Measure the time to a *correctly completed* review, how many consequential issues survive sign-off, the number of unnecessary queries and whether the proposed question helps resolve the issue. Have clinicians define acceptable misses, false-alert burden and precision of the estimates before opening test results. A model-level preference score cannot establish the patient-care benefit.

The existing release was evaluated for handover drafting. This proposal has no medication-reconciliation performance results. The first deliverable is a small, reviewed set of multi-record cases and an end-to-end nurse walkthrough before purchasing a large training run.
