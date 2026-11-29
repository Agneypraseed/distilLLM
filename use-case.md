# Offline Clinical Handover Assistant

A nurse or community health worker enters fragmented clinical observations. The model turns them into a structured draft a doctor can review. The intended deployment is a laptop in a rural clinic or mobile unit with intermittent connectivity. The prototype covers the information-preparation step of a clinician-to-clinician handover. [AHRQ TeamSTEPPS handoff framework](https://www.ahrq.gov/teamstepps-program/curriculum/communication/overview/index.html)

## Input and output

Input is an English text note. The first output format is a JSON report with seven sections that can be rendered for the doctor. The doctor reviews the draft against the source note.

| Section | What it preserves |
| --- | --- |
| Symptoms | Present, explicitly denied, or uncertain symptoms, with stated timing |
| History | The patient or the named family member and the status in the notes |
| Observations | Recorded findings and measurements, retaining units and times |
| Medications | Current, historical, held, stopped, or unknown status and stated details |
| Allergies | Documented, possible, or denied allergy |
| Uncertainty | Suspected conditions, rule-outs, and contradictory reports |
| Missing information | Explicitly unrecorded, unavailable, or pending information |

Negation, uncertainty, temporality, and the person a finding belongs to are evaluated separately. This is a text-to-text prototype. Its scope excludes images, speech recognition, and independent diagnosis or treatment recommendations. [Clinical assertion research](https://pmc.ncbi.nlm.nih.gov/articles/PMC3168320/)

## Model selection

Can a small model learn to preserve the meaning of a clinical note from GLM 5.3's written handovers? We selected Qwen3.5-4B for final cloud post-training after comparing 0.6B, 0.8B, 2B and 4B Qwen students. On 100 new notes, the 10,000-example 4B checkpoint scored 68.00% against the GLM reference rubric, compared with 38.85% for the 2B checkpoint. The offline inference target is an AMD Ryzen 5 5500U with six physical cores, twelve logical processors and 16 GB RAM. Peak memory, latency and quality after quantization require measurement on that laptop. [Results and model comparison](clinical-handover/research-writeup/article.md)

## Initial trial

The [pilot dataset](clinical-handover/dataset-uploads/pilot) includes three seed notes derived from the team's examples and 12 held-out notes. The [source list](clinical-handover/case-sources.md) identifies authored checks and published cases. Use clinical review before drawing conclusions about real patient use.
