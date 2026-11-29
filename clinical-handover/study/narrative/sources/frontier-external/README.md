# Google AMIE external handover panel

Twenty published simulated first visits provide a separate comparison for the GLM teacher and the student selected on the primary study. The inputs contain 63 complete patient-actor turns. Canada and India each contribute ten case families, with two per site in each of five specialties. The primary training, development and test counts remain 3,000 candidate inputs, 60 and 200. [Liévin, Palepu, Weng et al., *Nature* (2026)](https://doi.org/10.1038/s41586-026-10764-5)

## What the model reads

Google DeepMind and Google Research ran a three-visit study with standardized patient actors and scenario packs developed by clinical providers in Canada and India. Supplementary Data 3 contains 100 official evaluation scenarios and 20 validation scenarios. We selected only first-visit actor speech from the evaluation subset. Each note preserves the original order and wording of selected turns, including typos, uncertainty, and the actor’s attribution of measurements and medicines. The only added text is a speaker label and the app’s usual excerpt numbering. The five specialties are cardiovascular, gastrointestinal, respiratory, neurological or musculoskeletal, and obstetric, gynecological or urological. [Study methods and public data statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC13421318/) · [Original supplementary CSV](https://pmc-oa-opendata.s3.amazonaws.com/PMC13421318.1/41586_2026_10764_MOESM5_ESM.csv)

The source reviewer selected complete turns that make sense together after interviewer questions are omitted. Greetings that identified a character, bare yes/no answers and replies that depended on an unseen question were passed over. Only one member of each site, specialty and underlying-condition family was retained across the study’s paired scenario variants. Selection preceded model predictions. Original chart context, examiner material, model statements, diagnosis labels, guideline text and later visits stay outside the prompt. Each manifest row identifies its original scenario, CSV column, actor-turn positions, full transcript message positions and exact text digests. Site identifies the scenario’s source. The publication does not establish a different actor for each case.

All 20 selected patient reports are in English. They span 59–171 whitespace-delimited words and 3–15 numbered excerpts. The builder detected zero normalized exact or word-trigram Jaccard matches at or above 0.8 against 7,487 current records including the reserve and 20,508 historical records. These cases test transfer to the history a simulated patient reports. Their coverage supports narrower conclusions than a full chart, a clinician-to-clinician handover, or a prospective clinical evaluation. Prior exposure of foundation models to the public paper is unknown.

## Rights and attribution

The publication explicitly identifies the 120 scenarios and AMIE output as data it is releasing. Its open-access notice applies CC BY 4.0 to the work and included third-party material unless a credit states a separate restriction. The selected actor turns come from the study’s own simulated visits, with no separate credit or restriction in their CSV field. CC BY 4.0 permits copying, adapting and sharing with credit, a license link and a description of changes. Downstream recipients receive their own license from the original licensor. This supplies the rights relevant to Distil’s processing of these source excerpts under §6. The curated files omit character, actor and provider identifiers. Keep the attribution with copies of the panel. [Publication notice](https://www.nature.com/articles/s41586-026-10764-5#rightslink) · [CC BY 4.0 legal text](https://creativecommons.org/licenses/by/4.0/legalcode.en) · [Distil terms §6](https://www.distillabs.ai/terms-and-conditions/) · [Attribution notice](ATTRIBUTION.txt)

The 2025 diagnostic AMIE paper’s licensed transcripts and MIMIC material have their own access conditions. Google’s SCIN release contains donated dermatology questionnaire fields and images under a separate license. Google Health’s pinned FHIR tutorial contains one sample patient with an encounter, an order and dated measurements. Google’s SimHospital pathways describe simulated events. The original Meta Llama 3 report provides broad training-source categories. We found stronger direct encounter provenance for this panel in the 2026 AMIE release. [2025 AMIE source statement](https://doi.org/10.1038/s41586-025-08866-7) · [SCIN schema and terms](https://github.com/google-research-datasets/scin) · [Google Health FHIR sample](https://github.com/Google-Health/consumer-health-research/blob/95208207078ecd00cce06c3775a4d802c8759068/fhir-retrieval-bench/notebooks/sample_patient.json) · [Google SimHospital](https://github.com/google/simhospital) · [Meta Llama 3 report](https://arxiv.org/abs/2407.21783)

## Reproduce the inputs and fixed prediction bundles

The locally measured SHA-256 of the published 6,431,276-byte supplement is `e169e093015500a3a4b512d392fe0cd1f3482b66d7389c9ff4c021fafd0d092c`. From the checkout root, use the original frozen study and historical comparison snapshots. These commands prepare files locally. [Frozen study builder](../../data_build.py)

```powershell
$run = (Resolve-Path '../.trial-tools/narrative-study').Path
$src = 'clinical-handover/study/narrative/sources/frontier-external'
$ext = Join-Path $run 'sources/frontier-external'
New-Item -ItemType Directory -Force -Path $ext | Out-Null
$url = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC13421318.1/41586_2026_10764_MOESM5_ESM.csv'
curl.exe --fail --location $url --output "$ext/amie-data3.csv"
python -B "$src/prepare_amie.py" --csv "$ext/amie-data3.csv" --out "$ext/panel"
python -B "$src/prepare_evaluation.py" teacher --panel "$ext/panel" --primary-bundle "$run/bundles/test-refs" --out "$run/bundles/amie-teacher" --evidence "$ext/evidence"
python -B "$src/prepare_evaluation.py" inventory --panel "$ext/panel" --out "$run/audit/amie-external"
```

| Reproduced artifact | SHA-256 |
| --- | --- |
| External row manifest | `eec3f332529af8b9e71b32266f25663822e3a8a93e59661031522ce83fde94c0` |
| Numbered model inputs | `e5cf4adc2962bd988d91352ec6b8147dd39dc3ce070b31e526b1fc20853ff7af` |
| Fixed teacher input with interface placeholders | `2b058dcd6c46a386fff8e88f6ce3121ea9cacfe477bdff284728aa044079f44d` |
| Independent 20-case source lock | `578707f0a8161071668221a2676fc4b9467a6c943acbbfbdc6b5f9616a33e19c` |

The fixed teacher bundle uses `zai.glm-5.3-high-thinking`, the same system prompt, configuration and placeholder judge as the primary fixed-input prediction run. It preserves all 20 user prompts byte for byte. The native job description carries the attribution through `synthetic_data_generation_instructions`, a documented field consulted only during synthetic data generation. Discard any platform scores against the placeholder. For the external comparison use the original teacher and student predictions on the same 20 notes and the separately locked source-first inventory. A masked evaluator can then credit or flag each output against the actor’s reported facts. [Distil job description field definitions](https://www.distillabs.ai/docs/reference/job-description/) · [Source-first evaluation method](../../evaluation/README.md)

## Exploratory comparison protocol

The primary audit selects the student before external scoring. Compare the first GLM High prediction and first unmodified local Q4_K_M completion for each frozen case. Keep missing responses and format failures in the denominator of 20 per arm. Record any automatic local revision separately as an app behavior. A later transport retry may recover a report for inspection, while the first-response comparison preserves the original attempt.

Kimi K3.1 Pro draws atomic facts and criticality from the numbered source alone. Validate the inventory’s case IDs, unique fact IDs and literal quotations against the named excerpts before locking it. For each available candidate, the same independent judge receives a masked ID, the numbered source, the frozen facts and the candidate. It sees no model or study-site labels. Count a pass when the candidate preserves every critical fact, introduces no material unsupported claim, supports each paragraph with its cited evidence, and reads as coherent handover prose. Report the number passing in each arm and the matched counts for both passing, only the teacher, only the student, and neither. Give both site denominators and identify any unadjudicated cases. The same judge supplies and grades the inventory, and the 20 hand-selected simulated cases limit generalization. [Shared source-first rubric](../../evaluation/blind.py)

With the native receipts and downloads in `$run`, `python -B "$src/review_amie.py" teacher` checks the provider job lineage and original source bytes. `python -B "$src/review_amie.py" inventory amie-inventory` checks the initial fact inventories, writes a fixed ledger when all 20 validate, or prepares a subset with exactly the missing verdicts. Supply any collected retry names after the original job name in chronological order.

The first Kimi pass returned 17 usable inventories, and one additional case passed on a three-case retry. The remaining two repeatedly echoed the output example’s literal ID placeholder. Both passed when the ID-format instruction explicitly requested the input’s 24 hexadecimal characters. The model, original case payload, clinical fact rubric and exact evidence checks were preserved. Reproduce the final ledger with `python -B "$src/review_amie.py" inventory-copy-id amie-inventory amie-inventory-retry-1 amie-inventory-copy-id-2`. Each accepted inventory retains its native job ID.

Kimi identified 179 source facts across the 20 visits and classified 141 as critical, ranging from three to ten critical facts per visit. The most frequent categories were presentation (74 facts) and negation (33). Four facts concerned uncertainty. None concerned pending or planned actions. These counts describe the content the external grader can test. The frozen fact-ledger manifest SHA-256 is `12db702cc8c1a18326c078c182ec36908f50659eadbf60898beefaee4c11d13f`.

A separate post-hoc source check arose while inspecting two teacher outputs that spelled the recorded pain score `7/10` as `7 out of 10`. That wording failed the app’s literal-number rule. Both reports also used an unrecorded patient pronoun. We then inspected all 20 complete first teacher reports for a fixed list of English gendered pronouns and labels, checked the referent against the retained actor statements, and saved a literal candidate phrase for each positive call. Fifteen reports introduced a patient-directed term with no explicit source, including two that added a gender label. This measures adherence to the supplied history. The study cases’ actual genders or identities cannot be established from the selected passages. The same diagnostic applies separately to the first local student reports, outside the source-first endpoint and model selection. [Diagnostic code and vocabulary](patient_terms.py)

The external comparison uses the student selected on the fresh scaling test. `$selection` is the six-arm selection record, `$artifact` is its measured Q4 model directory, and `$native` is the winning cloud SLM’s `export-manifest.json`. `$batch` contains the preserved raw first local completions, including any truncated or unrenderable output. `paired_amie.py` verifies the training size and architecture, cloud job and prediction fingerprints, source and fact locks, Q4 digest and batch receipt. It aligns all 20 notes and freezes the masked review plan once. Only the `paired-grading/dataset` child contains reviewer inputs. On collection, supply each grader job name in the original order to reproduce the matched counts or build a targeted missing-verdict retry.

```powershell
python -B "$src/paired_amie.py" pack --batch $batch --artifact $artifact --scale-selection $selection --cloud-export $native
python -B "$src/paired_amie.py" collect amie-grades
```
