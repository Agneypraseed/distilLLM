# Source notes for the grounded narrative study

## MITRE Synthea encounter notes

Synthea generates synthetic patients and their encounter records from clinical simulation modules. We used native per-encounter text, with dated observations, verbatim values and units, encounter actions, and conditions and medications listed as continuing at the encounter. The output measures performance on a simulated record style. Its templated disease trajectories and US setting limit generalization to clinician-authored notes. [Synthea project and data-use statement](https://synthetichealth.github.io/synthea/) · [Synthea methods paper](https://academic.oup.com/jamia/article/25/3/230/4098271)

Google’s card identifies Synthea FHIR records as the source of its EHR Dataset 1 question–answer material and lists 19 patients and 200 questions per patient in its test split. Google reports that the original MedGemma release used EHR data for training its 27B multimodal variant. The notes here come from a new Massachusetts cohort. Google’s exact cohort, QA labels, and native splits were unavailable, so this is source-family provenance and does not establish dataset identity or disjointness with a frontier model’s training data. [Google MedGemma model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) · [Google Research release description](https://research.google/blog/medgemma-our-most-capable-open-models-for-health-ai-development/)

The exporter and its templates are Apache-2.0. MITRE states that generated patient data are synthetic and freely usable for research without privacy and security restrictions that apply to actual health records. The selected cohort includes only simulated notes. Distil Labs’ customer-data terms require rights to transmit, reproduce, and adapt submitted data for training, and exclude identifiable personal information unless a separate data-processing agreement permits it. This source assessment covers the selected inputs. Distil model weights and deployment have separate terms. [Pinned Synthea license](https://github.com/synthetichealth/synthea/blob/995cf2fd33e67918d4e33110d9f68ad248002221/LICENSE) · [MITRE synthetic data overview](https://mitre.github.io/fhir-for-research/modules/synthea-overview) · [Distil Labs terms §6](https://www.distillabs.ai/terms-and-conditions/)

### Reproduce the selected input files

Use Java 17 or later and the [official Synthea v3.3.0 binary](https://github.com/synthetichealth/synthea/releases/download/v3.3.0/synthea-with-dependencies.jar). The release maps to `995cf2fd33e67918d4e33110d9f68ad248002221`. The downloaded release asset measured 182,655,376 bytes with SHA-256 `8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445`. The release did not supply a digest for this asset. [Synthea release](https://github.com/synthetichealth/synthea/releases/tag/v3.3.0) · [Synthea CLI guide](https://github.com/synthetichealth/synthea/wiki/Basic-Setup-and-Running)

Run from the repository root with a new output directory. The raw text contains synthetic names, provider information, and a snapshot whose age refers to the end of simulation. Keep that raw export in scratch and pass only the selected notes to the study assembler.

```powershell
$jar = 'D:/Me/Hacks/distilLLM/.trial-tools/narrative-study/sources/synthea/synthea-v3.3.0.jar'
$native = 'D:/Me/Hacks/distilLLM/.trial-tools/narrative-study/sources/synthea/native-us-350'
$selected = 'D:/Me/Hacks/distilLLM/.trial-tools/narrative-study/sources/synthea/release-us33'
$expected = '8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445'
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $jar).Hash.ToLowerInvariant() -ne $expected) { throw 'Synthea digest mismatch' }
if (Test-Path -LiteralPath $native) { throw 'Choose a fresh Synthea output directory' }

java -Xmx3g -jar $jar -s 2711617 -cs 7731589 -r 20241231 -e 20241231 `
  -p 350 -a 25-85 -o false --generate.thread_pool_size=3 --generate.log_patients.detail=none `
  --exporter.use_uuid_filenames=true --exporter.text.per_encounter_export=true --exporter.fhir.export=false `
  --exporter.hospital.fhir.export=false --exporter.practitioner.fhir.export=false --exporter.metadata.export=false `
  --exporter.years_of_history=5 "--exporter.baseDirectory=$native" Massachusetts
python -B clinical-handover/study/narrative/sources/prepare_synthea.py `
  --encounters "$native/text_encounters" --out $selected
```

The selection reads the native `ENCOUNTER` and `CONTINUING` blocks, removes empty headings and layout whitespace, and strips facility names and the export-wide demographics and allergy snapshot. It preserves clinical lines, dates and measurement units in each retained section. Continuing conditions and medications are those the exporter reports as active across the encounter. The encounter-level medication block does not alone prove current use or administration. The corpus covers ordinary care documentation and contains no new biomedical protocols. [Pinned TextExporter](https://github.com/synthetichealth/synthea/blob/995cf2fd33e67918d4e33110d9f68ad248002221/src/main/java/org/mitre/synthea/export/TextExporter.java)

The generator produced 17,735 encounter files from 350 simulated patient families. The filter accepted 4,650 notes, excluded 7,806 with insufficient encounter evidence, and excluded 5,279 longer than 3,000 characters. The raw file-set hash was `e20781113e02fa58c1dea65e473ab00613b3bcdab4c459bae2dcd03007bf385f`. Stable patient hashes determine the split before selection. The sampler balances eligible encounter settings and caps repetitive templates, with at most one note per held-out family and three candidates per training family. The final study assembler may further subsample this source, including limiting training to a single encounter per family.

| Local source file | Candidate rows | Distinct synthetic patient families | SHA-256 |
| --- | ---: | ---: | --- |
| `synthea-train.jsonl` | 600 | 225 | `2a300036405f9b9b6539e071e687b3a9b4a1198fdf39bca55db58481876d9dc0` |
| `synthea-holdout.jsonl` | 75 | 75 | `b968628fab55fb8d1cbdc19b5b90fa4dd51eb3a0c0111dbb04f5c3ea23af8b1a` |

The combined selection includes ambulatory, emergency, inpatient, outpatient, urgent-care, virtual and wellness encounters. Source notes and gold narrative labels are separate deliverables. The selector checks that families and note digests are disjoint across splits. `synthea-selection.json` records per-setting counts and content digests. It and both JSONL files reproduced byte for byte from the native exports, with selection manifest SHA-256 `7f0af55c0a6a5afa268dec45ab7d13afcfaadbe023861591cb22d1c64dfa8bd1`.

## Frontier and international source review

The frozen narrative cohort includes a first-party Microsoft encounter-dialogue release. A separate external panel contains 20 source-only cases from Google DeepMind and Google Research’s published disease-management evaluation, with ten cases each from Canada and India. Each panel has its own source hashes and denominators. [Google AMIE external panel and reproduction](frontier-external/README.md)

| Candidate | Primary evidence | Study decision |
| --- | --- | --- |
| Google Med-PaLM and MultiMedQA | MultiMedQA combines existing exam, research and consumer QA benchmarks with Google’s HealthSearchQA consumer questions. [Google Research](https://research.google/pubs/large-language-models-encode-clinical-knowledge/) · [Med-PaLM 2 paper](https://doi.org/10.1038/S41591-024-03423-7) | Comparison and methods background. Consumer questions and answer targets do not constitute encounter source notes. |
| MedQA clinical vignettes | Original repository carries an MIT license. The paper identifies US questions from MedBullets, AMBOSS and Lecturio, mainland Chinese questions from Offcn, and Taiwanese questions from the examination ministry. The authors cite fair use when describing altered answer options. [Original repository](https://github.com/jind11/MedQA) · [Original paper and source list](https://www.mdpi.com/2076-3417/11/14/6421) | Excluded from uploaded data. Rights for cloud training and adaptation of third-party question text were not established. Correct answers and distractors would also introduce claims outside any source vignette. |
| Google AMIE diagnostic study (2025) | AMIE reports training with 65 clinician summaries of MIMIC-III notes and a separately licensed 98,919-transcript corpus. It publishes links to UK examination scenarios used in evaluation. [AMIE paper and data availability](https://www.nature.com/articles/s41586-025-08866-7) · [PhysioNet guidance](https://www.physionet.org/news/post/llm-responsible-use/) | Excluded from cloud training because the necessary permissions for those third-party materials were unverified. |
| Google AMIE disease-management study (2026) | The authors released longitudinal simulated encounters in Supplementary Data 3 under the article’s CC BY 4.0 terms. [Primary paper and supplement](https://doi.org/10.1038/s41586-026-10764-5) | Selected patient turns from 20 evaluation scenarios for external coverage. This pack contains zero primary training, development or test rows. |
| Stanford MedAlign | Stanford’s clinician-authored benchmark includes 983 instructions and 46,252 EHR notes, with credentialing and an institutional data-use agreement. [Original release repository](https://github.com/som-shahlab/medalign/) · [Stanford data access summary](https://hai.stanford.edu/news/advancing-responsible-healthcare-ai-longitudinal-ehr-datasets) | Excluded. Its public instructions do not supply the restricted encounter records. |
| Google SCIN | Volunteers contributed self-reported dermatology fields and images. Dermatologists supplied labels in a separate table. The data have a dedicated license. [Dataset schema](https://github.com/google-research-datasets/scin/blob/main/dataset_schema.md) · [SCIN Data Use License](https://github.com/google-research-datasets/scin/blob/main/LICENSE) | Excluded from the note corpus. The release documents questionnaire fields and image labels, without independent encounter prose. |
| Microsoft MTS-Dialog | The original Microsoft release contains short dialogues paired with clinical-note sections and provides a data license. [Original release and license](https://github.com/microsoft/MTS-Dialog) | The frozen inputs contain **916 candidate training dialogues, 26 development dialogues and 80 test dialogues**. We used dialogue text and preserved protected source families. Training-label acceptance is measured separately. |
| Meta Llama and Meditron | Meta discloses aggregate Llama 3 data scale and general source categories. Meta documents Meditron as an externally developed EPFL/Yale adaptation with a curated medical corpus. [Llama 3 technical report](https://arxiv.org/abs/2407.21783) · [Meta’s Meditron account](https://ai.meta.com/blog/llama-2-3-meditron-yale-medicine-epfl-open-source-llm) | Comparison background. No named Meta-owned encounter-note training release was verified. A guideline, benchmark score, or use of the same base architecture does not establish encounter-source provenance. |
| Synthea Coherent Data Set | MITRE independently publishes linked synthetic FHIR records and native clinical notes under CC BY 4.0. The note can be read from a published FHIR `DocumentReference` attachment. [AWS Open Data Registry](https://registry.opendata.aws/synthea-coherent-data/) · [Original paper and attribution](https://doi.org/10.3390/electronics11081199) | Verified alternative. It was excluded from the selected source pool to keep the pipeline on native encounter exports from one pinned generator. A future evaluation should check template overlap before introducing it as an independent source. |

Prior-study UK `PriMock57` and NHS England notes are additional international evidence sources already bound to separate evaluations. Their presence in the earlier study does not make them fresh cases for this study, and test families must remain disjoint from training. [Earlier public holdout methods](../../scale-holdout/README.md)
