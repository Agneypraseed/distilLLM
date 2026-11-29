# Public source pool for the Qwen scaling holdout

The first 100 rows of [public-cases.jsonl](public-cases.jsonl) form the frozen holdout source set. It has 50 clinician-written notes from mock primary care consultations and 50 simulated inpatient notes from distinct synthetic patient families. The remaining 42 rows are reserves. GLM labeled the seven-section references for the selected notes. [Reference runs and hashes](../../research-writeup/evidence-ledger.md#nested-data-and-fresh-holdout)

| Public source | Used in holdout | Reserves | Dataset license | Pinned revision |
| --- | ---: | ---: | --- | --- |
| PriMock57 | 50 | 7 | CC BY 4.0 | `cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5` |
| NHS England Synthetic Clinical Notes, Silver release | 50 | 0 | MIT | `368a5bd2a55090a0bae3436f2823d606c5077158` |
| SimSUM | 0 | 35 | CC BY 4.0 | `fc27d1bf701bcda21da58e8c1e5b028ec7cf8b53` |

## Selection and provenance

- **PriMock57.** Alex Papadopoulos Korfiatis, Francesco Moramarco, Radmila Sarac, and Aleksandar Savkov released 57 mock remote consultations. Clinicians wrote the original consultation notes. The pool contains one note per consultation. The first 50 are determined by the ascending SHA-256 of their case IDs, and the remaining seven are reserves. The builder uses the `note` field of each JSON file. [Paper](https://aclanthology.org/2022.acl-short.65/) · [Pinned dataset](https://github.com/babylonhealth/primock57/tree/cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5/notes) · [Original license](https://github.com/babylonhealth/primock57/blob/cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5/LICENSE.md)
- **NHS England Silver.** William Poulett, Alice Waterhouse, Ben Wallace, Scarlett Kynoch, Amaia Imaz Blanco, Michael Spence, and Jonathan Pearson describe generating synthetic patient journeys and notes with GPT-4o. The pinned note CSV contains 1,602 rows for 50 distinct people across 69 admissions. The dataset card describes a 70-patient release. The observed distinct patient count determined this selection. Each selected `clean_note_text` belongs to a distinct synthetic person ID. Eligible notes have 85–400 words, at least one numeric vital, and at least one polarity or status term. Within each person, the deterministic ranking favors handovers, ward reviews and admission notes, then notes with more recorded vitals or polarity and status terms. Source group values are hashes of the original synthetic person IDs. [Data paper](https://arxiv.org/abs/2606.26879v2) · [Pinned dataset card and MIT declaration](https://huggingface.co/datasets/NHSEDataScience/synthetic_clinical_notes/blob/368a5bd2a55090a0bae3436f2823d606c5077158/README.md) · [MIT notice](LICENSE-NHS.txt)
- **SimSUM.** Paloma Rabaey, Stefan Heytens, and Thomas Demeester published 10,000 artificial respiratory encounters generated from an expert-defined Bayesian network and GPT-4o. The builder uses only the original `advanced_text` field, the compact note. It selects 35 records with at least 65 words, a numeric vital and a polarity or status term. Source IDs use the CSV index. Records sharing the same source symptom, diagnosis and underlying-condition variables count as one family. The structured variables inform eligibility for a distinct family and are excluded from the note input. [Paper](https://doi.org/10.1186/s13326-025-00341-6) · [Pinned dataset card and CC BY 4.0 declaration](https://huggingface.co/datasets/prabaey/simsum/blob/fc27d1bf701bcda21da58e8c1e5b028ec7cf8b53/README.md)

CC BY 4.0 applies to the reproduced PriMock57 and SimSUM data. [License terms](https://creativecommons.org/licenses/by/4.0/)

## Adaptation and checks

The builder normalizes line endings, trims surrounding whitespace, and restores known encoding errors in NHS punctuation and units. It masks names and administrative identifiers where present. Each case retains its source ID and a source link outside the note text. The selected corpus contains 103 name replacements and 50 credential-number replacements, all from the NHS dataset. The checks preserved numeric values outside the credential spans, common polarity and status terms, and original line breaks. The lowercase and whitespace-normalized check used the project’s exact-match and 0.8 word-trigram Jaccard rules. It found no duplicate against the 300 frozen test notes, the original 5,000 training notes, or another selected case.

The original benchmark already uses 200 of the 207 ACI-BENCH encounters. The seven unused encounters remain outside this scaling pool, yielding a fresh source mix. PriMock57 remote encounters may share case-card templates. The supplied corpus identifies distinct consultations. NHS reports that clinicians reviewed the generation pipeline, while the published Silver notes have no individual clinician review. SimSUM has narrower respiratory coverage and its notes were machine-generated. All three sources describe simulated encounters in UK English or English clinical documentation. Prior exposure to public notes during foundation-model pretraining or tuning is unknown.

## Reproduce

Download these exact source files into one directory and retain the filename in the first column.

| Local filename | SHA-256 | Download |
| --- | --- | --- |
| `primock57-cd2ac707.zip` | `c2927bfac46cf99b68a76e27b5aa688ddc655ea92f3b8f355316f0a597bc8aea` | [Pinned PriMock57 archive](https://codeload.github.com/babylonhealth/primock57/zip/cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5) |
| `nhs-silver-patients.csv` | `881daa1907b150545f96f3c0d6af1ae8363b0a81a56e14a80b55c49dcdb89853` | [Pinned NHS synthetic patients](https://huggingface.co/datasets/NHSEDataScience/synthetic_clinical_notes/resolve/368a5bd2a55090a0bae3436f2823d606c5077158/silver/patients.csv) |
| `nhs-silver-synthetic_clinical_notes.csv` | `2b33c63308c3dcdb6542d23b926acc570c235215eacc6975ac8b5879fca43299` | [Pinned NHS synthetic notes](https://huggingface.co/datasets/NHSEDataScience/synthetic_clinical_notes/resolve/368a5bd2a55090a0bae3436f2823d606c5077158/silver/synthetic_clinical_notes.csv) |
| `SimSUM.csv` | `759d6f880105ca00e0084796f7aa7b7139c63ed022e7573a79c3e61c5f1eb826` | [Pinned SimSUM archive](https://huggingface.co/datasets/prabaey/simsum/resolve/fc27d1bf701bcda21da58e8c1e5b028ec7cf8b53/SimSUM.csv) |

The [archived SimSUM data card](https://huggingface.co/datasets/prabaey/simsum/resolve/fc27d1bf701bcda21da58e8c1e5b028ec7cf8b53/README.md) at the same revision declares CC BY 4.0. Its SHA-256 is `39c9ff8dcd68d51d7b9aa45b2d0710d847039d49e4766dd5af475863a7a4316e`.

Run the builder from this directory.

```powershell
python -B build_public_holdout.py $downloadDir $frozenTest $frozenManifest --original-train $frozenTrain
```

The UTF-8 output has 142 case families and SHA-256 `73490442191eb96f1747f696261645e8e0a39923a62af1054a98c174c7b3dbc7`.
