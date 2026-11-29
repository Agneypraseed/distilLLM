# Fresh evaluation for 3,000, 7,000 and 10,000 training examples

Both finalist architectures use the same 100 new English notes at every training size. Each source contributes 25 distinct encounter, simulated-patient or author-defined scenario families. Fifteen cases per source enter a separately locked, 60-case source-first audit. The team chose these source quotas before seeing results from any scaled student.

| Source | Input material | Eligibility |
| --- | --- | --- |
| Microsoft MTS-Dialog | Published artificial patient–doctor conversation | Official test splits only. Each selected dialogue has a different published encounter ID. The selector also checks for repeated detailed clinical-note targets that could connect superficially different dialogues. [Microsoft MTS-Dialog](https://github.com/microsoft/MTS-Dialog) |
| MedDeID | De-identified English clinical documents from simulated scenarios | Drawn from the earlier reserved test partition of the publisher’s development corpus. Its separate de-identification benchmark stays sealed. [MedDeID corpus](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus) |
| Synthetic Hospital | Observed encounter notes with provider and encounter-date headers removed | Public evaluation patients in v1.3 only. The patient family covers all their encounters. No question answers, future outcomes or sealed benchmark records enter a prompt. [Published release](https://github.com/sparkcpark/synthetic_hospital/releases/tag/v1.3) |
| MITRE Synthea | Native per-encounter text from a fresh 85-patient Massachusetts simulation | A dedicated patient and clinician seed, independently of the training simulations. At most one patient and one normalized clinical template per selected case. The renderer keeps the native encounter and continuing-care sections and recorded units. [Synthea project](https://synthetichealth.github.io/synthea/) · [Pinned generator](https://github.com/synthetichealth/synthea/releases/tag/v3.3.0) |

The selector rejects source-family and case matches with the primary cohort, its reserve, known historical training and evaluation, and the separate Google AMIE panel. It compares normalized note text, then checks whole-note word-trigram Jaccard similarity at 0.8. A second implementation rechecks every selected note against all comparison inputs. The 142 archived UK/SimSUM holdout candidates, including their unused reserves, enter the comparison. Some of these previously reserved sources also appear in the historical evaluation count. Distinct document families in a simulated corpus still share the publisher’s style. The source-first results measure transfer to new cases within these record types.

`manifest.jsonl` binds each note to its native source, group, split and checksum. `inputs.jsonl` holds only numbered text for the model. `exclusions.jsonl` supplies raw notes, digests and family IDs for the training-bank overlap check. All three files live in private study scratch. `source-lock.json` records counts, seeds, source hashes and the checks for earlier exposure. The machine-readable source credits travel in the native bundle’s generation-only field. The teacher receives the original application prompt. The reference-acquisition interface uses a placeholder completion and its scores are discarded. [Distil job description fields](https://www.distillabs.ai/docs/reference/job-description/)

The frozen 100 span six MedDeID document types, nine MTS-Dialog conversation topics and seven Synthea encounter settings. Synthetic Hospital contributes 12 emergency, 12 outpatient and one inpatient note. The final overlap scan covered 7,487 primary study notes, 20,508 historical rows, the 142 archived UK/SimSUM panel and reserve rows, and all 20 AMIE cases. The 100-source manifest SHA-256 is `c9e0c5c2b36e4ee281355ba0f0c67667a97d3606d2255e1b0695b26a846bf5b2`. The blind 60-case lock SHA-256 is `6f8f42cc620d35722560671270c01cce0e75a76c150273bf5b271204927d0812`.

## Reproduce

Run from the checkout with the pinned primary-study inputs and historical anchors available. The original MITRE v3.3.0 JAR has SHA-256 `8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445`. The local source builder checks the native text-file-set digest after generation. [Existing Synthea source preparation](../sources/README.md)

```powershell
$run = (Resolve-Path '../.trial-tools/narrative-study').Path
$hold = Join-Path $run 'scaling/holdout'
$native = Join-Path $hold 'massachusetts-native'
$jar = Join-Path $run 'sources/synthea/synthea-v3.3.0.jar'
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $jar).Hash -ne '8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445') { throw 'Unexpected Synthea JAR' }
if (Test-Path -LiteralPath $native) { throw 'Use a fresh destination for native generation' }
java -Xmx2g -jar $jar -s 74191637 -cs 38172461 -r 20241231 -e 20241231 -p 85 -a 25-85 -o false `
  --generate.thread_pool_size=2 --generate.log_patients.detail=none --exporter.use_uuid_filenames=true `
  --exporter.text.per_encounter_export=true --exporter.fhir.export=false --exporter.hospital.fhir.export=false `
  --exporter.practitioner.fhir.export=false --exporter.metadata.export=false --exporter.years_of_history=5 `
  "--exporter.baseDirectory=$native" Massachusetts
python -B clinical-handover/study/narrative/scaling/holdout.py build
python -B clinical-handover/study/narrative/scaling/holdout.py bundles
```

Prepare GLM 5.3 High fixed-input reference predictions from `bundles/scale-fresh-references`. The `source-inventory/dataset` directory is the independent Kimi K3.1 Pro bundle. Each inventory row contains the source alone, with no reference answer or student response. `blind-lock/lock.json` fixes the exact 60 cases. The original 200-note study test, its primary 60-case audit and the separate 20-case AMIE transfer test keep their own denominators.

`holdout_references.py acquire` verifies the High submission, terminal receipt and original numbered source for each reference. The offline parser checks the paragraph schema, evidence IDs and numbers. When a spelled-out date matches an ISO date in the paragraph’s cited source, the tool restores that literal and records the old and new hashes. Other unresolved cases enter a fixed-source High retry. Once all 100 references pass these checks, a separate GPT-OSS review reads each source and candidate. `holdout_references.py quality` checks the reviewer’s ID and literal evidence, and prepares the unresolved or challenged cases for source adjudication. It also flags references that introduce gendered terms absent from the source and checks person attribution in MTS-Dialog references containing those terms. The adjudication ledger records original and final reference hashes and identifies local AI edits or replacements. `holdout_references.py inventory` checks the independent Kimi source facts and their exact anchors and prepares a source-only retry if needed. Review was conducted by AI. Clinical validation would require qualified human reviewers.

The frozen reference file contains all 100 cases. Fifteen targets used source-matched ISO date restoration. Six of the seven remaining native failures passed after a fixed-input High retry, and a source-bound edit restored the spoken age in the seventh. GPT-OSS then accepted 90 references, flagged four, and returned six verdicts whose echoed identifiers failed validation. A local AI source review covered those ten and 20 extra references flagged for person attribution. It changed wording or citations in 28 of the 30 reviewed cases. Across both stages, 40 distinct final references contain a documented local change. The final test SHA-256 is `1b825577c3a068e3d29c2dc631a695511c665fca7111fa28076ab591c8a891d7`. The note-free quality certificate SHA-256 is `71ca4fe800bdda4f57d1df46cf7ede45398effb860f30255be682cd846bf05a0`.

Kimi’s source-only review produced 935 facts across the 60 audit cases, marking 576 critical. The initial job supplied 46 complete inventories; two unchanged retries recovered 12 and two. Every fact carries a literal quote in its numbered source. Synthetic Hospital accounted for 317 facts, MedDeID for 289, Synthea for 252 and the shorter MTS-Dialog conversations for 77. Compare per-note pass rates alongside fact-level results so longer records do not dominate the interpretation. The fact-lock SHA-256 is `c801cb4127b6ab3d2bce8b5f92cd41bcfdf97f0f1c74716aa7d7c3cb5df4aff9`.
