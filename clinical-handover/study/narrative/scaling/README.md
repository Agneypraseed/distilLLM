# Narrative data scaling

The scaling study keeps the original 3,000 training pairs byte-identical. An ordered additional source bank binds each case to a labeling batch. The 7,000-row arm appends the first 4,000 approved additions. The 10,000-row arm uses the same prefix and appends a further 3,000 approved additions. A source bank row is an input candidate until it has a mechanically admissible High Thinking target and independent review. [Experimental protocol](protocol.md)

## Training data uploaded to Distil

| Training source | 3,000 notes | 7,000 notes | 10,000 notes |
| --- | ---: | ---: | ---: |
| MedDeID | 1,157 | 3,396 | 4,734 |
| MITRE Synthea encounters | 172 | 1,131 | 2,340 |
| Synthetic Hospital | 571 | 1,152 | 1,573 |
| Microsoft MTS-Dialog | 851 | 851 | 851 |
| SimSUM | 246 | 467 | 499 |
| ACI-BENCH | 3 | 3 | 3 |
| **Distinct case families** | **3,000** | **6,069** | **8,290** |

We downloaded all three training files from Distil, joined each note back to its source family, and verified that each larger file starts with every byte of the smaller file. The largest set contains at most three encounters from a family. All three datasets carry the same 100 held-out notes and references. Families in that test set are absent from training. [Dataset IDs, split hashes and counts](../../../research-writeup/narrative-study/results/scale-datasets.json)

Adding the final 7,000 pairs to the original 3,000 required considering 8,423 candidates in the frozen order. The expansion excluded 456 drafts on structural or source-number checks, 380 on the patient-attribution check, 439 on the independent reviewer’s substantive objections, and 148 for unresolved reviews. Increasing the dataset also changed the share of Synthea and MedDeID cases. [Training review counts](../../../research-writeup/narrative-study/results/scale-datasets.json) · [Source and attribution checks](attribution.md)

## Source order and evaluation protection

The bank begins with 53 previously reviewed labels that were left outside the 3,000-row cap. The next 384 inputs retain their original reserve order and existing job names. The untouched 3,587 reserve cases retain their relative order while alternating with new source cases. This matters because the reserve is predominantly MedDeID.

The new bank considers the verified source snapshots used in the original study, including later Synthetic Hospital visits from official training families and distinct SimSUM records. It checks the rest of the pinned SimSUM release for up to 800 more cases, with one available rendering per source record. It adds native encounters from separately seeded Synthea training populations. Each visit must pass the existing clinical note, identifier and provenance checks. A maximum of three encounters per family covers the original inputs and expansion together. The sampler also caps identical Synthea templates after masking dates and numbers at three. The notes keep their original date and value text. [Original source catalog and terms](../sources/README.md) · [Synthetic Hospital and MedDeID provenance](../../expanded-sources/README.md)

The historical benchmark and development notes, original narrative development and test notes, published holdout variants, 20 external AMIE cases and the separate 100-case scaling holdout are protected inputs. The bank rejects exact matches after word normalization, cases from protected families, and word-trigram set Jaccard similarity of 0.80 or greater. The index starts with all original training and reserve notes so repeated visits require distinct encounter text. Some cached sources appeared in a prior structured-output training set. The source manifest records this exposure separately. [Public holdout sources and licenses](../../scale-holdout/README.md) · [AMIE source methods](../sources/frontier-external/README.md)

### Frozen source bank

The bank contains 9,500 candidates across 7,361 distinct families, including the 53 already approved labels. The other candidates require their own label and review checks. The combined training lineage has at most three encounters from any one family.

| Source | Candidates |
| --- | ---: |
| MedDeID | 3,877 |
| Synthea native encounters | 4,194 |
| Synthetic Hospital | 1,098 |
| SimSUM | 331 |
| Total | 9,500 |

Synthea contributes 3,831 cases from the three new populations and 363 additional encounters from the older training-only seed. The original 3,000 training rows have SHA-256 `2cb0b10e32033c4aedf2afb2dd2b4217ee2b7e9033aae742bd8c7eef14ab4d76`. The full ordered source bank has SHA-256 `795f41e513f118bdccb8e019c0030b47013d76a179a029fcf43f9c50de44bec9`. An independent exhaustive comparison of 950,000 candidate and fresh-holdout pairs found zero exact, near or family matches at the defined threshold. Shared simulator and note styles can still affect the interpretation of source-level results. [Aggregate source-bank record](source-bank.json)

The fresh holdout contains 25 independent families each from MedDeID, MTS-Dialog, Synthetic Hospital and Synthea. Its Synthea cases come from a separate Massachusetts cohort with patient seed `74191637` and clinician seed `38172461`. The holdout source manifest has SHA-256 `c9e0c5c2b36e4ee281355ba0f0c67667a97d3606d2255e1b0695b26a846bf5b2`. [Fresh holdout methods](holdout.md)

MedDeID, SimSUM and MTS-Dialog carry CC BY 4.0 terms. Synthetic Hospital's author terms permit research training on the official training split and exclude clinical decision-making. The Synthea generator is Apache-2.0, and MITRE permits research use of the simulated records. [MedDeID and Synthetic Hospital source terms](../../expanded-sources/README.md) · [SimSUM data card](https://huggingface.co/datasets/prabaey/simsum/blob/fc27d1bf701bcda21da58e8c1e5b028ec7cf8b53/README.md) · [Original MTS-Dialog release](https://github.com/microsoft/MTS-Dialog) · [MITRE synthetic data terms](https://synthetichealth.github.io/synthea/)

## Pinned Synthea expansion

Use the same official Synthea v3.3.0 JAR, native encounter output and source-line cleaning as the 3,000-row study. The generator is pinned to commit `995cf2fd33e67918d4e33110d9f68ad248002221` and JAR SHA-256 `8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445`. Each population contains 1,200 simulated US patients aged 25–85, with reference and end date 2024-12-31. These encounters come from simulation modules. The chosen holdout uses another population and seed. [Original Synthea license and rendering](../sources/README.md) · [MITRE synthetic research data terms](https://synthetichealth.github.io/synthea/)

| Training population | Patient seed | Clinician seed | Bank candidates | Candidate families |
| --- | ---: | ---: | ---: | ---: |
| Massachusetts, earlier training seed | 2,711,617 | 7,731,589 | 363 | 204 |
| Pennsylvania | 4,367,311 | 8,763,311 | 1,368 | 848 |
| Ohio | 4,367,321 | 8,763,321 | 1,263 | 794 |
| North Carolina | 4,367,359 | 8,763,359 | 1,200 | 778 |

Generate each of the three new cohorts with this PowerShell command using Java 17. Set `$state`, `$patientSeed`, and `$clinicianSeed` for the corresponding row. Keep these files in private scratch because the native export includes synthetic identifiers before filtering. The same filter recovers extra encounters from the original 350-patient Massachusetts cohort.

~~~powershell
$tools = 'clinical-handover/study/narrative/scaling'
$study = Join-Path (Resolve-Path '..') '.trial-tools/narrative-study'
$out = "$study/scaling"
$jar = "$study/sources/synthea/synthea-v3.3.0.jar"
$native = "$out/sources/synthea-native/$patientSeed"
$expected = '8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445'
if ((Get-FileHash -LiteralPath $jar -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'Wrong Synthea release' }
if (Test-Path -LiteralPath $native) { throw 'Use a fresh native output directory' }
java -Xmx3g '-XX:ActiveProcessorCount=4' -jar $jar -s $patientSeed -cs $clinicianSeed -r 20241231 -e 20241231 `
  -p 1200 -a 25-85 -o false --generate.thread_pool_size=3 --generate.log_patients.detail=none `
  --exporter.use_uuid_filenames=true --exporter.text.per_encounter_export=true --exporter.fhir.export=false `
  --exporter.hospital.fhir.export=false --exporter.practitioner.fhir.export=false --exporter.metadata.export=false `
  --exporter.years_of_history=5 "--exporter.baseDirectory=$native" $state
if ($LASTEXITCODE -ne 0) { throw 'Synthea did not complete' }
Set-Content -LiteralPath "$native/export-complete.txt" -Encoding ascii -Value "Synthea v3.3.0 $state $patientSeed $clinicianSeed"
python -B "$tools/bank.py" extract --native $native --seed $patientSeed --out "$out/sources/synthea-$patientSeed"
~~~

## Prepare the native inputs

Use the previously verified private study cache and verify the digest of the published holdout exclusion artifact before assembling. Reserve and new source labels use the fixed-input teacher-evaluation interface with GLM 5.3 High Thinking. Scores against the interface placeholder are discarded. The bundle's per-case numbering binds later labels to the original note and the existing structural and independent gates.

~~~powershell
python -B "$tools/reserve.py" --study $study --out $out
python -B "$tools/bank.py" extract --native "$study/sources/synthea/native-us-350" --seed 2711617 --out "$out/sources/synthea-2711617"
python -B "$tools/bank.py" extract --native "$out/sources/synthea-native/4367311" --seed 4367311 `
  --preview-sample --out "$out/sources/synthea-4367311-preview-4096"
$holdout = "$out/holdout/exclusions.jsonl"
$holdoutSha = '74a9c08079cf915a923c6250dcf240f264fc54f097842a16baa3d66c48baf770'
$history = Join-Path (Resolve-Path '..') '.trial-tools/study-run'
python -B "$tools/bank.py" assemble --study $study --historical $history --out $out `
  --holdout $holdout --holdout-sha256 $holdoutSha --seed 2711617 4367311 4367321 4367359 --target 9500
python -B "$tools/audit_bank.py" --study $study --public-json "$tools/source-bank.json"
~~~

The early hospital preview can use `--hospital-only` before Synthea parsing finishes. The two-source preview uses `--preview` with 4,096 hash-ranked raw encounter files from Pennsylvania. An initial 2,048 files yielded only 113 eligible candidates, so the preview extended the same ranking before any Synthea labeling. The `--simsum-preview` run selected 93 unused cases from the original cached candidates and 35 further cases from the pinned publisher release. The full bank verifies the early Synthea source snapshot against the completed extraction and reconstructs the same 128 cases per preview source. Each named `scale-label-*` batch has its own `partitions/NAME/{inputs,manifest}.jsonl` and `bundles/NAME/`. The final `expansion-order.jsonl` assigns every case its exact ordering, source, hashes and batch. The `bank-summary.json` records aggregate composition and the source verification receipts.
