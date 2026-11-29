# Training a model to write the handover

Given a clinical note, the student writes one to three connected paragraphs for the clinician taking over care. Each paragraph identifies the numbered source excerpts supporting its claims. The offline app renders the prose and lets the reader inspect the original wording. For example, a pending ECG stays pending, and a parent’s medication history stays attributed to the parent. [Task and grading rubric](job_description.json) · [Offline app contract](../../offline/narrative.py)

## The experiment

GLM 5.3 High Thinking writes candidate targets from public source notes on Distil Labs. We compare Qwen3-0.6B, Qwen3.5-0.8B, Qwen3.5-2B and Qwen3.5-4B with the same source notes, accepted targets and evaluation prompt. The common settings are two epochs, a per-device batch of one, sixteen gradient-accumulation steps and a learning rate of 0.0002. GLM 5.3 Low Thinking supplies the platform’s reference-based score. An independent Kimi K3.1 Pro review checks each audited report against its actual note. [Configuration](config.yaml) · [Evaluation methods](evaluation/README.md)

The final training upload contains **3,000 handovers from distinct case families**, all written by GLM 5.3 High Thinking. We checked paragraph structure and cited numbers against the source note, then used an independent GPT-OSS-120B review to screen the prose for material omissions and unsupported claims. Of the selected targets, 2,546 passed on the first attempt, 276 came from revisions, and 178 came from the frozen reserve. We kept 60 development cases and 200 test cases apart from training. [Verified dataset counts and hashes](../../research-writeup/narrative-study/results/dataset-composition.json) · [Source research and licences](sources/README.md) · [Target screening](label_gate.py)

The held-out sources are Microsoft MTS-Dialog, Synthetic Hospital, MedDeID and fresh MITRE Synthea simulations. The blind audit uses 15 notes per source. Each has a different source family. Judges receive each note with its numbered excerpts, and candidate identities are hidden. The scaled comparison uses a fresh holdout and the same source-first ranking rule. [Audit protocol](evaluation/README.md) · [Study article](../../research-writeup/narrative-study/article.md)

A separate exploratory teacher check uses 20 published simulated visits from Google DeepMind and Google Research’s longitudinal AMIE study. Across five specialties, the panel includes ten cases from Canada and ten from India. Only the simulated patient’s self-contained statements enter the handover prompt. The 63 retained turns were checked against their original speaker and position. [AMIE panel, attribution and reproduction](sources/frontier-external/README.md)

## Download the selected adapter

The selected prose checkpoint is Qwen3.5-4B trained on 3,000 examples. Its Distil job is `c987fe1e-3034-4a23-a0fa-f37f9121acdb`. With an authenticated Distil Labs account that has access to that job, download its adapter archive and training configuration.

```powershell
distil slm download --destination .\clinical-handover-narrative c987fe1e-3034-4a23-a0fa-f37f9121acdb
```

The 359,823,360-byte native archive contains the rank-64 LoRA adapter, inference client and model licenses. Use the Qwen3.5-4B base and the exact training task for reproduction. The archive grant covers noncommercial research within the U.S. and EEA, subject to its terms. Distil's published R&D terms restrict third-party access. The repository publishes the code and aggregate results. [Training task](job_description.json) · [Archive and license checksums](../../research-writeup/narrative-study/results/scale-checkpoint.json) · [Distil download instructions](https://www.distillabs.ai/docs/deployment/local-deployment/) · [Distil terms](https://www.distillabs.ai/terms-and-conditions/)

## Running the study

Use `data_build.py` to prepare the input splits, `label_batches.py` to partition labeling requests, and `cloud_inputs.py` to build Distil upload directories. `distil_jobs.py` records the provider’s quote and job receipt for each operation. `wave.py` quotes, launches and collects independent jobs. Queries, predictions, weights and identifiable billing details stay in the private run directory. Each tool prints its arguments with `--help`.

To reconstruct the original splits, the builder needs the pinned source snapshots and the earlier note inventory used to detect cross-study overlap. It validates their digests before selecting cases. The source guide includes the Synthea generator version, seeds and release hashes. A clean repository checkout contains the builders and source citations. The raw historical inventory lives in the research workspace. [Public source acquisition](../expanded-sources/README.md) · [Historical holdout inventory](../scale-holdout/README.md) · [Synthea generation](sources/README.md)

From the repository root, with those inputs available, run the three commands in order.

```powershell
$narrativeRun = '../.trial-tools/narrative-study'
$priorStudy = '../.trial-tools/study-run'
$builder = 'clinical-handover/study/narrative/data_build.py'
python $builder smoke --run $priorStudy --out "$narrativeRun/inputs"
python $builder full --run $priorStudy --out "$narrativeRun/inputs" --synthea-dir "$narrativeRun/sources/synthea/release-us33"
python $builder verify --run $priorStudy --out "$narrativeRun/inputs"
```

`cohort.py` freezes a single checked upload and creates a separate config for each student size. After checkpoint selection, the CPU tools build the Q4_K_M model, run the timing panel and accept a note from a file or stdin. [Offline handover commands](offline/README.md)

The paired comparison resamples the same held-out case families within each of the four test sources. It reports a 95% interval for each tuned student's judge-score difference from the first teacher run. To reproduce it from the verified private per-case scores, run the following from the repository root.

```powershell
$study = 'clinical-handover/study/narrative'
$results = 'clinical-handover/research-writeup/narrative-study/results'
python "$study/evaluation/paired_intervals.py" --measure $measuredDirectory `
  --teacher-baseline "$results/teacher-baseline.json" --native "$results/native-scores.json" --out "$scratch/paired-intervals.json"
```

The earlier 18,319-row checkpoint learned seven-section extraction. Its [published report](../../research-writeup/article.md) and [six-note narrative check](../../research-writeup/results/offline-narrative-smoke.json) describe that checkpoint. This study measures direct training on cited prose. All clinical accuracy estimates depend on the measured cases and named reviewer.
