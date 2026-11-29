# Grounded narrative evaluation

Run these commands from this directory, with raw notes, responses and individual verdicts stored in a private workspace. The earlier seven-section study has a separate dataset and score. This evaluation never calls a model or uploads data.

## Freeze the notes first

Use one source manifest for each split. Each row contains `case_id`, `source_type`, globally unique `source_group`, `split`, exact unnumbered `note`, `note_sha256`, `numbered_note_sha256`, `excerpt_count` and `previous_exposure`. The input file has one Distil user message for each test row, in the same order. The validator regenerates numbering with the [offline app](../../../offline/narrative.py) and requires an exact match. It checks exact normalized text, word-trigram Jaccard similarity of at least 0.8 and case families across the three splits. Earlier-study exposure needs the source curator’s upstream checks and is carried into the manifest.

```powershell
python -B evaluate.py freeze --train TRAIN_MANIFEST --development DEV_MANIFEST --test TEST_MANIFEST --inputs TEST_INPUTS --audit-count 60 --out SOURCE_LOCK_DIR
```

The sampler ranks unique case families by a fixed hash and cycles through source types. A case must be marked `no_prior_case_or_family_match` to enter the audit. Optional repeated `--quota SOURCE=N` arguments fix explicit strata. Set sample size, strata, and planned comparisons before viewing test responses. Keep `lock.json`, original inputs, and `source-review.jsonl`. No candidate response appears in this packet.

The study selects among Qwen3-0.6B, Qwen3.5-0.8B, Qwen3.5-2B and Qwen3.5-4B on the same locked 60 notes. Rank by critical-error case rate, then source-grounded pass rate, then smaller size. A missing or unusable report counts against the first ranking criterion and is reported separately from a confirmed clinical content error. Leave the ranking unresolved while any tuned arm lacks a valid judgment for an otherwise usable candidate. The provider judge and any matched base response results provide context.

## Accept cloud targets and match exports

```powershell
python -B evaluate.py collect-labels --split train --manifest TRAIN_MANIFEST --rows DISTIL_LABELS --out LABEL_SCREEN_DIR
python -B evaluate.py validate-rows --split test --manifest TEST_MANIFEST --rows FINAL_TEST --require-references
python -B evaluate.py measure --lock LOCK --manifest TEST_MANIFEST --inputs TEST_INPUTS --references FINAL_TEST --arm teacher=TEACHER_EXPORT --arm qwen4b=TUNED_EXPORT --compare teacher=qwen4b --out MACHINE_DIR
```

`collect-labels` joins even reordered exports and records missing, duplicate, unmatched or rejected rows. Its mechanical acceptance requires the one-to-three prose paragraph JSON, unique valid citation indexes, located numeric literals and app rendering. Source fidelity and comprehensiveness still require review. `measure` verifies every exported system, user and reference message against the fixed prompt and final test file. Missing output rows remain in the denominator. Distil reports both `llm-as-a-judge` and `llm-as-a-judge-reference-free` in current exports. Select the study’s recorded metric with `--metric`. A paired score counts only notes with both scores and includes the omitted count. Read the native aggregate base scores separately. Paired base comparisons require a matched base response archive with its inference settings documented. [Distil training exports](https://www.distillabs.ai/docs/build/model-training/)

### Repair provider references before evaluation

`reference_repair.py prepare --scratch STUDY_SCRATCH --edits PRIVATE_EDITS --out STAGE_DIR` reads the checked development and test reference exports. It allows an exact calendar date to be displayed in the source's ISO form if that literal occurs in an excerpt already cited by the paragraph. Manually reviewed citation or formatting fixes require the original target hash and explicit source evidence. The command writes an operation ledger, ordered approved references and a High Thinking bundle with only unchanged numbered source input for the remaining cases. `reference_repair.py merge --scratch STUDY_SCRATCH --stage STAGE_DIR --export NATIVE_TEACHER_RETRY --out MERGED_DIR` verifies the correction task and exact input joins, rechecks each reply and reports whatever remains. `reference_repair.py finalize --scratch STUDY_SCRATCH --stage STAGE_DIR --merged MERGED_DIR --export NATIVE_TEACHER_RETRY --edits PRIVATE_FINAL_EDITS --out FINAL_DIR` applies approved exact source wording to the residual defects and preserves the original order. Run the independent fidelity review before freezing final reference targets.

`reference_review.py packet --split test --scratch STUDY_SCRATCH --out PACKET_DIR` reconstructs the checked GPT-OSS review from its native export and extracts only flagged or unresolved rows. Apply the same command to development. `reference_review.py finalize --scratch STUDY_SCRATCH --adjudications PRIVATE_ANNOTATIONS --out REFERENCE_DIR` validates every flagged disposition against the exact source and target hashes, preserves the agreed order, and writes the source-bound adjudication ledger. The ledger distinguishes cleared flags, confirmed findings and unusable reviews, and records any local edit or replacement authorship.

## Lock the independent inventory

The source reviewer works from numbered notes only. Record distinct atomic facts with precise meaning, category, materiality and exact evidence. Capture who reported an event, the time, uncertainty and whether an action was completed when those qualifiers matter. Each fact uses `fact_id`, `statement`, `distinction`, `critical` and an `evidence` array of `{source, quote}`. An evidence quote must be an exact substring of the identified excerpt. A case may have zero critical facts. Use the same approved inventory for every arm. Source inventory review by a person or an LLM is labeled as such and does not establish clinical validity.

```powershell
python -B blind.py pack-inventory --lock LOCK --manifest TEST_MANIFEST --inputs TEST_INPUTS --reviewer INDEPENDENT_INVENTORY_MODEL --out INVENTORY_DIR
python -B blind.py lock-inventory --lock LOCK --manifest TEST_MANIFEST --inputs TEST_INPUTS --inventory-plan INVENTORY_PLAN --export INDEPENDENT_INVENTORY_EXPORT --out FACTS_DIR
```

For a manually reviewed ledger, replace `--inventory-plan` and `--export` with `--ledger SOURCE_FACTS_JSONL --reviewer REVIEWER --reviewer-kind independent_human_source_review`. Use `independent_ai_source_review` for source facts reviewed by an independent AI outside the native bundle. Include only `{case_id,note_sha256,facts}` per row. Freeze all facts before candidate grading. The optional provider bundles use a dummy interface reference. Their judge scalars have no role in the audit.

`retry-inventory` accepts the independent inventory plan and one or more `--export` arguments. It packages only missing or invalid replies with unchanged prompts and rubric. Pass the original then retry exports to `lock-inventory` in submission order.

## Score blinded candidates

```powershell
python -B blind.py pack-grades --lock LOCK --manifest TEST_MANIFEST --inputs TEST_INPUTS --facts-lock FACTS_LOCK --references FINAL_TEST --reviewer INDEPENDENT_GRADER_MODEL --arm teacher=TEACHER_EXPORT --arm qwen4b=TUNED_EXPORT --out GRADING_DIR
python -B blind.py aggregate --lock LOCK --manifest TEST_MANIFEST --inputs TEST_INPUTS --facts-lock FACTS_LOCK --plan PRIVATE_REVIEW_PLAN --export GRADER_EXPORT --verify-native-grades --compare teacher=qwen4b --out AUDIT_DIR
```

Supply one `--arm` per available response archive. Choose a judge that did not produce the model handovers. Kimi K3.1 Pro is planned for both source-only inventory and blinded grading. These are separate tasks using the same model. The grader sees the note, frozen facts and candidate with an opaque ID. It checks fact preservation, unsupported claims, citation contribution and prose coherence. The mapping remains private. Invalid, incomplete and unreturned candidates remain in the locked denominator. Grades that cannot be validated are unresolved and remain visible. The lower-bound strict rate counts demonstrated passes per locked note. A demonstrated pass needs all critical facts preserved, zero material unsupported assertions, fully grounded paragraph citations and coherent clinician-to-clinician prose. Resolved-pair comparisons count both, left only, right only and neither, with unresolved pairs reported. Report adjudicated denominators for facts and paragraphs, and never substitute those rates for the locked-note rate.

Use `retry-grades` with the same plan, facts lock and prior exports for any missing or invalid verdicts. The retry retains their exact candidate prompts and rubric. Pass all exports to `aggregate` in order. The summary counts cases with omissions or unsupported claims separately from the individual omissions or claims. Both use the adjudicated sample. Partial critical facts count as omissions; contradictions have their own fact grade.

After four unchanged retries, an unresolved cross-field consistency failure can receive the fixed response-format reminder with `retry-grades --citation-format`. The code preserves the exact user payload and appends only existing cross-field rules to the unchanged clinical rubric. Pass reminded native exports to `aggregate` as `--format-export`, with original and unchanged exports as `--export`. The manifest proof records both prompt hashes and the request stage. The aggregate reports recovered grades and tests whether unresolved reminded grades could change the finalist set.

For the blind teacher arm, use the first successful scored High Thinking run on the final audited reference file. Supply `--teacher-first LABEL=VERIFIED_EXPORT_SHA256` to bind it to the measured predictions. Differences across a second scored teacher run cover teacher generation and judging together. The paired score summary also checks whether the returned predictions are byte-identical.

If an arm export arrives late, run `pack-grades --extend-plan PREVIOUS_PRIVATE_PLAN` with only the newly available `--arm` arguments. Keep the original plan and dataset together. The extended plan verifies the earlier masked requests and reuses their opaque IDs and payloads. Its upload contains only new requests. Use the extended plan and both exports for the joint audit and any targeted retries.

The grading prompt's transport version is `copy-exact-input-id-v2`. It asks the grader to copy the actual opaque ID and avoids an illustrative stand-in string. The clinical criteria, output schema and source-only inventory prompt remain fixed. The full grading prompt SHA-256 is `e7b717d1526b2daa83b32f5d4d0b6663c05d764d79eb466ee386a7850bb4bcd8`.

## Figures

```powershell
python -B figures.py audit --summary AUDIT_SUMMARY --out PLOT_DIR
python -B figures.py composition --cohort FROZEN_COHORT_DIR --root-receipt DIRECT_UPLOAD_RECEIPT --input-receipt UPLOADED_HASHES --roundtrip NATIVE_DATASET_DOWNLOAD --train-manifest TRAIN_SOURCE_MANIFEST --lock LOCK --manifest TEST_MANIFEST --inputs TEST_INPUTS --out COMPOSITION_DIR
python -B figures.py teacher-baseline --measured MATCHED_TEACHER_MEASUREMENT_DIR --first FIRST_TEACHER_DIR --repeat REPEAT_TEACHER_DIR --receipts NATIVE_RECEIPTS_DIR --manifest TEST_MANIFEST --references FINAL_TEST --lock LOCK --inputs TEST_INPUTS --out BASELINE_DIR
python -B figures.py native --summary MEASURE_SUMMARY --student Qwen3-0.6B=06B_DIR --student Qwen3.5-0.8B=08B_DIR --student Qwen3.5-2B=2B_DIR --student Qwen3.5-4B=4B_DIR --teacher teacher-first=FIRST_TEACHER_DIR --teacher teacher-repeat=REPEAT_TEACHER_DIR --cohort FROZEN_COHORT_DIR --receipts NATIVE_RECEIPTS_DIR --composition COMPOSITION_JSON --out NATIVE_PLOT_DIR
python -B figures.py loss --run STUDENT=SLM_ID=RAW_WORKER_LOG --verify-native --out LOSS_DIR
python -B figures.py replay --results PUBLIC_RESULTS_DIR --out REPLAY_DIR
```

The composition command verifies direct-upload receipts and downloaded bytes. It joins each uploaded training prompt to the frozen source manifest. Use the expanded manifest when the selected cohort includes reserve rows. The audit subset is drawn from the held-out test. The audit figures report strict passes per locked note and confirmed clinical errors per adjudicated note, with a source breakdown that shows unusable outputs separately.

`replay` redraws the available core figures from public JSON and puts the independent audit figures under `audit/`. The loss JSON supplies every exact logged fractional-epoch and loss pair. Use the raw native archives and validation commands to recreate the evidence proofs.

For the native plot, supply `--student` for all four declared models. Each export directory needs its successful collection manifest, native config, metrics and predictions. The submission receipts link those jobs to the shared training upload. Pass `--run` once per training worker log. With `--verify-native`, the loss step verifies each log against its successful student collection manifest. The loss parser requires real logged numeric loss points and a consistent completed trainer summary. Its sidecar records any explicit trainer example counts, tokenization counts, and truncation or filtering counts. It records label-building progress separately from effective training rows. Figures make the aggregate base denominator and measured series explicit. [Chart plan](../../../research-writeup/narrative-study/chart-plan.md)

An explicit cluster interruption closes that worker attempt's loss series. The plot draws interrupted attempts separately. A resumed attempt becomes the selected curve only when its worker records training and deployment completion and the native success manifest matches the log. The sidecar keeps each attempt's exact points, segment hash and state.
