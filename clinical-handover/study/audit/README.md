# Blinded language-model audit

GPT OSS 120B grades one anonymous handover at a time. It uses the source note as evidence and the benchmark reference as a comparison aid. The audit commands verify and aggregate the returned counts alongside the primary evaluation's GLM 5.3 benchmark scores. [Distil supported models](https://www.distillabs.ai/docs/reference/supported-models/)

The judge returns categorical labels for individual assertions and critical source facts. The local script checks the allowed labels and calculates counts, pass indicators, and rates. It groups explicit omission labels outside the named vocabulary under other critical omission and keeps the first usable judgment for a retried row. This keeps the scoring arithmetic consistent for every model.

## Freeze the audit sample

Run the lock command on the final test split before opening its predictions. The manifest accompanies the test rows in the same order and uses `case_id`, `source_type`, and `source_group`. It can also supply `slice` and `note_sha256`. Compute the optional note hash on the UTF-8 note with line endings normalized to LF. The lock records the test and manifest hashes and fixes a sample of 40 ACI-BENCH cases and 20 synthetic challenge cases. A fixed hash orders case IDs within each source. The challenge sample rotates through the available slices.

```powershell
python clinical-handover/study/audit/study_audit.py lock --test test.jsonl --manifest manifest.jsonl --out audit-lock.json
```

## Prepare and run the audit

Pass the primary teacher's export as `GLM` and the tuned prediction exports with their Distil model names. The matching step checks each export's user note and reference against the frozen test examples. The cloud prompts use opaque identifiers. The run uses the structured content of schema-valid responses and marks schema failures as unusable.

```powershell
python clinical-handover/study/audit/study_audit.py package --test test.jsonl --manifest manifest.jsonl --lock audit-lock.json --predictions GLM=teacher.jsonl --predictions Qwen3.5-4B=qwen-4b.jsonl --predictions Qwen3.5-2B=qwen-2b.jsonl --predictions Qwen3.5-0.8B=qwen-0.8b.jsonl --predictions Qwen3-0.6B=qwen-0.6b.jsonl --out-dir audit-bundle
distil dataset create --data audit-bundle/dataset
distil teacher-evaluation create-from-dataset --dry-run AUDIT_DATASET_ID
distil teacher-evaluation create-from-dataset AUDIT_DATASET_ID
distil teacher-evaluation download-predictions --file-name judge.jsonl AUDIT_JOB_ID
```

Keep `audit-bundle/mapping.json` local. The cloud dataset contains 360 user messages with candidate content and uses a placeholder assistant reference for Distil's evaluation interface. Aggregate the GPT OSS prediction objects as the audit measurements. Distil's platform metrics for this auxiliary job score those objects against the placeholder. The export supports the primary teacher and tuned student predictions. [Distil teacher evaluation](https://www.distillabs.ai/docs/build/teacher-evaluation/) · [Distil CLI reference](https://www.distillabs.ai/docs/reference/cli/)

When cloud jobs finish in batches, package the completed predictions with the same audit lock. Re-run `package --extend` with all earlier exports and the newly completed exports to preserve the existing blind IDs. Aggregate the completed judge predictions against the updated map, then use `retry` to prepare only the unaudited or unscored rows.

## Aggregate the results

```powershell
python clinical-handover/study/audit/study_audit.py aggregate --map audit-bundle/mapping.json --predictions judge.jsonl --out audit-results.json
```

- Critical-error rate and source-grounded pass rate use scored notes as their denominator. A pass requires a schema-valid handover, no unsupported assertion, and no critical omission.
- Factual correctness and hallucination rate use unique atomic claims in the candidate as their denominator. Hallucinations include claims contradicted by the source.
- Critical-omission rate uses the judge's count of critical source facts. A wrong assertion that substitutes for a critical fact counts as a critical assertion error. The report also records how often that fact count agrees across ratings of a single source note.
- The report includes separate audit coverage and schema compliance counts. A malformed or missing judge verdict reduces coverage. An empty or malformed candidate handover fails the pass check and omits every critical fact identified by the judge.
- Ranking orders students by lower critical-error rate, then higher pass rate, then smaller nominal parameter count. The summary states whether the same leader would prevail under the worst-case allocation of any missing verdicts. The repeated-error list flags a specific error in at least three independent source groups where the teacher passed and the student returned a schema-valid response.

If coverage is incomplete, package the unscored rows and upload the resulting retry dataset. Dry-run and run that evaluation using its own dataset ID, then pass both the original and retry exports to `aggregate`.

```powershell
python clinical-handover/study/audit/study_audit.py retry --bundle audit-bundle --results audit-results.json --out-dir audit-retry
python clinical-handover/study/audit/study_audit.py aggregate --map audit-bundle/mapping.json --predictions judge.jsonl --predictions judge-retry.jsonl --out audit-results.json
```
