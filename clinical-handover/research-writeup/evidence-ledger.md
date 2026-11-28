# Evidence ledger for the clinical handover study

This ledger covers the five-student cloud study and the Qwen-only scaling follow-up. It records Distil's USD dry-run quotes and observed prepaid balance movements.

## Dataset and software provenance

| Item | Evidence |
| --- | --- |
| Public source | 200 distinct notes from CC BY 4.0 ACI-BENCH, pinned to `293e454917c562361409232f65e9d870a45af026`. These scripted or role-played encounters were held out of this study's training. The curated source file SHA-256 is `9f066ba6d0b49515fd1fdec057442d34539cb4d3fa986350f537c59bf37e29f7`. [Exact selection and source transformation](../study/public-source/README.md) |
| Development and split isolation | 80 notes selected from 162 Distil development candidates. Independent generated and public case IDs, strict schema checks, normalized exact matches, and word-trigram Jaccard checks at 0.8. [Validation code](../study/prepare.py) |
| Distil and settings | CLI 0.43.0 on WSL. GLM 5.3 Low Thinking teacher and primary judge. Separate GPT OSS 120B audit judge, with the per-model mapping held locally. [Configuration](../study/config.yaml) · [Task prompt and rubric](../study/job_description.json) · [Blinded audit](../study/audit/README.md) |
| Target and supervision | Seven JSON arrays and response-level supervised fine-tuning. Two epochs, per-device batch size four, four gradient accumulation steps, and learning rate 2e-4. The requested 5,000 accepted rows exceed the hackathon guide's usual 3,000-row scale. [Hackathon guide](../../hackathon.md) |
| Clinical evidence | ACI-BENCH originals were reviewed by domain experts. This study's adapted seven-section gold reports and audit use automated labeling. The source's public availability leaves prior model exposure unknown. [ACI-BENCH paper](https://doi.org/10.1038/s41597-023-02487-3) |

## Preparation ledger

| Distil operation | Identifier | Dry-run cost | Result |
| --- | --- | ---: | --- |
| Generate development candidates | `15ad3ae1-3ecc-4a2b-820b-63c457977ae1` | $0.29 | 155 schema-valid and unique candidates after initial checks, 80 curated |
| Preview challenge candidates | `013351c3-66f7-4592-b257-7da25b307f8e` | $0.33 | 134 eligible under the initial local checks |
| Preview ACI-BENCH reference labeling | `538cafae-8f0f-4870-b968-653c9b73d602` | $0.11 | 10 valid exact source matches |
| ACI-BENCH reference labeling | `77cf913b-5d14-4b84-b960-77a2609922ae` | $2.03 | 193 usable exact source matches, six malformed labels and one missing |
| ACI-BENCH reference retry | `5856313a-ce99-45ec-a8b4-1e661e7493d6` | $0.08 | Six additional valid labels. One source-checked local repair gave 200 usable references |
| Generate each challenge slice | `e9d40b38-6df6-4c02-b9f7-14b2d3e2c057`, `50944715-34a2-42a7-ac0a-a1875ccc4b32`, `fe771151-a6f8-4c0c-8b9b-4d93a8b68b8e`, `45b2c1b3-d5c0-4e11-8c11-c22c4f4a1ab6`, `dc38fdce-b6c8-483b-8323-e93d70b19cf2` | $0.50 combined | Negation, family attribution, medication status, uncertainty, recorded or missing observations |
| Original first training preview | `74eef9ce-24ba-49ce-99fd-b5ace38fa2d6` | $0.37 | 139 eligible after local checks. 47 outputs listed absent or pending results as observations |
| Revised first training preview | `5cbda8c4-e046-40f6-837a-555c5295509e` | $0.37 | 122 eligible under stricter checks. The pending-result heuristic flagged zero rows |
| Generate first full training stage | `beff9cf7-0da9-4bb2-859c-bcec1793f96b` | $7.89 | 2,835 new rows, 2,768 locally eligible, and 2,500 selected deterministically |
| Preview longer training notes | `a9fdd08c-3db2-46fe-b47a-c007032b28c8` | $1.10 | 105 eligible. Added a rule to distinguish a refill gap from a documented medication hold |
| Generate second full training stage | `b0868c20-9e01-4069-8aae-92e38947e7a8` | $28.78 | 3,359 new rows, 3,002 locally eligible, and 2,500 selected deterministically |
| GLM repeat 1 | `e9c4786e-0e54-4e6c-91fa-22f463e8cec9` | $2.79 | 88.47%, schema valid 296 of 300 |
| GLM repeat 2 | `271ac274-a0e2-40fa-9265-ff525f29f10f` | $2.79 | 87.39%, schema valid 296 of 300 |

The opening prepaid balance was $199.58. The $10.24 unseeded development dry run was superseded before submission. The source-checked correction on ACI-BENCH encounter `D2N005` reformatted an exam observation as a name and value, removed an ambiguous reference to the accident occurring on the visit day, and represented the absence of other injuries in the status field. [Distil dry-run pricing](https://www.distillabs.ai/docs/getting-started/billing/)

## Evaluation evidence

- Frozen test consists of 200 ACI-BENCH plus five synthetic challenge slices of 20 cases each. The eligible candidate counts for the five ordered slices were 52, 42, 43, 58, and 50. [Frozen dataset](https://app.distillabs.ai/datasets/7c19c236-8ea4-451a-9af1-c5d4b6aa65fe)
- Test split SHA-256 `f698c075aabf520638836e1e6e1882a96fa11d99ff80fee75f08d227cda422bc`. Case manifest SHA-256 `a869ef0b9adba6b3fc126c21650366efa0e85e92f8885e412aecd719124c043c`. Development split SHA-256 `ac415319431827f9ad740d137f214787cbfbbb09999f1ce2624f928f4abfba3e`.
- Frozen task and judge file SHA-256 `0e99b72d63c77c62db167c3e0140a0979fb777ca27c0c42c0c22eb565b2fb99a`. Audit lock fixed 40 ACI-BENCH and 20 challenge notes before the teacher calls. The lock payload SHA-256 is `084416e9f26270b528e1b7ad82c917630e9e2b5c29e930c3019f24c9fb744bf1`.
- Selected first training tranche SHA-256 `a163afc936b749a3ccef4ae161bc2fc18aff3f5a2f23994a924d310569b82f27`. The selected 2,500 rows exclude hand-authored seeds.
- Selected extended training tranche SHA-256 `86c78e9bc56074b6e8bfec594c6e83145f389f89135b4a5b877f1bcb20037c69`. Combined 5,000-row SHA-256 `fe70e104d2b276153f07e226d8b6567114b912df888da294d901387635d40ccc`. The test bytes, manifest and prompt match the frozen teacher evaluation. [Shared training dataset](https://app.distillabs.ai/datasets/8a45a502-e785-421e-b0f4-7fb94d6dcebd)
- Local verification joined all 300 exported prompts and references per teacher repeat to the frozen manifest. Mean row scores matched the platform aggregates. The two-evaluation mean is 87.93%.
- The four successful 5,000-row Qwen workers each logged 89 unique SFT loss points with fractional epoch, plus a final run-level average. The plot uses the unrounded numeric samples from completed jobs. [Loss points, run IDs and source fingerprints](results/training-loss.json) · [Plotting code](../study/training_loss.py)

| Student | Distil ID | Dry-run cost | Final state |
| --- | --- | ---: | --- |
| Qwen3.5-4B | `f1a452ff-caf3-4882-8817-422c57122109` | $0.93 | JOB_FAILURE after scheduler connection errors |
| Qwen3.5-2B | `c5029352-94d8-4bd6-bbc4-5840a0c48469` | $0.93 | JOB_SUCCESS, 59.54% tuned |
| LFM2.5-1.2B-Instruct | `9c02014b-6cef-4b9e-b771-4cba9a0f12d2` | $0.93 | JOB_FAILURE after scheduler connection errors |
| Qwen3.5-0.8B | `c549453c-ad97-463f-bf6d-931899729876` | $0.38 | JOB_SUCCESS, 50.97% tuned |
| Qwen3-0.6B | `7cbe2884-40fa-4b07-9813-82c0a0391174` | $0.38 | JOB_SUCCESS, 49.22% tuned |
| Qwen3.5-4B retry | `99fa0f52-7521-4bdf-bcdf-104cfd69592a` | $0.93 | JOB_FAILURE, 40.07% base aggregate in the worker log |
| LFM2.5-1.2B-Instruct retry | `fe9469d4-3756-4b11-aeeb-dd4b8690abc1` | $0.93 | JOB_FAILURE, no evaluation output |

All five were submitted in parallel at 16:45 UTC. The cohort quote was $3.55. The refreshed live prepaid balance was $199.58, giving a projected $196.03 after those quotes. Submitted preparation and training quotes totaled $50.98 before the independent audit.

Downloadable job configuration metadata agrees across all five jobs with the student name as the sole difference. All five job-description objects equal the frozen prompt and judge instructions. The observed balance after launch was $196.05, a $3.53 decline from the opening balance at displayed precision.

After the first failures the displayed balance rose by $1.86 to $197.91. The identical replacements were submitted in parallel at 19:19 UTC and the balance returned to $196.05. A second $1.86 credit movement followed the replacement failures. Final balance measured $197.911568, versus $199.58402 at the opening, for an observed net debit of $1.672452. The ledger reports dry-run quotes and net account movements. The quotes for all submitted jobs total $53.55, including $3.55 for the original cohort, $1.86 for the training retries, and $0.71 for the audit. [Verified cloud metrics and prediction coverage](results/results.json) · [Distil billing documentation](https://www.distillabs.ai/docs/getting-started/billing/)

The original 4B and LFM workers lost connection to SkyPilot and repeatedly attempted to reconnect. Both first-wave replacement jobs rejected `jobs.max_launching_jobs_per_user`, a server-managed field in SkyPilot. The failed 4B replacement completed two epochs, reported a 40.0667% base aggregate, and began evaluating the tuned adapter. Both replacements denied metric and prediction exports. LFM has no verified score. The subsequent successful 4B retry is recorded below. [SkyPilot server setting](https://docs.skypilot.ai/en/latest/reference/config.html#jobs-max-launching-jobs-per-user) · [Distil training configuration](https://www.distillabs.ai/docs/reference/config/)

## Independent audit runs

| Stage | ID | Quote | Outcome |
| --- | --- | ---: | --- |
| GPT OSS 120B aggregate-count format | `6e87cf58-c9eb-4307-8a05-e0cf3fc5af2a` | $0.22 | 44 of 180 verdicts passed consistency checks. Most rejected verdicts contained conflicting omission or assertion counts |
| GPT OSS 120B per-fact format | `b5a368bd-2574-4264-a984-eac41ed56ebd` | $0.28 | 166 of 240 usable on initial validation, covering the first teacher run and the first three completed students |
| Audit formatting retries | `957aa855-db38-4d95-8465-b16aa1f9bb15`, `73467be6-1052-422c-8adf-db1f41049253`, `40c7b7c1-df64-474a-8268-d9b6f2635cdd`, `46c88679-c429-49cb-ad67-80b704d5accd` | $0.17 combined | Regraded only unresolved rows across the 74-, 29-, six- and four-case datasets |
| Audit repeat-label and empty-assertion regrade | `216b358c-90fd-4dbd-89af-6f5335ebd8e1` | $0.03 | Regraded 19 flagged rows and brought validated coverage to 235/240 |
| Last audit formatting retry | `38cdb324-9984-4ce8-9ff3-2569b45ff66f` | $0.01 | Recovered four more grades, for final coverage of 239/240 |

The scoring code calculates counts locally from the revised judge's categorical labels and validates them against the same audit rubric. It excludes rows that have no labels for a nonempty report and rejects runs of more than 100 identical labels. Explicit omissions with unlisted names are counted as other critical omissions. The audit uses the original locked cases. The missing teacher judgment was GLM on ACI-BENCH `D2N068`, where the grader left the assertion list empty for a nonempty report. The three completed students in the first wave each had 60 usable rows. The judge's critical-fact count varied across ratings for all 60 source notes. [Audit protocol](../study/audit/README.md) · [Aggregate and slice data](results/audit-results.json)

## Dataset-size follow-up

The first-wave audit leader, Qwen3.5-2B, missed a documented observation in three cases the teacher passed, `D2N051`, `D2N097`, and `D2N141`. Those errors motivated a pool for notes with recorded observations, alongside a broad synthetic pool. The original $20.62 quote for a 2,400-candidate pool was superseded before submission by the broader 7,000- and 10,000-row study.

### Scheduler recovery and shortlist

| Distil operation | Identifier | Dry-run quote | Verified result |
| --- | --- | ---: | --- |
| Qwen3.5-4B at 5,000 rows, matched retry | `d4141cfb-d437-412a-a279-ce0db22e0f10` | $0.92914 | `JOB_SUCCESS`. All 300 prediction rows reconcile with the frozen references and aggregate. Base 44.03%, tuned 77.64%, and 296/300 valid JSON reports |
| Extend the locked GPT OSS audit | `30ca9b5d-8ba9-4213-b83d-4067095d5013` | $0.0705096 | 30 usable 4B verdicts. Previously scored blind IDs and grades were retained |
| Regrade unresolved blind audit rows | `ac7acd95-07d9-4b48-b60b-cc17cefabce9` | $0.04210353 | 45/60 usable 4B verdicts after regrade, with 29 critical-error cases and 15 passes. Teacher coverage remained 59/60 |

The effective 4B configuration and task files matched the failed run's study settings. The authorized matched retry verified managed scheduling, training, evaluation and prediction export for this model. The Qwen-only shortlist ranked 4B then 2B. Assigning all 15 missing 4B judgments a critical error gives at most 44/60, compared with 47/60 for 2B, 48/60 for 0.8B, and 49/60 for 0.6B. Coverage for 4B was 25/40 on ACI-BENCH and 20/20 on challenges. [Matched metrics](results/results.json) · [Audit coverage and selection](results/audit-results.json)

The prepaid balance after the matched 4B retry was $196.982428, down $0.92914 from the first-wave closing balance. The cumulative draw through this snapshot was $2.601592 against the study's $199.58402 opening balance. [Distil billing documentation](https://www.distillabs.ai/docs/getting-started/billing/)
