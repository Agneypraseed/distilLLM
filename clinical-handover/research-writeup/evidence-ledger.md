# Evidence ledger for the clinical handover study

This ledger covers the initial model comparison, the Qwen-only scaling follow-up and the expanded public-source study. It records Distil's USD dry-run quotes and observed prepaid balance movements.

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

### Independent source-first regrade

A separately approved Claude Opus 5.5 Thinking audit used the same locked 40 ACI-BENCH and 20 challenge cases for GLM and the 5,000-row 4B and 2B models. The six-case pilot produced all 18 structured verdicts with a $3.92 dry-run quote. The full evaluation `a18dd3e3-00b7-43cb-beb1-bf48bcaf6c83` returned all 180 with a $42.55 quote. The subsequent shared-account balance read $190.456072. [Judge comparison data](results/independent-judge-comparison.json)

| Candidate | Critical errors, all notes | Critical errors, ACI-BENCH | Source-grounded passes | Critical-error agreement with GPT OSS |
| --- | ---: | ---: | ---: | ---: |
| GLM, first repeat | 21/60 | 17/40 | 39/60 | 28/59 |
| Qwen3.5-4B | 44/60 | 34/40 | 15/60 | 36/45 |
| Qwen3.5-2B | 49/60 | 38/40 | 11/60 | 52/60 |

On the paired candidate notes, both Qwens were flagged on 44, neither on 11, 2B alone on five, and 4B alone on zero. The source and validated 4B export for `D2N069` both list digoxin as current. The reference uses `unknown` and the two audit judges disagreed on this case. This check supports using the source for adjudication where it conflicts with a reference. [Source archive](../study/public-source/README.md) · [Matched audit comparisons](results/independent-judge-comparison.json)

### Nested data and fresh holdout

| Distil operation | Identifier | Dry-run quote | Verified result |
| --- | --- | ---: | --- |
| Broad generation preview | `d1c74d8a-83fb-4199-9417-d28681e84505` | $0.36044 | 128 locally eligible rows |
| Observation-rich generation preview | `5d894040-83b8-40ea-9b1a-3101c43d21c3` | $1.09952 | 156 locally eligible rows |
| Full broad pool | `89b0dc3b-89de-41df-aa00-8b51fc781137` | $8.7296 | 2,754 eligible from 3,118 downloaded, with 2,500 selected |
| Full observation-rich pool | `1c87b315-48c9-413f-80cb-c4036a045717` | $25.77 | 2,746 eligible from 3,056 downloaded, with 2,500 selected |
| GLM labels for the fresh public case pool | `5519def4-bec9-4989-86df-45f3841239db` | $0.667998 | 56 usable PriMock57 labels and 47 usable NHS labels |
| GLM labels for the three remaining NHS cases | `624543be-8ddf-4f68-95fb-8cda05fb1156` | $0.020808 | All three recovered, yielding a frozen 50 PriMock57 and 50 NHS Silver holdout |

| Training set | Dataset ID | Train SHA-256 |
| --- | --- | --- |
| 5,000 | `8a45a502-e785-421e-b0f4-7fb94d6dcebd` | `fe70e104d2b276153f07e226d8b6567114b912df888da294d901387635d40ccc` |
| 7,000 | `d7b887c6-62a9-4bc1-bfd9-f63b0a9b4dfe` | `1961684c9c0c5c1fa47bf6c09dc47d7d65d910fa11810e959a7ca51f66eb86f4` |
| 10,000 | `6d0a5202-f9be-483f-9576-4b08f53cd948` | `06ce0bc636e96885cae3a873f7cf1c79d588b3cfbf07eecd4086d5619bf583dd` |

The training sets preserve byte-for-byte prefixes. Each added tranche interleaves broad and observation-rich examples selected by note hash. Schema, case-family, exact-normalized and near-duplicate checks screened the candidates against the other splits. The fresh holdout SHA-256 is `d277aa619d5eb68a7ebf895ecdea0df028ee2041333d198d58d0b9549daed63f`. The 400-note combined test SHA-256 is `f82bcbb31e130eb61b757f714be66f0340eefe910b7fc0372b601ad4a7e7aec9` and preserves the original 300 test bytes as its prefix. The 5,000-row checkpoints evaluated the original 300. The 7,000- and 10,000-row jobs add the same 100 notes. [Public case selection and licenses](../study/scale-holdout/README.md) · [Assembly code](../study/scale_study.py)

### Scaling runs and observed charges

All four Distil jobs were submitted together and finished with `JOB_SUCCESS`. The downloaded task and rubric bytes match the original job description SHA-256 `0e99b72d63c77c62db167c3e0140a0979fb777ca27c0c42c0c22eb565b2fb99a`. Downloaded training configurations matched the original with the architecture as the only changed configuration field. [Matched scores and intervals](results/qwen-scaling.json) · [Worker-loss evidence](results/qwen-scaling-loss.json)

| Student | Train rows | Distil job ID | Exact dry-run quote | Native base and tuned score, 400 notes | Valid JSON |
| --- | ---: | --- | ---: | --- | ---: |
| Qwen3.5-4B | 7,000 | `eb51f028-9329-489e-8646-6ccb055eaeb5` | $1.3337475 | 39.8000% and 78.8750% | 399/400 |
| Qwen3.5-2B | 7,000 | `07be755a-40b3-4181-8b8c-daf11754c194` | $1.3337475 | 11.0875% and 60.2050% | 380/400 |
| Qwen3.5-4B | 10,000 | `9faa8eaa-aa03-4660-bf82-a53a2a35934f` | $1.9294305 | 39.6375% and 77.4400% | 400/400 |
| Qwen3.5-2B | 10,000 | `f470a346-17bb-4568-8cc0-250122c9994c` | $1.9294305 | 10.4750% and 60.4375% | 384/400 |

All 1,600 tuned predictions joined the frozen test cases and reference reports. The predicted row means matched the official tuned scores. Distil exposes the base scores at aggregate level. The updated comparisons use the 300 common rows for changes from 5,000 and the 100 later notes for a separate paired 7,000-to-10,000 comparison. [Prediction verification and plotting code](../study/scale_report.py)

The exact four-run quote of $6.526356 matched the observed debit from $196.982428 before submission to $190.456072. The balance held through completion and the next trial's dry runs. Counting from the follow-up's $197.911568 opening, the observed net debit was $7.455496. Counting from the study's $199.584020 opening, it was $9.127948. Dry-run quotes for the complete Qwen follow-up totaled $44.21647513, including data generation, relabeling, and the first independent 4B grades. That quote total covers the jobs recorded for the Qwen follow-up here. The separate Opus regrade is recorded above. [Distil prepaid billing](https://www.distillabs.ai/docs/getting-started/billing/)

## Expanded public-source and GLM study

| Evidence | Measurement or artifact |
| --- | --- |
| Split and case selection | 12,771 eligible new training notes across 8,512 source groups. Original 400 evaluation cases plus 185 source-held-out cases, with manifests screened for exact and near duplicates. The 585-note manifest SHA-256 is `b6d8dafc8be82ee3491529da8fed0a3bcd6f5142500ad7b05b5367f987f98e59`. [Study design](next-experiment.md) |
| Public training additions | The 8,319 accepted pairs comprise 768 SimSUM, 385 MTS-Dialog, 3,887 MedDeID and 3,279 Synthetic Hospital cases. [Aggregate dataset evidence](results/expanded-data.json) |
| Labeling failures | Two submissions stopped after the upstream GLM provider rejected an output with HTTP 403. The 1,577-note SimSUM/MTS job `459d83e4-5458-4b69-a004-78479a0783da` and 768-note MedDeID job `a01b7365-b0e8-4ca1-aee7-0c6414441fc6` supplied zero training examples. The eligibility table retains their cases so screening and service losses can be distinguished. |
| Adapted test references | Original 400 preserved byte-for-byte. Of 185 additions, 173 are GLM handovers, including targeted relabels. The remaining 12 use source-literal corrections to a saved GLM parent, with a second Codex source check. The corrected subset comprises 1 MTS, 9 MedDeID and 2 hospital notes. This was nonclinical review. Canonical 585-case test SHA-256 `0f1481ea74ae07181a96e323dd353e552e659b6e9d1e78721cdb75487135a507`. Case-specific relabel hints were removed before model evaluation. |
| Pilot and seed QA | First generation returned 48 seed copies and 157 novel candidates, of which 109 passed. Manual source-text checks identified 17 materially flawed seed answers in that 48-pair pool. The revised generator used 32 checked training pairs on distinct groups. It returned 32 seed copies and 172 novel candidates, of which 123 passed. Both pilots were used for process development. [Quality screens](../study/expanded_qc.py) · [Cloud input preparation](../study/expanded_cloud.py) |
| Fixed audit denominator | Before expanded model outputs, 60 IDs were chosen from eight benchmark sources (selection SHA-256 `2ca83bb2e5dd480fff122ab03baa358e22a76182f5fe4c5ae75f656439d52e77`). Kimi K3.1 Pro supplied 445 material facts with evidence spans verified against source text. Two sparse encounters contributed one fact each. The frozen inventory SHA-256 is `2a212bfa9fbea350a07703e6082783e4c0bea57963f65f21dc4522b40a6f6395`. [Independent-grading method](../study/expanded_audit.py) |

### Production label quality

Distil generation job `69023bfa-a972-47da-9079-9208d9bedb4f` returned 5,066 rows, including 32 copied seeds and 5,034 new pairs, at a dry-run quote of $50.240620. The export SHA-256 is `fac7689181b9888908bc23743237a3edb0b9f27cea098d0094426b7a640cdbe2`. The local screen kept 3,746 new pairs and excluded 802 for potential fidelity issues, 309 for schema failures and 177 for identifier-like content. Two Codex reviewers checked 24 hash-selected pairs against their source notes and found 14 definite errors, four uncertain cases and six with no clear error. A targeted medication review confirmed 22 errors, including two of the 14, yielding 34 distinct source-confirmed exclusions. The initial review packet SHA-256 is `a60bb0b04b8d690d28f1b598429759ec9091bb195a956870db8be20304e3a8ca`. [Data screening and selection](../study/expanded_mix.py)

| Training-label check | Candidates or judgments | Outcome |
| --- | ---: | --- |
| GPT-OSS, GLM High and Qwen Medium calibration | 24 identical input–target pairs per judge | The three reviewers flagged 6, 4 and 7 of 14 definite-error cases respectively. Their retained counts among the six cases with no clear error were 4, 5 and 5. The remaining four cases were uncertain. |
| Four-question GPT-OSS diagnostic pilot | 96 judgments on the same 24 cases | At least one question flagged 11/14 definite-error cases and all six cases with no clear error. The archived export had 39 invalid judgments. |
| Broad GPT-OSS screening | 3,746 unchanged GLM pairs across 10 successful jobs | 2,842 passes, 616 flags and 288 invalid verdicts. The 34 source-confirmed exclusions took precedence, yielding 2,820 retained rows. Accepted SHA-256 `73d41a26c050d3d7669ebb8175478b4c93fb656109bbb4bd8805c8c007c33313`. |
| Prospective source check after GPT-OSS | 40 pairs in fixed hash order, reviewed before Qwen results | **24/40** definite errors, six uncertain cases and ten with no clear error. Qwen later flagged 16 of those 24 definite errors and retained nine of the ten cases with no clear error. Packet SHA-256 `c31015ace5f9cc8227e8e7cb130304b3f6460982c803d616a9cd426785089157`. |
| Qwen3.8 Medium screening | 2,820 broad-screen survivors across eight successful jobs | 1,533 passes, 1,196 flags and 91 invalid verdicts. Accepted SHA-256 `67c305496fe98cf0007e625d21e5d6a9f79bf5d6491ea72be25e4d2cce5d6c07`. |
| Residual source check after Qwen | 24 survivors, 22 shared with the prospective sample | **9/24** definite errors, five uncertain cases and ten with no clear error. Removing the nine confirmed survivors left 1,524 pairs. Residual packet SHA-256 `81b46d034c859b3bcf4fbc2e28d0ea337052f2293e511f21c99047b96969b2a3`. |

Dry-run quotes were $2.58909273 for GPT-OSS, $0.05824791 for the diagnostic pilot and $74.226240 for Qwen. Both screening passes used unchanged GLM targets and the same opaque IDs. The two nonclinical review samples overlap and describe their respective stages. The final accepted addition has SHA-256 `ae1d5d72afaeef5c86c97c8d87c1cd3ce00471cd24a8a650a5c51deb2ec59baa`. [Verified review counts](results/expanded-data.json) · [Label-review and archive verification](../study/expanded_label_review.py)

### Final training inputs and submissions

| Qwen3.5-4B arm | Training pairs | Distil dataset ID | Train SHA-256 | Distil job ID | Dry-run quote |
| --- | ---: | --- | --- | --- | ---: |
| Original 10k | 10,000 | `0ff3918a-b75c-4155-a2e5-f1b909da85cc` | `06ce0bc636e96885cae3a873f7cf1c79d588b3cfbf07eecd4086d5619bf583dd` | `2a6facd6-cc1d-4342-bac2-559108cc39b8` | $1.9294305 |
| Public mix | 18,319 | `d661e384-4e2a-45cd-ab58-fa802f5bc001` | `5b61c51cf5d5a8e7c6d945bc0374d84bd6b394a0e46b7570c950d56bbcd64135` | `dfb17e63-6bdd-4f6f-887b-fd372a81ae2b` | $5.2020845 |
| Public + GLM | 19,843 | `3d481916-a583-458b-bed7-c67f5f5f7385` | `54b8a0e57285830b2f7dd1fd380fbb6fe31f32068c91dd28234a115ef2a4a56e` | `69f58fc5-12e3-455b-9b90-5234291699da` | $5.609943 |

Distil round-trip downloads reproduced each training file and the shared 585-note test byte-for-byte. Each training set preserves the preceding set as an exact prefix. The three jobs were submitted at 03:38 UTC on November 29 using the same two-epoch configuration with microbatch one, 16 gradient accumulation steps and a `2e-4` learning rate. Their combined dry-run quote was **$12.741458**. Across these submissions the observed prepaid balance fell from **$198.85157975 to $186.11012175**, matching the combined quote to the cent. The per-job column records the prices returned by the three dry runs. [Training configuration](../study/final-4b.yaml) · [Data composition](results/expanded-training-data.svg) · [Verified uploads](results/expanded-data.json)

Distil quoted 7,717,722, 20,808,338 and 22,439,772 SFT tokens for the three datasets. Training on the extra 1,524 generated pairs raised the single-run quote by $0.4078585. Producing and screening those pairs had separate quotes, including $50.240620 for generation and $74.226240 for the second review.

### Expanded teacher score records

| Distil teacher job | Matched predictions | GLM reference score | Valid JSON | Dry-run quote |
| --- | ---: | ---: | ---: | ---: |
| `9f5cff61-575a-4e6b-9c73-a8836534ebad` | 585/585 | 85.5641% | 572/585 | $5.0356482 |
| `986537e5-c3cd-4f9d-ad8a-7a2876af4e82` | 585/585 | 84.4906% | 571/585 | $5.0356482 |

Both jobs reached `JOB_SUCCESS`. The check joined each exported prediction to its original note and reference, then reproduced the native aggregate from all per-note scores. [Source-level repeats and export hashes](results/expanded-glm-reference-interim.json)

### Expanded student scores and training loss

All three Qwen3.5-4B jobs reached `JOB_SUCCESS`. Each of the 1,755 tuned predictions joined its frozen note and reference, and each run's mean matched its native tuned score. Valid JSON meets the required seven-array schema. Each gain uses that job's own aggregate base score. Gaps give the tuned score minus the mean of the two GLM runs, **85.0274%**. [Verified native scores and export hashes](results/expanded-study.json)

| Training arm | Distil job ID | Joined predictions | Base | Tuned | Gain (pp) | Gap to GLM (pp), with 95% interval | Valid JSON |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 10k | `2a6facd6-cc1d-4342-bac2-559108cc39b8` | 585/585 | 48.4103% | 76.6906% | +28.2803 | −8.3368 [−10.4787, −6.2316] | 584/585 |
| Public mix | `dfb17e63-6bdd-4f6f-887b-fd372a81ae2b` | 585/585 | 47.3368% | 84.8444% | +37.5077 | −0.1829 [−2.1855, 1.7171] | 584/585 |
| Public + GLM | `69f58fc5-12e3-455b-9b90-5234291699da` | 585/585 | 49.1316% | 84.5949% | +35.4632 | −0.4325 [−2.2128, 1.3188] | 585/585 |

Across all 585 matched cases, the public mix gained **8.1538 pp** over the original (95% interval [5.9897, 10.3692]). The additional GLM pairs changed the score by **−0.2496 pp** versus the public mix ([−2.0547, 1.5419]). The intervals use 10,000 paired bootstrap resamples stratified by source. The largest public-mix gain was +15.90 pp on 50 MedDeID notes, followed by +15.30 pp on 50 NHS Silver notes. [Paired differences and source denominators](results/expanded-study.json) · [Paired comparison](results/expanded-study-paired.svg)

| Distil job ID | Distinct loss points | Logged SFT runtime | Run mean training loss |
| --- | ---: | ---: | ---: |
| `2a6facd6-cc1d-4342-bac2-559108cc39b8` | 96 | 4,357.538 s | 0.087201 |
| `dfb17e63-6bdd-4f6f-887b-fd372a81ae2b` | 99 | 6,390.6152 s | 0.088231 |
| `69f58fc5-12e3-455b-9b90-5234291699da` | 99 | 7,042.1889 s | 0.087791 |

The worker summaries recorded two completed epochs per job. The numeric series and raw-log hashes accompany the plotted traces. [Training loss](results/expanded-training-loss.svg) · [Logged values and timing](results/expanded-training-loss.json)

### Downloaded research adapters

| Training rows | Distil SLM | Local SHA-256 of the downloaded model.tar |
| ---: | --- | --- |
| 18,319 | `dfb17e63-6bdd-4f6f-887b-fd372a81ae2b` | `4905267e1b2653b817bb0160fded89e9ae14683091f5362016b9bad7f098e0dd` |
| 19,843 | `69f58fc5-12e3-455b-9b90-5234291699da` | `812872625a5e1d6a9edbe8d99946d524234311480fbe08a58a71577ad5f3de5f` |

Each archive was 359,823,360 bytes. We verified 256 F32 LoRA tensors in 128 rank-64 matrix pairs and matched the downloaded config to the independently collected config for the same SLM. Distil's download receipts list the files in a directory named for each SLM. The tar checksums above were computed locally. The receipts supply file paths, and the archives identify the Qwen base. [18,319-pair verification](results/expanded-public-mix-checkpoint.json) · [19,843-pair verification](results/expanded-checkpoint.json) · [Archive verifier](../study/verify_checkpoint.py)

### Training capacity on longer notes

Distil job `9727c18e-7c50-461a-b5ee-70ef97fcfe22` requested one training epoch on the 128 longest available original and public pairs, with 32 test notes. Its terminal status was `JOB_FAILURE`. The cloud worker reported a CUDA out-of-memory exception on a 79.18 GiB GPU when requesting another 198 MiB. The one-epoch retry under `0c20c403-a6b5-4d44-b530-c1888ea7012f` used the same dataset and a per-device microbatch of one with 16 accumulation steps. It reached `JOB_SUCCESS` and exported 32/32 predictions. The native configuration confirms that Distil applied the revised batch settings. Each capacity test had a $0.05267625 quote. The maximum combined input and target length in the public pool was 10,601 UTF-8 bytes, compared with 3,269 in the original training pool. These measurements concern cloud training. [Capacity test builder](../study/expanded_cloud.py) · [Four-by-four dataset configuration](../study/dataset-4b.yaml) · [One-by-sixteen student configuration](../study/final-4b.yaml)

The expanded phase opened with $190.456072 in prepaid credit. The billing dashboard subsequently attributed two refunds of $3.88 and $4.57 to the failed labeling jobs. At 00:53 UTC on November 29 it displayed $198.85 remaining and $13.31 consumed across the account. These observations have a different scope from a per-job price quote. [Distil billing documentation](https://www.distillabs.ai/docs/getting-started/billing/)

### Expanded source-first audit

Kimi K3.1 Pro graded four anonymized handovers on each of 60 locked notes, covering 40 published cases, 20 synthetic challenges and 445 fixed facts per model. The source notes, fact inventory and rubric were locked before the outputs were graded. Both Distil jobs reached `JOB_SUCCESS`. [Grading receipts, task hashes and export hashes](results/expanded-independent-audit-provenance.json)

| Distil grading job | Dataset ID | Exported | Newly usable | Dry-run quote |
| --- | --- | ---: | ---: | ---: |
| `6d1b695a-782e-4b70-a18e-1de0faf54f5a` | `9015b5b6-c4db-47e7-bc56-3561f09edf3f` | 240 | 239 | $6.692544 |
| `9c07dbb0-91ee-4c99-a211-a2816031c159` | `248cd38d-160f-4cbe-9b09-e7bef53002e5` | 1 | 1 | $0.036384 |

One verdict marked two fixed facts as contradicted yet classified 22 candidate items as supported, two as ordinarily unsupported and zero as critically unsupported. The consistency check rejected it. Kimi regraded that single prompt with the same rubric. All 240 final verdicts came from Kimi. The final private verdict-file SHA-256 is `28b160f32048ec0344f57d0c4c4d6614dd996507f393050931cf4739cefb6c7d`. [Audit code](../study/expanded_audit.py) · [Source-level counts and paired transitions](results/expanded-independent-audit.json)

| Model | Cases with a critical error | Full passes | Fixed facts preserved | Fixed facts omitted |
| --- | ---: | ---: | ---: | ---: |
| GLM, first repeat | 35/60 | 23/60 | 389/445 | 51/445 |
| Qwen, 10,000 pairs | 45/60 | 15/60 | 356/445 | 88/445 |
| Qwen, 18,319 pairs | 38/60 | 22/60 | 375/445 | 69/445 |
| Qwen, 19,843 pairs | 38/60 | 22/60 | 378/445 | 65/445 |

The remaining fixed facts were contradicted. Moving from 18,319 to 19,843 pairs cleared a critical error on two notes and introduced one on two others. Thirty-six notes had a critical error in both outputs, and twenty had none in either. These are automated judgments. [Audit figure](results/expanded-independent-audit.svg)

For the article we selected the first locked synthetic case by ID where the largest student omitted or contradicted a fixed fact that the first teacher repeat preserved. Case `challenge-family_attribution-2a3ed3b590b0`, fact `f2`, reads “No fever, eating and drinking normally.” Inspection of both complete native reports confirmed that the student recorded absent fever and omitted normal intake. The teacher recorded both observations. Kimi marked `f2` omitted for the student and preserved for the teacher. The source SHA-256 is `398d029b3e1d7c1b6143fe06578a3a13ea40642ceb6356b9765bf81e4999e809`. The corresponding report hashes are `b4df3b69177e43252bae66f1752ae0eeafea802610832543837c88e79c184dc0` for the student and `abd3fe69ecff17d2180fae623fb01e1c495170892e125085aa18169fc5aa6927` for the teacher.

### Expanded billing reconciliation

Distil returned dry-run prices totaling **$236.06666307** for the 60 jobs we submitted across data preparation, capacity tests, training and assessment. Fifty-seven succeeded. Two labeling jobs failed with an upstream provider error, and one training capacity test exhausted its GPU memory. The three full training submissions produced an observed debit of **$12.741458**, exactly matching their combined quote. The account held **$198.85157975** immediately before those submissions and **$186.11012175** immediately after them.

The final balance after the Kimi retry was **$186.11012175**. Across the expanded phase the opening-to-closing net draw was **$4.34595025**, including intervening account movements. The dashboard identified the two labeling refunds above. The available billing records did not provide final itemized charges for every generation and grading job. [Per-job quotes, terminal statuses and native balance receipts](results/expanded-billing.json)

### Laptop inference and narrative review

The 18,319-pair Q4_K_M GGUF has SHA-256 `3aea1d97b087d681b56c16a196576776d815cf050601fe97312626be3a8c5829`. The selected archive, runtime and template are identified in the local installer manifest. The structured benchmark summary comes from six measured CPU requests to one loaded process. It includes the SHA-256 of the run record and per-request sample file. [Installer manifest](../offline/release-manifest.json) · [CPU measurements](results/offline-cpu.json)

The later prose demo used the same quantized weights with a narrative prompt. We locked clinical facts and failure conditions before reviewing each group of synthetic notes. Four notes informed prompt development. Two additional notes were specified before their first generation. We refined the retry and review behavior during this exercise. The aggregate record includes case-set hashes, rubric hashes, the prompt digest and the review-file digest. Counts reflect internal AI source review of model-written prose. No teacher–base–tuned narrative comparison has been run. [Narrative evidence](results/offline-narrative-smoke.json) · [Planned training task](../study/narrative/README.md)
