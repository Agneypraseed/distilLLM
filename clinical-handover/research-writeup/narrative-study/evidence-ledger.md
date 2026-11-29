# Grounded narrative evidence ledger

This ledger tracks the new cited-prose experiment. Private raw sources and outputs stay with the work archive. Public evidence can provide counts, hashes, IDs, reviewer provenance and approved excerpts. The current entries document what must be measured before the article makes a result claim.

| Claim | Evidence required | Denominator and provenance | Status |
| --- | --- | --- | --- |
| Numbering and rendering match the app | SHA-256 of the system prompt, `narrative.py`, private manifests and `inputs.jsonl` in `lock.json` | Exact prompt verification for 200 test inputs, with 60 independent audit notes | Source lock verified. |
| The relabeling preview passed the mechanical intake | Native train relabel job `57c0d9fc-7aa3-4e9b-98f4-d8a4a4fdfdfb` and export SHA-256 `8742d581a622525b75b89d0afe056b906b6433f161730c2a19eeac0e162d4d4c` | 128 requested sources, 127 exported rows, 121 exact inputs, 117 mechanically acceptable labels. Six exports had no exact source join. Four exact labels failed numeric grounding. | Verified as a train-label preview. Clinical fidelity grading is separate. |
| Original training sources passed mechanical intake | Archived aggregates from two previews, six successful trace batches and six fixed-input recovery batches replacing two failed trace jobs | 2,839 mechanical passes across 3,000 sources. This precedes independent fidelity review and reserve use. | Verified. |
| Approved training composition | Direct-upload dataset `ac295f86-533a-491e-bb4b-4f10820c5c5a`, byte-identical provider redownload, freeze summary and per-file SHA-256 in [dataset composition](results/dataset-composition.json) | 3,053 passed independent source screening. The 3,000 selected are 2,546 original first pass, 276 corrected originals and 178 reserve. The exact source rejoin recovered all 3,000 and their exposure counts. | Verified upload, with effective worker counts pending. Training SHA-256 `2cb0b10e32033c4aedf2afb2dd2b4217ee2b7e9033aae742bd8c7eef14ab4d76`. |
| Fixed-source references passed the mechanical format checks | Private native exports, operation ledger and correction plan SHA-256 `e40b203fc51920af105232ce8650f4b77c1ab494736c0eba051a2c74b88ee5ac`. High Thinking repair job `cb8365f5-809d-4b2e-be23-015bad864833`. | 158/200 test and 52/60 development passed initially. Mechanical edits brought coverage to 188/200 and 57/60. The provider recovered 12/15. Three source-bound local repairs restored spoken numeric forms. The app validator then accepted all 260 in original order. | Verified mechanical intake. |
| GPT-OSS quality review and targeted adjudication | Native jobs `92e99a47-bf4d-4f7d-8656-268855c08465` and `91003adf-a173-4f14-8465-0c1a49c5d0cb`, then private case-hash and literal-source adjudication ledger | 216/260 direct passes. Internal AI source review adjudicated 26 flags and 18 unusable verdicts. It confirmed 12 flags, cleared 14, and corrected 35 drafts across the flagged and unusable groups. | Complete. All 260 exact inputs remain in order. Local revisions retain explicit authorship provenance. |
| Native results use the same held-out test | Dataset `54e73a80-7b5b-4383-9e6e-b53031bf04ad`, source-adjudicated `test.jsonl` hash and full native export joins | 200/200 teacher requests and predictions in both runs. Distinguish unmatched outputs and missing scores for each student when available. | Both teacher runs verified. Student measurements pending. |
| Provider score changes after training | Per-model native metrics, judge ID and definition, teacher evaluations, exact training IDs and config | Same 200 notes. High Thinking teacher scored 95.69% and 96.21% using Low Thinking as the reference-based judge. Base results are aggregate where only metrics are available. | [Verified teacher aggregates](results/teacher-baseline.json). Student measures pending. |
| Native teacher variation and app format | Paired first `421bc894-71a3-4937-86dc-4dcee14a2d8e` and repeat `82438442-b197-486a-be22-7a51e5c5423c` | 0/200 byte-identical outputs, +0.52 percentage points for the repeat, 159/200 app-admissible drafts per run. Each native quote was $5.7216504. | Repeat variation covers both writing and judging. First run is the fixed blind comparator. |
| First teacher blind audit intake | Verified source lock plus first teacher run in [teacher aggregates](results/teacher-baseline.json) | 44/60 mechanically admissible. MedDeID 13/15, MTS Dialog 13/15, Synthetic Hospital 14/15 and Synthea 4/15. | Eligibility checks complete. All 60 count toward strict pass rate. |
| Passage and citation format | `measure-summary.json` and private matched details | All test cases, per arm. App rendering and exact index checks measure mechanical behavior. | Pending. |
| Source-grounded audit | `facts-lock.json`, private blind mapping, evaluator exports and aggregate proof | One source-balanced locked subset with the same 60 notes and 971 facts per arm. The source reviewer marked 560 facts critical. | Source-only inventory verified. Candidate grades pending. |
| Case-level improvement and regression | Matched blind pass outcomes or matched native scores | Denominator is the locked cohort, with the jointly adjudicated or scored subset identified. | Pending. |
| Documented error example | From the locked audit ordering, take the first case where the top-ranked student loses a fixed critical fact that the teacher preserves. Verify the source and both actual drafts. | Single example, clearly scoped. Report no example if no eligible case exists. | Rule recorded before grading. Evidence pending. |
| Worker training loss | Distil SLM ID, archived `slm logs`, extraction digest and plotted numeric series | Unique logged loss points, fractional epoch and completed trainer summary. Record effective training rows and filtering only when the worker reports them. | Pending. |
| External coverage check | First High Thinking response archive and separate AMIE actor-dialogue panel | 20 returned, 18 app-renderable. The two format failures wrote the documented numerical rating as words and also introduced unsupported male attribution. | Preliminary mechanical screen and two checked errors. Independent panel scores pending. |
| Study cost and deployment | Paid job receipts, failed-stage receipts, credit ledger and separately verified local export | USD for each stage. Local claims require measured workloads, device details and exact model hash. | Pending. |

## Metric definitions

- Mechanical acceptance requires the wired narrative envelope, prose formatting, valid and nonduplicated citations, literal numeric consistency and the offline renderer. Citation occurrence alone does not establish semantic support.
- A strict audited pass requires every critical fact, zero material unsupported findings or actions, full support by each paragraph’s cited excerpts and coherent prose. Keep missing, format-failed and unresolved cases in the locked denominator. Report the number of valid judgments. Count critical omissions, contradictions and unsupported facts by label with consistent denominators.
- A paired comparison requires the same case IDs for both arms. Display recovered, regressed, jointly passed, jointly failed and unresolved case counts. Never attach paired case claims to a native aggregate-only base score.

## Source and audit locks

The original input pool contains 3,000 candidate training sources and 60 development sources. The selected 3,000 training pairs include 178 reserve cases. The 200 test sources comprise 80 MTS Dialog, 51 Synthetic Hospital, 39 Synthea and 30 MedDeID notes. All 200 had distinct source families with no normalized exact or word-trigram Jaccard match of at least 0.8 to the previous frozen study cohorts, per the source curation. The balanced blinded audit draws 15 families from each test source. [Verified dataset composition](results/dataset-composition.json)

An independent replay checked all 260 development and test cases against 20,508 archived historical notes and 7,227 candidate training and reserve notes. It found zero normalized exact or near-text matches at the same threshold and reproduced source IDs and exact app prompts for all 7,487 cases. [Source preparation](../../study/narrative/sources/README.md)

| Artifact | SHA-256 |
| --- | --- |
| 200-note test source manifest | `0c7f2a733f17d1f94a661c0aa13161e2a05063092314403849d152afc8093323` |
| 200 numbered test inputs | `e9d2e1439bce1bba16a8f1187889cc710c8c3ec9485926e3668226f42d215d21` |
| Source and ranking lock | `1cdc1bc81a88b8c78551239ee4ee57516f9e9148bc962bccff6cdd708d3c2b98` |
| 60-case source-only inventory request rows | `956f8638222716396ebcfb034a40a297b947afe71373b9aa60bb839934375b94` |
| Frozen Kimi source-fact lock | `30ecb4f9c1f3fafbbd04657ed7e3c505465fe9e87bd4300c9391d7ca1889f217` |
| Source family and lexical overlap verification | `bc179f1fffacf8bf775aaaed83afbc2a660c0e4b7d7788ac206febfd47c80ea5` |
| Mechanically admissible 200-note reference candidate file | `331671ade258716d82b0e160c2ac7a2b53ee7b88b412f87bcdb5035b519eaed9` |
| Mechanically admissible 60-note development reference candidate file | `fcb645d6daf0c770cb3137ccf4aa24378bfa195ad3b22fb6d6888cf44c72eab2` |
| Source-adjudicated 200-note test references | `59d6f01dc1b600ea08ca97058c044d0d8b9ab31f82de420cd5e8a795253a9a9a` |
| Source-adjudicated 60-note development references | `fe59d9c1bb3581757c14fdf3539ccec274eaac4b9128f88bdc33f9d106768e79` |

The four tuned arms use the same locked audit for selection. Rank by critical-error cases per locked note, then source-grounded passes, then smaller size. Missing or unusable reports count for the first ranking criterion and are also reported separately. Report provider metrics and any matched base outputs as secondary evidence. Resolve all otherwise usable grades before ranking.

Kimi source-only job `36bac075-5404-43e9-a408-9ac5f8db7048` returned 60 replies, of which 51 matched their assigned IDs. The model echoed the format placeholder in nine. Immutable retry jobs `3987d8ce-83e3-4249-8b09-491819820174` and `6e100ec2-f9d1-4656-ae37-58a4f479ca93` recovered six and three. All 971 facts bind to literal source excerpts. The inventory and subsequent grading use separate Kimi tasks. Benchmarks estimate fidelity to the supplied note. Clinical use needs separate validation.

[Evaluation commands](../../study/narrative/evaluation/README.md) · [Distil results documentation](https://www.distillabs.ai/docs/build/model-training/)
