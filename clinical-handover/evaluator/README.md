# Handover Lab

Practice checking a handover against its source, then see where the existing Qwen model agrees or fails. The lab uses 50 simulated notes and 250 short answers. Every case has a required fact and optional background. The task is to preserve that fact without inventing anything.

**For education and research only.** Use simulated text. There is no clinical validation, real patient workflow or connection to a doctor.

## Start in a public clone

From the repository root, use Python 3.11 or newer. The saved run needs no packages, weights, API key or internet connection.

```bash
python3 clinical-handover/evaluator/run.py serve
```

Open [http://127.0.0.1:8321/](http://127.0.0.1:8321/) and keep the terminal open. Stop with Ctrl+C. On Windows, double-click [start.cmd](start.cmd) or use `py -3 clinical-handover/evaluator/run.py serve --open`. If another service is using the port, pass `--port 0` for a free one.

![Benchmark dashboard with review threshold, error counts and source-linked cases](benchmark.png)

## Try a case

1. **Practice** hides both labels. Read the source and answer, choose an error type, then compare with the reference and the model. Wrong variants include a quote that identifies the issue and a faithful rewrite.
2. **Benchmark** lets you switch between the top label and an exploratory grouping of all errors, change the threshold, inspect errors that passed and compare the five answer types. Try **Evaluation** to view only the 30 cases held back from prompt development. Click a case to see the model's five scores.
3. **Review queue** hides the recorded predictions until you submit a label. Your reviews affect the pending count and leave model metrics unchanged. Export a JSON report to keep the benchmark decisions, confusion matrix, threshold sweep and your labels for the selected split. Filters only change what the table displays.
4. **Check a handover** starts with a wrist injury example. The source says the X-ray result is pending. The answer mentions only the order. The intended label is **partial**. Select another saved version or edit the answer.

**Offline replay** matches all three text fields exactly. New wording gets only literal checks for numbers and shared words, and always goes to review. **Local model** mode adds scoring of new text and generation of source-cited drafts. Follow the [CPU setup](BUILD.md) to use the public 3,000-pair adapter. The live checker and saved benchmark can use different models. The current model is named on each screen.

You can add a custom example to the review queue in this tab. The text and manual review disappear on reload and stay out of exports. Benchmark review labels and practice choices use session storage when available. They are keyed to the run. The server binds to loopback, accepts requests only at its local address, and does not write submitted text to disk. The browser and OS can have their own storage policies.

## What the public model scored

The [released Qwen3.5-4B adapter](../../model/README.md) trained on 3,000 narrative pairs was run locally in Q4_K_M format with llama.cpp b11669 on a Linux CPU. All 250 answers returned valid score distributions. The model chose the exact label for 67/100 development answers and **101/150 evaluation answers (67.3%)**. On the evaluation split, treating any of the four error labels as a warning gave **142/150 correct faithful-or-flawed decisions** before any deferral.

| Evaluation reference | Exact matches out of 30 | Most common mistake |
| --- | ---: | --- |
| Preserved | 29 | Called one unsupported |
| Contradicted | 10 | Called 20 unsupported |
| Partial | 23 | Called seven preserved |
| Omitted | 9 | Called 20 partial |
| Unsupported | 30 | None in this set |

**Inspect a miss.** Choose Evaluation, 90% and the Errors passed filter. In `3eec3fdb4931`, the source says “SpO2 97% on room air”. The candidate keeps the percentage but drops “on room air”. Qwen chose preserved with a score above 94%. A student who relied on that answer alone would miss the omitted detail.

### How the threshold changes review work

These are counts from the same **150 evaluation answers**, including 120 intentionally flawed variants. The top-label rule is the original benchmark. We set the default to 90 before running the evaluation. The threshold is illustrative and has no clinical validation.

| Routing rule | Threshold | Passed | Flagged | For review | Errors passed | False flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top label | 0% | 36 | 114 | 0 | 7 | 1 |
| Top label | 70% | 30 | 44 | 76 | 4 | 0 |
| Top label | 90% | 19 | 6 | 125 | 1 | 0 |
| Top label | 95% | 13 | 2 | 135 | 0 | 0 |
| Any error, exploratory | 90% | 19 | 89 | 42 | 1 | 1 |

At 90%, the original rule automatically caught six of the 120 errors, sent 113 to review and missed one. Raising the threshold reduced automatic mistakes and increased human review in this sample. The zero misses at 95% cover only 13 passes.

**Exploratory comparison.** After inspecting these results, we added an “Any error” option to the saved benchmark and its queue. It compares the preserved score with its complement, the combined probability of all four error types. The larger score determines the proposed action. Scores below threshold and ties go to review. This can produce a strong warning when the exact error type is unclear. At 90% it sent 83 fewer answers to review, retained the same miss and falsely flagged one faithful answer. This comparison needs an independent test set. It does not change the live checker or certify time saved by clinicians.

## How scoring works

The same model that writes narrative drafts acts as a five-way verifier. Its weights are unchanged. The prompt includes five invented demonstrations, one per class, followed by the two source excerpts and the answer as JSON. It never includes the tested case's reference label, ID, split, feedback or sibling answers.

| Reference label | Meaning |
| --- | --- |
| Preserved | All required details are conveyed and every claim is supported. |
| Contradicted | A direct conflict, such as a changed dose or a pending result stated as final. |
| Partial | Some of the required fact remains but a detail is lost. |
| Omitted | The required fact is absent even if the answer correctly repeats the context. |
| Unsupported | The answer introduces a claim absent from the source. |

The prompt gives direct conflicts priority, then unsupported additions, then missing content. For example, inventing a normal result for a pending test is a contradiction. Adding an unrelated allergy is an unsupported claim.

[The verifier](verifier.py) constrains llama.cpp to the single-token words `correct`, `wrong`, `partial`, `missing` and `extra`. It applies the same logit offset to all five because b11669 can accept a sampled token before masking other tokens. This preserves relative odds within the five choices. It reads all five probabilities at temperature 1 and takes the unique maximum, independently of the sampled token. Incomplete distributions, ties, failed requests and invalid output go to review. The highest score measures model preference among five choices. **A score of 90% does not mean a 90% chance of being right.**

- **Pass** requires a preserved prediction with score at or above the threshold.
- **Flag** requires an error prediction with score at or above the threshold.
- **Review** covers lower scores and unresolved responses. Raising the threshold can only increase or maintain this count.

An error that passes is a flawed answer routed to pass. A false flag is a faithful answer routed to flag. A wrong error category can still catch a flawed answer. Exact label accuracy counts only the correct category across all answers, including those later routed to review. A deferred answer is never counted as caught by the model. The JSON report uses `null` for rates with an empty denominator.

## Data and limits

[The 50 cases](cases.json) use 15 [project seed notes](../study/seed-notes.json) and 35 [NHS England Silver synthetic notes](../study/scale-holdout/README.md). Each context and focus is a verbatim excerpt that the loader checks against the original. NHS material is © 2026 Crown Copyright NHS England, distributed under the [MIT license](../study/scale-holdout/LICENSE-NHS.txt). The [model terms](../../model/README.md#licenses) are separate.

[The benchmark](benchmark.py) assigns source IDs to development or evaluation before generating five variants. Within each source collection it orders IDs by SHA-256 and takes the first 40% for development. Development has 20 cases and evaluation has 30. The split holds cases apart for this experiment. It does not establish that the source notes are unseen by every previous model or study. Prompt design used development examples only. Once results are inspected, use a fresh test set to validate further changes.

The reference labels come from deliberately edited examples with no independent clinician review. Four in five answers contain errors by design. Variants from the same note are related. In particular, omitted answers are short and unsupported answers append a sentence. A model can exploit these patterns. These results cannot estimate accuracy on real students, complete handovers, or a clinical population. The live draft and checker can share the same model and the same mistakes. A human must make the final judgment.

## Reproduce and test

```bash
cd clinical-handover/evaluator
python3 run.py cases --split development > development.jsonl
python3 run.py report --split evaluation --threshold 90 > handover-evaluation.json
python3 run.py report --split evaluation --threshold 90 --policy issue > handover-exploratory.json
python3 -m unittest discover -s tests
```

[The captured run](recorded.json) includes a fingerprint of all trial inputs and labels, GGUF and template hashes, runtime revision, request hash and per-answer probabilities. Replaying a different set of examples or a partial results file fails validation. See [running a fresh benchmark](BUILD.md#run-a-fresh-benchmark) for the model commands and interrupted-run recovery.

For the optional browser smoke test, install the Playwright Python package and Chromium in your development environment, then run `python3 tests/browser_smoke.py`. It launches a temporary loopback server and checks threshold counts against the Python metrics, review isolation, practice, exports, edited answers and mobile widths.
