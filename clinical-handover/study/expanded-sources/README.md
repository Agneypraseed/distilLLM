# Expanded study source-note extraction

These builders recreate the MedDeID and Synthetic Hospital source inputs used for the expanded handover study. Use Python 3.11 or later with SQLite JSON support. Keep the official release files, archived inputs and extracted notes in your local study archive.

## Study archive

Pass the directory containing the paths below as `--scratch-root`. Exact replay requires the original comparison files used to detect duplicates. Set `--reserve-cases` if the 142-row public reserve file is in a separate archive. These files include earlier study data, so use the recorded hashes when assembling an archive for replay.

| Archive path or separate file | Rows | SHA-256 |
| --- | ---: | --- |
| `qwen-scaling/datasets/10000/train.jsonl` | 10,000 | `06ce0bc636e96885cae3a873f7cf1c79d588b3cfbf07eecd4086d5619bf583dd` |
| `qwen-scaling/datasets/evaluation/combined/test.jsonl` | 400 | `f82bcbb31e130eb61b757f714be66f0340eefe910b7fc0372b601ad4a7e7aec9` |
| `development/test.jsonl` | 80 | `ac415319431827f9ad740d137f214787cbfbbb09999f1ce2624f928f4abfba3e` |
| `qwen-scaling/public-mix-source/test-cases.jsonl` | 85 | `40f181937df08d11def959a4078774e66650cc87675dacd8f3a2a207a686d93a` |
| `qwen-scaling/public-mix-source/train-candidates.jsonl` | 1,200 | `c774270c73d602565b1bd345422105e846ebc8737b927a9f9661b6d461fc90d4` |
| `clinical-handover/study/scale-holdout/public-cases.jsonl` or the same archived file | 142 | `73490442191eb96f1747f696261645e8e0a39923a62af1054a98c174c7b3dbc7` |

The Synthetic Hospital builder uses the first four files in table order by default. Use repeated `--avoid` arguments to supply their paths explicitly. The MedDeID builder uses all six. Both builders default to a separate `expanded-public-mix/rebuilt/` directory inside the study archive.

## MedDeID English

Hellemans, Stroobants, Scheurwegs, Meysman, Jorens, and Laukens published the synthetic English corpus under CC BY 4.0. Cite the authors and disclose the masking changes. The extraction verifies the published character offsets, masks synthetic identifiers, and preserves contextual ages, clinical dates and measured values. It reserves 50 distinct cases from the development release before screening training candidates. The author's separate 300-note benchmark is outside this extraction. [Paper](https://arxiv.org/abs/2609.10049) · [Pinned English release](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/tree/ef7e791afe0485babbd15cfc8da4ede81c99577f) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Use revision `ef7e791afe0485babbd15cfc8da4ede81c99577f`. Save the pinned files under one directory. The builder accepts the original subdirectories or the run archive's flat layout.

| File | SHA-256 |
| --- | --- |
| [source/development.jsonl](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/resolve/ef7e791afe0485babbd15cfc8da4ede81c99577f/source/development.jsonl) | `ea77758db5f91dc992a23fc756e0d30958ba75750845fa78ec874bf96404fe45` |
| [provenance/source-manifest.json](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/resolve/ef7e791afe0485babbd15cfc8da4ede81c99577f/provenance/source-manifest.json) | `ec7140ee69020952b2ef0a8ace8e179a22a24935ac73ac37e4057914fab50fb3` |
| [CHECKSUMS.sha256](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/resolve/ef7e791afe0485babbd15cfc8da4ede81c99577f/CHECKSUMS.sha256) | `204a5f63b4429cb92c2f4082d2d1114ef43f7fd18afcc67d22918bce5416184f` |
| [LICENSE](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/resolve/ef7e791afe0485babbd15cfc8da4ede81c99577f/LICENSE) | `127bae2f213aac1d276ee60b1ca5b0bfe26d48c8bcf948b1b3289b69e0d17a18` |
| [README.md](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/resolve/ef7e791afe0485babbd15cfc8da4ede81c99577f/README.md) | `f37b4521d9cfbf9934d5ea633d52a3034be88679d33abc9f96eef88f38f1da10` |

The English card declares CC BY 4.0. The pinned license file carries a Dutch-corpus heading and the same license terms. The publisher checksum list records an earlier card digest. The builder checks the pinned card separately and records both values.

```text
python -B clinical-handover/study/expanded-sources/build_meddeid.py --scratch-root /path/to/study-run --source-dir /path/to/meddeid-release --output-dir /path/to/rebuilt/meddeid
```

## Synthetic Hospital v1.3

Christine Park, Valerie Chen, and Tim Dettmers publish the simulated notes for research. The authors permit redistribution of the released synthetic files and designate the official training split for training. They exclude clinical decision-making use. The repository MIT license applies to code. The builder uses published encounter notes and patient split assignments, selects one encounter per public evaluation patient, and removes the dated header and clinician name. The output contains observed notes and pseudonymous source keys. [Paper](https://arxiv.org/abs/2609.30027) · [Author terms](https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/README.md#license--citation) · [Data card](https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/DATA_CARD.md) · [Release v1.3](https://github.com/sparkcpark/synthetic_hospital/releases/tag/v1.3)

Use revision `77cc57e9c595ce731bbdde4fabdcbd25a8458ae2`. Place both SQLite assets in the directory passed to `--upstream`.

| File | SHA-256 |
| --- | --- |
| [benchmark_v1.3.db](https://github.com/sparkcpark/synthetic_hospital/releases/download/v1.3/benchmark_v1.3.db) | `8fb8eb114508f272588b6121ca78cff53a6fc2e5f47d7aa01bfbb5bcef4e6ddb` |
| [patient_profiles.db](https://raw.githubusercontent.com/sparkcpark/synthetic_hospital/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/patient_profiles.db) | `e8feed95f8c0e67f50cfc21041fe8f0b2cf18d28a4a242c073a2849995766b1d` |

```text
python -B clinical-handover/study/expanded-sources/build_synthetic_hospital.py --scratch-root /path/to/study-run --upstream /path/to/synthetic-hospital-release --out-dir /path/to/rebuilt/synthetic-hospital
```

## Replayed artifacts

| Source | Extract | Notes | SHA-256 |
| --- | --- | ---: | --- |
| MedDeID | `train-candidates.jsonl` | 6,462 | `d56d7579130c998ae32806e20b257686bf304def8783ac027ff3c4b7ff3f703b` |
| MedDeID | `evaluation-cases.jsonl` | 50 | `4f51f2db898635c345fa7607261b2435507141a11a4e38ea4646dd7fd61f74c1` |
| Synthetic Hospital | `train.jsonl` | 3,534 | `59592fc2fc0d5369eebda28b4da468114d95bdf9a0e7112b08475eb13bc8922b` |
| Synthetic Hospital | `public-holdout-50.jsonl` | 50 | `cd24fbc6d62c88077fe006cf2a06296c92aa8e7441d9c79ae10b8ce937ab5189` |
