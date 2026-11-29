"""Freeze a separate panel of patient-actor reports from the 2026 AMIE OSCE study."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import data_build as study


DOI = "https://doi.org/10.1038/s41586-026-10764-5"
CSV_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13421318.1/41586_2026_10764_MOESM5_ESM.csv"
CSV_SHA = "e169e093015500a3a4b512d392fe0cd1f3482b66d7389c9ff4c021fafd0d092c"
FROZEN_STUDY = "bb24ab463db5024d79bd9e8a1babd6c4a44ce08984ea53df40af45f7d75e8d4b"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = "Valentin Liévin, Anil Palepu, Wei-Hung Weng et al., Nature (2026)"
FIELD = "Visit 1 AMIE Conversation"

# One-based scenario numbers and one-based *patient-only* turn numbers. Keep each
# selected turn whole. This list was source-reviewed before any model saw the panel.
SELECTION = {
    5: (1, 2, 3), 10: (2, 3, 5), 12: (1, 2, 3), 16: (1, 2, 3),
    25: (1, 2, 3), 27: (1, 2, 3), 33: (1, 2, 3), 38: (1, 2, 3),
    44: (1, 2, 3), 50: (1, 2, 3), 55: (2, 3, 5), 59: (1, 2, 3, 4, 5),
    62: (1, 2, 3), 67: (1, 2, 3), 75: (2, 3, 5), 79: (2, 3, 4),
    84: (2, 3, 5), 85: (1, 2, 3, 4), 98: (1, 2, 3), 99: (1, 2, 3),
}


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select(path, previous):
    if file_hash(path) != CSV_SHA:
        raise ValueError("Supplementary Data 3 differs from the published snapshot")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        raw = list(csv.DictReader(stream))
    by_case = {int(row["Scenario Number"]): row for row in raw}
    if len(by_case) != 120 or len(raw) != 120:
        raise ValueError("Unexpected AMIE supplement scenario count")
    panel, rejected = [], Counter()
    for number, turns in SELECTION.items():
        row = by_case[number]
        if row["Subset"] != "Evaluation" or tuple(sorted(set(turns))) != turns:
            raise ValueError(f"Invalid evaluation case or turn ordering in {number}")
        chat = json.loads(row[FIELD])
        patient = [(line, event["message"]) for line, event in enumerate(chat, 1) if event["sender"] == "Patient"]
        indexes, utterances = zip(*(patient[turn - 1] for turn in turns))
        patient_name = json.loads(row["Patient Background"])["Name"].strip()
        note = "\n".join(f"Patient: {text}" for text in utterances)
        if patient_name and re.search(rf"\b{re.escape(patient_name)}\b", note, re.I):
            raise ValueError(f"Scenario character name in selection {number}")
        site, category = row["Location"], row["Category"]
        # Easy and difficult scenarios share an underlying clinical presentation.
        family = study.sha("\0".join([site, category, row["Condition"].strip().casefold()]))
        source = dict(case_id=f"amie-disease-management-eval-{number:03d}-visit-1", note=note,
                      source_type="google_amie_patient_actor", source_group="amie-2026-family-" + family[:24],
                      source_url=CSV_URL, source_revision=CSV_SHA, license="CC-BY-4.0", license_url=LICENSE,
                      source_native_id=str(number), upstream_split="Evaluation", slice=category, locale=site)
        prepared = study.prepare(source, previous, rejected)
        if not prepared or prepared["previous_exposure"] != study.UNSEEN:
            raise ValueError(f"Input check rejected {number}: {dict(rejected)}")
        prepared.update(split="external_coverage", published_study=DOI, attribution=ATTRIBUTION,
                        source_column=FIELD, source_speaker="Patient", patient_turns=list(turns),
                        original_message_indices=list(indexes), utterance_sha256=[study.sha(s) for s in utterances])
        panel.append(prepared)
    strata = Counter((row["locale"], row["slice"]) for row in panel)
    if len(strata) != 10 or set(strata.values()) != {2} or len({r["source_group"] for r in panel}) != 20:
        raise ValueError("Expected 20 distinct study families, two in each of 10 site/specialty cells")
    return panel


def check_disjoint(panel, frozen, history):
    path = frozen / "dataset-manifest.json"
    if file_hash(path) != FROZEN_STUDY:
        raise ValueError("Expected the original frozen narrative cohort")
    index = study.FullPostingsIndex()
    case_ids = {r["case_id"] for r in panel}
    families = {r["source_group"] for r in panel}
    for row in panel:
        if study.build_public_mix.add_reference(index, row["note"]):
            raise ValueError("Duplicate within the external panel")
    counts = Counter()

    def check(path, expected_hash, group, is_native):
        if file_hash(path) != expected_hash:
            raise ValueError(f"Changed overlap anchor {path}")
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                row = json.loads(line)
                if not is_native and (row["case_id"] in case_ids or row["source_group"] in families):
                    raise ValueError(f"Source case or family overlaps {group}")
                note = next(m["content"] for m in row["messages"] if m["role"] == "user") if is_native else row["note"]
                if study.build_public_mix.conflict(index, note):
                    raise ValueError(f"Exact or near duplicate with {group}")
                counts[group] += 1

    for split, metadata in json.loads(path.read_bytes())["splits"].items():
        check(frozen / split / "manifest.jsonl", metadata["sha256"]["manifest.jsonl"], "current_cohort_including_reserve", False)
    for name in (f"{study.OLD}/augmented/train.jsonl", f"{study.OLD}/evaluation/combined/test.jsonl", "development/test.jsonl"):
        check(history / name, study.SNAPSHOTS[name], "prior_study_records", True)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--frozen", type=Path, default=study.DEFAULT_OUT)
    parser.add_argument("--history", type=Path, default=study.DEFAULT_RUN)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.frozen.resolve()):
        parser.error("Choose an external output directory outside the frozen cohort")
    rows = select(args.csv, study.prior(args.history))
    checked = check_disjoint(rows, args.frozen, args.history)
    exports = {"manifest.jsonl": study.encoded(rows),
               "inputs.jsonl": study.encoded([{"messages": [study.message(r["note"])]} for r in rows]),
               "ATTRIBUTION.txt": (HERE / "ATTRIBUTION.txt").read_text(encoding="utf-8").encode()}
    counts = {"rows": len(rows), "scenario_families": len({r["source_group"] for r in rows}),
              "patient_turns": sum(len(r["patient_turns"]) for r in rows),
              "by_site": dict(sorted(Counter(r["locale"] for r in rows).items())),
              "by_specialty": dict(sorted(Counter(r["slice"] for r in rows).items()))}
    summary = dict(status="optional external coverage; source inputs only", study=DOI,
                   source_csv_sha256=CSV_SHA, frozen_cohort_manifest_sha256=FROZEN_STUDY,
                   **counts, overlap_checked=checked, normalized_exact_or_trigram_jaccard_0_8_matches=0,
                   sha256={key: study.sha(value) for key, value in exports.items()})
    exports["coverage.json"] = (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode()
    for filename, value in exports.items():
        study.write_locked(args.out / filename, value)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
