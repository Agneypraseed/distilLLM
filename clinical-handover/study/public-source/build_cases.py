"""Select and redact the public source-note portion of the handover benchmark."""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path


REPOSITORY = "https://github.com/microsoft/clinical_visit_note_summarization_corpus"
REVISION = "293e454917c562361409232f65e9d870a45af026"
ARCHIVE_ROOT = f"clinical_visit_note_summarization_corpus-{REVISION}"
SOURCE_DIRECTORY = "data/aci-bench/challenge_data"
SPLITS = (
    ("test1", "clinicalnlp_taskB_test1", 40, 40),
    ("test2", "clinicalnlp_taskC_test2", 40, 40),
    ("test3", "clef_taskC_test3", 40, 40),
    ("valid", "valid", 20, 20),
    ("train", "train", 67, 60),
)

TITLED_NAME = re.compile(
    r"\b(?:Mr|Mrs|Miss|Ms|Dr)\.? +"
    r"([A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?(?: +[A-Z][a-z]+){0,2})"
)
NAME_FORMAT = re.compile(r"[A-Za-z]+(?:[ '-][A-Za-z]+)*")
AGE_INTRODUCTION = re.compile(
    r"\b(?:[A-Z][a-z]{2,}(?:[-'][A-Z]?[a-z]+)? +){1,2}"
    r"(?=(?:(?:is|was) )?a (?:pleasant )?\d{1,3}\b)"
)
EXTRA_NAMES = {
    "D2N024": ("Ruth Sanchez",),
    "D2N026": ("Betty Ross",),
    "D2N100": ("Kayla",),
}
REDACTION = "[NAME]"


def read_csv(archive, filename):
    name = f"{ARCHIVE_ROOT}/{SOURCE_DIRECTORY}/{filename}"
    with archive.open(name) as entry, io.TextIOWrapper(
        entry, encoding="utf-8-sig", newline=""
    ) as source:
        return list(csv.DictReader(source))


def redact_note(row, metadata):
    note = row["note"].replace("\r\n", "\n").replace("\r", "\n").strip()
    encounter_id = row["encounter_id"]
    first = metadata["patient_firstname"].strip()
    last = metadata["patient_familyname"].strip()
    patient_names = [name for name in (first, last) if NAME_FORMAT.fullmatch(name)]
    doctor = re.sub(r"^Dr\.?\s+", "", metadata["doctor_name"].strip())
    title_names = TITLED_NAME.findall(note)
    introduction_names = {
        match.group().strip() for match in AGE_INTRODUCTION.finditer(note)
    } - {"There"}

    # Metadata spelling can differ from the name used in the actual note.
    names = {
        doctor,
        *patient_names,
        " ".join(patient_names),
        *title_names,
        *introduction_names,
        *EXTRA_NAMES.get(encounter_id, ()),
    }
    patterns = []
    for name in sorted(names - {""}, key=lambda value: (-len(value), value)):
        variants = {name, name.title(), name.upper()}
        patterns.extend(re.escape(value) for value in sorted(variants))
    redacted = note
    if patterns:
        redacted = re.sub(r"(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)", REDACTION, note)
    if re.findall(r"\d+", redacted) != re.findall(r"\d+", note):
        raise ValueError(f"Name redaction changed a numeric value in {encounter_id}")
    for upstream_id in (encounter_id, metadata["id"].strip()):
        if upstream_id:
            redacted = re.sub(
                rf"(?i)(?<!\w){re.escape(upstream_id)}(?!\w)", "[ID]", redacted
            )
    return redacted


def build_cases(archive_path):
    cases = []
    with zipfile.ZipFile(archive_path) as archive:
        for split, stem, expected, quota in SPLITS:
            filename = f"{stem}.csv"
            rows = read_csv(archive, filename)
            metadata_rows = read_csv(archive, f"{stem}_metadata.csv")
            metadata = {row["encounter_id"]: row for row in metadata_rows}
            if (
                len(rows) != expected
                or len(metadata_rows) != expected
                or len(metadata) != expected
                or set(metadata) != {row["encounter_id"] for row in rows}
            ):
                raise ValueError(f"Unexpected upstream row counts or encounter IDs in {split}")
            for row in sorted(rows, key=lambda item: item["encounter_id"])[:quota]:
                encounter_id = row["encounter_id"]
                original_metadata = metadata[encounter_id]
                if original_metadata["dataset"] != row["dataset"]:
                    raise ValueError(f"Source cohort does not match metadata for {encounter_id}")
                note = redact_note(row, original_metadata)
                case_id = f"aci-bench-{encounter_id}"
                cases.append({
                    "case_id": case_id,
                    "note": note,
                    "source_group": case_id,
                    "source_url": f"{REPOSITORY}/blob/{REVISION}/{SOURCE_DIRECTORY}/{filename}",
                    "license": "CC-BY-4.0",
                    "source_revision": REVISION,
                    "upstream_split": split,
                    "source_type": "aci_bench",
                    "study_split": "test",
                })

    if len(cases) != 200 or any(not case["note"] for case in cases):
        raise ValueError("Expected 200 nonempty public source notes")
    for key in ("case_id", "source_group", "note"):
        if len({case[key] for case in cases}) != len(cases):
            raise ValueError(f"Duplicate {key} in the public source notes")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Pinned GitHub source ZIP")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("cases.jsonl"))
    args = parser.parse_args()
    cases = build_cases(args.archive)
    payload = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    data = payload.encode("utf-8")
    args.output.write_bytes(data)
    print(f"{len(cases)} notes from {dict(Counter(case['upstream_split'] for case in cases))}")
    print(f"SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
