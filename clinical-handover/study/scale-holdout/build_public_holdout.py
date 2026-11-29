"""Build a public source-note pool disjoint from the frozen handover benchmark."""

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import NoteIndex


PRIMOCK_REVISION = "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5"
NHS_REVISION = "368a5bd2a55090a0bae3436f2823d606c5077158"
SIMSUM_REVISION = "fc27d1bf701bcda21da58e8c1e5b028ec7cf8b53"
NHS_URL = "https://huggingface.co/datasets/NHSEDataScience/synthetic_clinical_notes"
SIMSUM_URL = "https://huggingface.co/datasets/prabaey/simsum"
SOURCE_HASHES = {
    "primock57-cd2ac707.zip": "c2927bfac46cf99b68a76e27b5aa688ddc655ea92f3b8f355316f0a597bc8aea",
    "nhs-silver-patients.csv": "881daa1907b150545f96f3c0d6af1ae8363b0a81a56e14a80b55c49dcdb89853",
    "nhs-silver-synthetic_clinical_notes.csv": "2b33c63308c3dcdb6542d23b926acc570c235215eacc6975ac8b5879fca43299",
    "SimSUM.csv": "759d6f880105ca00e0084796f7aa7b7139c63ed022e7573a79c3e61c5f1eb826",
}
SIMSUM_FAMILY_FIELDS = (
    "pneu", "common_cold", "dysp", "cough", "pain", "fever", "nasal",
    "asthma", "smoking", "COPD", "hay_fever",
)
IGNORED_TITLED_WORDS = {
    "As", "At", "For", "In", "In Charge", "On", "On Call", "On Duty",
    "Reviewed", "To", "With",
}
PERSON_WORD = r"[A-Z][a-z]*(?:[-'’][A-Z]?[a-z]+)?"
TITLES = re.compile(
    rf"\b(?:Dr|Doctor|Mr|Mrs|Miss|Ms|Professor|Prof)\.?[ \t]+"
    rf"(?P<name>{PERSON_WORD}(?:[ \t]+{PERSON_WORD}){{0,2}})\b"
)
SIGNATURE = re.compile(
    rf"\b(?P<name>{PERSON_WORD}(?:[ \t]+{PERSON_WORD}){{1,2}})"
    r"(?=[ ,\t]+(?:GMC|NMC|HCPC|ANP|RN)\b)"
)
ID_FIELD = re.compile(
    r"(?P<label>\b(?:NHS(?:[ \t]+(?:number|no\.?))?|MRN|hospital number|"
    r"(?:medical )?record number|patient (?:ID|number)|admission ID|"
    r"(?:GMC|NMC|HCPC)(?:[ \t]+(?:number|PIN|registration))?)\b[ \t:#=-]*)"
    r"(?P<value>(?:[A-Z]{1,4}[- ]?)?\d[A-Z\d-]{3,}"
    r"(?:[ \t]+\d{2,4}){0,2})\b", re.IGNORECASE
)
DATE_OF_BIRTH = re.compile(
    r"(?P<label>\b(?:DOB|date of birth)\b[ \t:#=-]*)"
    r"(?P<value>\d{1,4}[./-]\d{1,2}[./-]\d{1,4})\b", re.IGNORECASE
)
UUID = re.compile(r"(?i)\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b")
EMAIL = re.compile(r"\b[A-Za-z0-9._+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<!\w)(?:(?:\+44|0044)\s?\d|0\d)[\d -]{8,13}\d\b")
RESIDUAL_ENCODING = re.compile(r"[\u0080-\u009f\u00c2\u00c3\u00e2\u00ce\u00ef\ufffd]")
VITALS = re.compile(
    r"\b(?:BP|HR|RR|temp(?:erature)?|SpO2|O2 sat|sats|blood pressure|"
    r"heart rate|respiratory rate|pulse)[ \t]*(?:(?:is|of|at|–|=|:)[ \t]*)?\d",
    re.IGNORECASE,
)
POLARITY = re.compile(
    r"\b(?:den(?:ies|ied)|no|negative|not|never|without|possible|possibly|"
    r"unsure|former|previously|uncertain|unknown|cannot|pending|recorded|"
    r"held|withheld|current)\b", re.IGNORECASE
)
INPATIENT_FIELDS = re.compile(
    r"\b(?:admission|clerking|review|ward round|AMWR|PMWR|PTWR|transfer|handover)\b",
    re.IGNORECASE
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def jsonlines(path):
    with path.open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source]


def csv_rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source, delimiter=delimiter))


def normalize(note):
    return note.replace("\r\n", "\n").replace("\r", "\n").strip()


def repair_encoding(note):
    # Restore specific UTF-8 punctuation and units misread as Windows-1252/Latin-1.
    for value in (
        "\u2018", "\u2019", "\u201c", "\u201d", "\u2013", "\u2014",
        "\u2022", "\u2026", "\u00b0", "\u00b1", "\u00b5", "\u00b2",
        "\u00b3", "\u00bc", "\u00bd", "\u00be", "\u2192", "\u2191",
        "\u2193", "\u03bc", "\u2264", "\u2265", "\u00a0", "\u202f",
    ):
        for encoding in ("cp1252", "latin-1"):
            variant = value.encode("utf-8").decode(encoding, errors="replace")
            if "\ufffd" not in variant:
                note = note.replace(variant, value)
    return note


def redact_administration(text, row_names=(), row_identifiers=()):
    masked = ID_FIELD.sub(r"\g<label>[ID]", text)
    masked = DATE_OF_BIRTH.sub(r"\g<label>[ID]", masked)
    for pattern in (UUID, EMAIL, PHONE):
        masked = pattern.sub("[ID]", masked)
    for identifier in row_identifiers:
        if identifier:
            masked = re.sub(
                rf"(?i)(?<!\w){re.escape(identifier)}(?!\w)", "[ID]", masked
            )

    names = set(name for name in row_names if name.strip())
    candidates = [match.group("name") for match in TITLES.finditer(masked)]
    names.update(name for name in candidates if name not in IGNORED_TITLED_WORDS)
    names.update(match.group("name") for match in SIGNATURE.finditer(text))
    redacted = masked
    for name in sorted(names, key=lambda name: (-len(name), name)):
        redacted = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "[NAME]", redacted)

    if re.findall(r"\d+", redacted) != re.findall(r"\d+", masked):
        raise ValueError("Name redaction changed a number")
    if POLARITY.findall(redacted) != POLARITY.findall(text):
        raise ValueError("Redaction changed a polarity or status term")
    if redacted.count("\n") != text.count("\n"):
        raise ValueError("Redaction changed source line breaks")
    return redacted


def make_case(source_type, source_id, source_group, source_url, source_revision,
              license_id, upstream_split, slice_label, note):
    return {
        "case_id": f"{source_type}-{source_id}",
        "note": note,
        "source_type": source_type,
        "source_group": source_group,
        "source_id": source_id,
        "source_url": source_url,
        "source_revision": source_revision,
        "license": license_id,
        "upstream_split": upstream_split,
        "study_split": "scale_holdout_candidate",
        "slice": slice_label,
        "note_sha256": digest(note.encode("utf-8")),
    }


def primock_cases(path):
    cases = []
    with zipfile.ZipFile(path) as archive:
        prefix = f"primock57-{PRIMOCK_REVISION}/"
        names = sorted(name for name in archive.namelist()
                       if name.startswith(f"{prefix}notes/") and name.endswith(".json"))
        if len(names) != 57:
            raise ValueError("Unexpected number of PriMock57 consultation notes")
        for name in names:
            relative = name.removeprefix(prefix)
            row = json.loads(archive.read(name))
            source_id = Path(name).stem
            if source_id != f"day{row['day']}_consultation{row['consultation']:02d}":
                raise ValueError(f"PriMock57 filename and consultation mismatch for {source_id}")
            note = redact_administration(normalize(row["note"]))
            url = f"https://github.com/babylonhealth/primock57/blob/{PRIMOCK_REVISION}/{relative}"
            cases.append(make_case(
                "primock57", source_id, f"primock57-{source_id}", url, PRIMOCK_REVISION,
                "CC-BY-4.0", "all", "mock_primary_care", note,
            ))
    return sorted(cases, key=lambda row: digest(row["case_id"].encode("utf-8")))


def nhs_cases(directory):
    patients = {}
    for row in csv_rows(directory / "nhs-silver-patients.csv"):
        key = row["person_id"]
        identity = (row["full_name"], row["nhs_number"])
        if key in patients and patients[key] != identity:
            raise ValueError(f"Inconsistent NHS aliases for {key}")
        patients[key] = identity

    by_person = defaultdict(list)
    notes = csv_rows(directory / "nhs-silver-synthetic_clinical_notes.csv")
    if len(notes) != 1602 or len(patients) != 50:
        raise ValueError("Unexpected NHS note or patient count for the pinned Silver release")
    for row in notes:
        clean = repair_encoding(normalize(row["clean_note_text"]))
        if not 85 <= len(clean.split()) <= 400 or RESIDUAL_ENCODING.search(clean):
            continue
        names = (patients[row["person_id"]][0],)
        identifiers = (patients[row["person_id"]][1], row["person_id"], row["admission_id"])
        note = redact_administration(clean, names, identifiers)
        vitals_count = len(VITALS.findall(note))
        if vitals_count < 1 or not POLARITY.search(note):
            continue
        quality = (
            bool(INPATIENT_FIELDS.search(row["note_subject"])),
            min(4, vitals_count),
            min(3, len(POLARITY.findall(note))),
            min(220, len(note.split())),
        )
        source_id = row["clinical_note_id"]
        family = digest(row["person_id"].encode("utf-8"))[:20]
        case = make_case(
            "nhs_silver", source_id, f"nhs_silver-{family}",
            f"{NHS_URL}/blob/{NHS_REVISION}/silver/synthetic_clinical_notes.csv", NHS_REVISION,
            "MIT", "silver", row["note_type"], note,
        )
        by_person[row["person_id"]].append((quality, case))
    for person_id, ranked in sorted(by_person.items()):
        ranked.sort(key=lambda item: (tuple(-value for value in item[0]), item[1]["source_id"]))
        yield person_id, [case for _, case in ranked]


def simsum_cases(path):
    rows = csv_rows(path, delimiter=";")
    if len(rows) != 10000 or len({row[""] for row in rows}) != 10000:
        raise ValueError("Unexpected number of SimSUM records")
    ranked = sorted(rows, key=lambda row: digest(f"simsum-{row['']}".encode("utf-8")))
    for row in ranked:
        note = redact_administration(normalize(row["advanced_text"]))
        if len(note.split()) < 65 or not VITALS.search(note) or not POLARITY.search(note):
            continue
        # Rows with an identical clinical pattern or two note renderings share a family.
        group = digest("|".join(row[field] for field in SIMSUM_FAMILY_FIELDS).encode("utf-8"))
        yield make_case(
            "simsum", row[""], f"simsum-{group[:20]}",
            f"{SIMSUM_URL}/blob/{SIMSUM_REVISION}/SimSUM.csv", SIMSUM_REVISION,
            "CC-BY-4.0", "all", "compact_respiratory_scenario", note,
        )


def frozen_notes(test, manifest, train):
    test_rows = jsonlines(test)
    metadata = jsonlines(manifest)
    if len(test_rows) != 300 or len(metadata) != 300:
        raise ValueError("Expected the frozen 300-note test set and original manifest")
    index = NoteIndex()
    case_ids = set()
    source_groups = set()
    for row, case in zip(test_rows, metadata, strict=True):
        note = next(message["content"] for message in row["messages"] if message["role"] == "user")
        if digest(note.encode("utf-8")) != case["note_sha256"]:
            raise ValueError(f"{case['case_id']} does not match the frozen note hash")
        if index.add(note):
            raise ValueError(f"{case['case_id']} duplicates another frozen note")
        case_ids.add(case["case_id"])
        source_groups.add(case["source_group"])
    if train:
        for row in jsonlines(train):
            note = next(message["content"] for message in row["messages"] if message["role"] == "user")
            index.add(note)
    return index, case_ids, source_groups


def build(directory, test, manifest, train):
    for filename, expected in SOURCE_HASHES.items():
        if digest((directory / filename).read_bytes()) != expected:
            raise ValueError(f"{filename} does not match the pinned download hash")

    index, case_ids, groups = frozen_notes(test, manifest, train)
    selected = []
    skipped = Counter()

    def accept(case):
        duplicate = index.add(case["note"]) if (
            case["case_id"] not in case_ids and case["source_group"] not in groups) else "same_family"
        if duplicate:
            skipped[(case["source_type"], duplicate)] += 1
            return False
        selected.append(case)
        case_ids.add(case["case_id"])
        groups.add(case["source_group"])
        return True

    for case in primock_cases(directory / "primock57-cd2ac707.zip"):
        accept(case)
    for _, ranked in nhs_cases(directory):
        for case in ranked:
            if accept(case):
                break
    num_simsum = 0
    for case in simsum_cases(directory / "SimSUM.csv"):
        num_simsum += int(accept(case))
        if num_simsum == 35:
            break
    # Prefer an even split of independently authored mock encounters and inpatient notes.
    pri = [case for case in selected if case["source_type"] == "primock57"]
    nhs = [case for case in selected if case["source_type"] == "nhs_silver"]
    simsum = [case for case in selected if case["source_type"] == "simsum"]
    if len(pri) < 50 or len(nhs) != 50 or len(simsum) != 35:
        raise ValueError("Insufficient distinct public candidates for the planned source mix")
    primary = pri[:50] + nhs[:50]
    reserves = pri[50:] + nhs[50:] + simsum
    print(f"Rejected duplicate/group candidates: {dict(skipped)}")
    return primary + reserves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("original_test", type=Path)
    parser.add_argument("original_manifest", type=Path)
    parser.add_argument("--original-train", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("public-cases.jsonl"))
    args = parser.parse_args()
    cases = build(args.downloads, args.original_test, args.original_manifest, args.original_train)
    payload = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases).encode("utf-8")
    args.output.write_bytes(payload)
    print(f"First 100: {dict(Counter(case['source_type'] for case in cases[:100]))}")
    print(f"All {len(cases)}: {dict(Counter(case['source_type'] for case in cases))}")
    print(f"SHA-256 {digest(payload)}")


if __name__ == "__main__":
    main()
