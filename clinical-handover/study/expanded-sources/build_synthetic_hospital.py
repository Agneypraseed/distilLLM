"""Build train and public-benchmark observed-note extracts from Synthetic Hospital v1.3."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import file_digest, sha256
import json
from math import ceil
from pathlib import Path
import re
import sqlite3
import statistics
import sys


STUDY = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH_ROOT = STUDY.parents[2] / ".trial-tools/study-run"
sys.path.insert(0, str(STUDY))
from prepare import NoteIndex, read_rows


REVISION = "77cc57e9c595ce731bbdde4fabdcbd25a8458ae2"
BENCHMARK_SHA256 = "8fb8eb114508f272588b6121ca78cff53a6fc2e5f47d7aa01bfbb5bcef4e6ddb"
PROFILE_SHA256 = "e8feed95f8c0e67f50cfc21041fe8f0b2cf18d28a4a242c073a2849995766b1d"
REPOSITORY = "https://github.com/sparkcpark/synthetic_hospital"
RELEASE = REPOSITORY + "/releases/tag/v1.3"
DATA_TERMS = "Synthetic Hospital v1.3 author data-release terms"
EXPECTED_SPLITS = {"heldout": (268, 1185), "public": (200, 878), "train": (800, 3539)}
PRIOR_NOTES = (
    "qwen-scaling/datasets/10000/train.jsonl",
    "qwen-scaling/datasets/evaluation/combined/test.jsonl",
    "development/test.jsonl",
    "qwen-scaling/public-mix-source/test-cases.jsonl",
)
HOLDOUT_SIZE = 50
IDENTIFIER = re.compile(
    r"(?im:^\s*(?:provider|patient name|date of birth|dob|mrn|patient id|encounter id|"
    r"medical record number|patient phone|contact number|telephone|email)\s*:)"
    r"|\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"
    r"|\bDr\.\s+[A-Z][A-Za-z'-]+"
)
TRUTH_HEADER = re.compile(
    r"(?im)^\s*(?:ground truth|future truth|final answer|future test result)\s*:"
)


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def read_only_uri(path):
    return path.resolve().as_uri() + "?mode=ro&immutable=1"


def validate_splits(db):
    observed = dict(db.execute("SELECT DISTINCT patient_id, split FROM benchmark_ground_truth"))
    recorded = set(db.execute("SELECT DISTINCT patient_id, split FROM benchmark_ground_truth"))
    if len(observed) != len(recorded):
        raise ValueError("a patient is assigned to multiple official split labels")
    profile_patients = {row[0] for row in db.execute("SELECT patient_id FROM profiles.patients")}
    if profile_patients != set(observed):
        raise ValueError("profile patients do not match the release split membership")
    stats = {
        split: (patients, notes)
        for split, patients, notes in db.execute("""
            WITH membership AS (SELECT DISTINCT patient_id, split FROM benchmark_ground_truth)
            SELECT m.split, COUNT(DISTINCT m.patient_id), COUNT(*)
            FROM membership m JOIN longitudinal_encounters e USING(patient_id)
            GROUP BY m.split
        """)
    }
    if stats != EXPECTED_SPLITS:
        raise ValueError(f"official patient or note counts differ from the v1.3 release: {stats}")
    reused = db.execute("""
        SELECT COUNT(*) FROM (
            SELECT q.value FROM longitudinal_encounters e, json_each(e.source_question_ids) q
            GROUP BY q.value HAVING COUNT(DISTINCT e.patient_id) > 1
        )
    """).fetchone()[0]
    if reused:
        raise ValueError(f"{reused} source-question keys occur in multiple patient families")
    return stats


def encounters(db, split):
    if split not in {"train", "public"}:
        raise ValueError("notes may be loaded only from the official train or public split")
    rows = db.execute("""
        SELECT e.patient_id, e.encounter_id, e.encounter_date, e.encounter_type,
               e.attending_name, e.note_text, benchmark.note_text
        FROM profiles.encounters e
        JOIN longitudinal_encounters benchmark USING(encounter_id, patient_id)
        WHERE e.patient_id IN (
            SELECT DISTINCT patient_id FROM benchmark_ground_truth WHERE split=?
        )
        ORDER BY e.patient_id, e.encounter_order, e.encounter_id
    """, (split,)).fetchall()
    if len(rows) != EXPECTED_SPLITS[split][1]:
        raise ValueError(f"{split}: profile and benchmark note counts differ")
    if any(raw != benchmark_text for *_, raw, benchmark_text in rows):
        raise ValueError(f"{split}: profile and benchmark note text disagree")
    return rows


def cleaned_note(row):
    _, encounter_id, date, _, attending, text, _ = row
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"encounter {encounter_id}: missing note text")
    headers = {f"Date: {date}", f"Provider: {attending}, MD"}
    lines = text.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines[:12]) if line.strip() in headers]
    if len(matches) != 2 or {lines[i].strip() for i in matches} != headers:
        raise ValueError(f"encounter {encounter_id}: note header differs from its metadata")
    note = "".join(line for i, line in enumerate(lines) if i not in matches)
    if IDENTIFIER.search(note) or re.search(r"\b" + re.escape(attending) + r"\b", note, re.I):
        raise ValueError(f"encounter {encounter_id}: possible identifier remains in body")
    if TRUTH_HEADER.search(note):
        raise ValueError(f"encounter {encounter_id}: unexpected reference-label header")
    return note


def output_row(row, note, split):
    patient_id, encounter_id, _, encounter_type, *_ = row
    return {
        "case_id": "sh13-e-" + digest(f"{REVISION}/encounter/{encounter_id}")[:20],
        "source_type": "synthetic_hospital",
        "source_group": "sh13-p-" + digest(f"{REVISION}/patient/{patient_id}")[:20],
        "source_revision": REVISION,
        "source_url": RELEASE,
        "license": DATA_TERMS,
        "note": note,
        "note_sha256": digest(note),
        "upstream_split": split,
        "slice": encounter_type,
    }


def prior_index(paths):
    index = NoteIndex()
    evidence = []
    for path in paths:
        rows = read_rows(path)
        for row in rows:
            note = row.get("note")
            if note is None:
                note = next(message["content"] for message in row["messages"] if message["role"] == "user")
            index.add(note)
        evidence.append({"input": path.parent.name + "/" + path.name, "rows": len(rows), "sha256": file_hash(path)})
    return index, evidence


def public_selection(rows, index):
    patients = defaultdict(list)
    for row in rows:
        patients[row[0]].append(row)
    retained = []
    rejected = Counter()
    for patient in sorted(patients, key=lambda key: digest(f"sh13-public-50/patient/{key}")):
        for row in sorted(patients[patient], key=lambda item: digest(f"sh13-public-50/encounter/{item[1]}")):
            note = cleaned_note(row)
            duplicate = index.add(note)
            if duplicate:
                rejected[duplicate] += 1
                continue
            retained.append(output_row(row, note, "public"))
            break
        if len(retained) == HOLDOUT_SIZE:
            return retained, rejected
    raise ValueError(f"could select only {len(retained)} independent public patients")


def train_selection(rows, index):
    retained = []
    rejected = Counter()
    for row in rows:
        note = cleaned_note(row)
        duplicate = index.add(note)
        if duplicate:
            rejected[duplicate] += 1
            continue
        retained.append(output_row(row, note, "train"))
    return retained, rejected


def export(path, rows, rejected):
    content = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    path.write_bytes(content.encode("utf-8"))
    lengths = sorted(len(row["note"]) for row in rows)
    return {
        "file": path.name,
        "sha256": file_hash(path),
        "notes": len(rows),
        "distinct_patients": len({row["source_group"] for row in rows}),
        "encounter_types": dict(sorted(Counter(row["slice"] for row in rows).items())),
        "filtered": dict(rejected),
        "note_characters": {
            "minimum": lengths[0],
            "median": statistics.median(lengths),
            "p95": lengths[ceil(0.95 * len(lengths)) - 1],
            "maximum": lengths[-1],
            "total": sum(lengths),
        },
        "approximate_note_input_tokens_at_four_chars_per_token": sum(ceil(length / 4) for length in lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT,
                        help="study-run directory containing the prior archive")
    parser.add_argument("--upstream", type=Path, help="directory containing both pinned SQLite files")
    parser.add_argument("--out-dir", type=Path, help="destination for the rebuilt extracts")
    parser.add_argument("--avoid", type=Path, action="append",
                        help="override the prior comparison notes with a list of JSONL paths")
    args = parser.parse_args()
    root = args.scratch_root / "expanded-public-mix"
    upstream = args.upstream or root / "synthetic-hospital/upstream"
    output = args.out_dir or root / "rebuilt/synthetic-hospital"
    prior_paths = args.avoid if args.avoid is not None else [args.scratch_root / path for path in PRIOR_NOTES]
    benchmark = upstream / "benchmark_v1.3.db"
    profile = upstream / "patient_profiles.db"
    assets = {
        "benchmark_v1.3.db": (file_hash(benchmark), BENCHMARK_SHA256),
        "patient_profiles.db": (file_hash(profile), PROFILE_SHA256),
    }
    if any(actual != expected for actual, expected in assets.values()):
        parser.exit(1, "An official Synthetic Hospital asset failed the pinned SHA-256 check.\n")
    index, prior = prior_index(prior_paths)
    with closing(sqlite3.connect(read_only_uri(benchmark), uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS profiles", (read_only_uri(profile),))
        stats = validate_splits(db)
        train_source = encounters(db, "train")
        public_source = encounters(db, "public")
    public, public_removed = public_selection(public_source, index)
    train, train_removed = train_selection(train_source, index)
    if not train or {row["source_group"] for row in train} & {row["source_group"] for row in public}:
        raise ValueError("no training notes or overlapping patient families")

    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "source": "Synthetic Hospital v1.3",
        "source_revision": REVISION,
        "release": RELEASE,
        "citation": "Park, Chen, and Dettmers (2026), Synthetic Hospital, arXiv:2609.30027",
        "source_urls": {
            "paper": "https://arxiv.org/abs/2609.30027",
            "readme": f"{REPOSITORY}/blob/{REVISION}/README.md",
            "data_card": f"{REPOSITORY}/blob/{REVISION}/DATA_CARD.md",
            "citation": f"{REPOSITORY}/blob/{REVISION}/CITATION.cff",
            "distil_terms": "https://www.distillabs.ai/terms-and-conditions/",
        },
        "terms": {
            "code_license": "MIT",
            "data_license": DATA_TERMS,
            "author_permissions": "The published synthetic files are redistributable and the official train split is expressly released for training.",
            "intended_use": "Retrospective research. The authors exclude clinical decision-making use and request citation.",
            "upstream_sources": "The paper describes publicly available medical-education cases. The project documents Anki decks and PDFs as source formats and excludes the upstream raw materials and terminology tables from the release.",
            "hosted_processing": "The project uses the official train notes for research. Distil terms require rights to let the platform use, adapt and reproduce the notes and do not permit identifiable-person data without a DPA. The authors describe the released records as fully synthetic.",
        },
        "official_asset_sha256": {filename: actual for filename, (actual, _) in assets.items()},
        "official_split_counts": {
            name: {"patients": patients, "notes": notes} for name, (patients, notes) in stats.items()
        },
        "validation": {
            "shared_source_question_keys_across_patients": 0,
            "overlap_between_train_and_public_export_patients": 0,
            "note_text_equality": "Exact train and public note_text match between both official SQLite assets.",
            "text_changes": "Removed only the Date and named Provider header lines from each retained note. Clinical dates and timing in the body are preserved.",
            "private_data": "Private encounter text, future encounter content, benchmark answer fields, patient profiles, and graph/ontology rows are absent.",
            "grouping": "Pseudonymous source group is stable per official patient ID. Encounter keys are pseudonymous.",
            "public_selection": "Hash order over official public patients and encounters with one eligible note per patient.",
            "duplicates": "Normalized exact and word-trigram Jaccard threshold of 0.8 using the existing study NoteIndex.",
            "previous_pool_comparison": prior,
        },
        "outputs": {
            "train": export(output / "train.jsonl", train, train_removed),
            "public_holdout": export(output / "public-holdout-50.jsonl", public, public_removed),
        },
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(provenance["outputs"], indent=2))


if __name__ == "__main__":
    main()
