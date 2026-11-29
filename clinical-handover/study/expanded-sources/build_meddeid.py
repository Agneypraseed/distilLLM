"""Freeze de-identified MedDeID note inputs for the clinical-handover study."""

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH_ROOT = STUDY.parents[2] / ".trial-tools/study-run"
sys.path.insert(0, str(STUDY))
from build_public_mix import add_reference, conflict
from prepare import NoteIndex, note_key


REVISION = "ef7e791afe0485babbd15cfc8da4ede81c99577f"
SOURCE_REPO = "https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus"
SOURCE_URL = f"{SOURCE_REPO}/blob/{REVISION}/source/development.jsonl"
SOURCE_SHA = "ea77758db5f91dc992a23fc756e0d30958ba75750845fa78ec874bf96404fe45"
PINNED_CARD_SHA = "f37b4521d9cfbf9934d5ea633d52a3034be88679d33abc9f96eef88f38f1da10"
CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"
SOURCE_TYPES = frozenset({
    "clinic_note", "discharge_summary", "emergency_note",
    "referral_letter", "laboratory_report", "nursing_note",
})
LOCALES = ("en-GB", "en-US")
POLARITY = re.compile(
    r"\b(?:no|not|den(?:ied|ies)|negative|never|without|possible|uncertain|"
    r"previous(?:ly)?|former|unknown|pending|await(?:ing)?|recorded|current(?:ly)?|"
    r"held|withheld|reported|prescribed|discontinued|allerg(?:y|ies|ic))\b",
    re.IGNORECASE,
)
NUMERIC = re.compile(r"\d+(?:[.,]\d+)?")
CLINICAL_SIGNAL = re.compile(
    r"\b(?:assess(?:ment|ed)|symptom\w*|pain|medicati\w*|diagnos\w*|observati\w*|exam\w*|"
    r"specimen|treatment|result\w*|blood pressure|vitals?|history|present\w*|discharge\w*|"
    r"follow-up|plan|allerg\w*|referral|lab\w*)\b",
    re.IGNORECASE,
)
EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b")
ADMIN_NUMBER = re.compile(
    r"(?<!\w)(?:\d{7,}|\d{3}[ -]\d{2}[ -]\d{4}|\d{3}[ -]\d{3}[ -]\d{4}|"
    r"(?:\+44|0044|0\d{2})[ -]\d{3,4}[ -]\d{3,4})\b"
)
ADMIN_LINE = re.compile(
    r"(?im)^[ \t]*(?:DOB|date of birth|born|MRN|NHS (?:no\.?|number)|SSN|"
    r"patient (?:identifier|ID)|national(?: insurance)? (?:number|ID)|"
    r"contact (?:number|details)|email|telephone|mobile|home address)"
    r"[ \t]*[:=][ \t]*[^\n\[\s][^\n]*"
)
ID_FIELD = re.compile(
    r"(?i)\b(?:DOB|date of birth|NHS (?:no\.?|number)|SSN|"
    r"patient (?:identifier|ID)|MRN)\b[ \t:#=-]*"
    r"(?:[A-Z]{1,4}[- ]?)?\d[\d./-]{3,}\b"
)
ACTION = {
    "Name:Patient": "[PATIENT]",
    "Name:Caregiver": "[CAREGIVER]",
    "Name:Other": "[PERSON]",
    "ID:Patient": "[ID]",
    "ID:Caregiver": "[ID]",
    "Contactdetails": "[CONTACT]",
    "Address_Location:Patient": "[ADDRESS]",
    "Address_Location:Caregiver": "[ADDRESS]",
    "Address_Location:Other": "[ADDRESS]",
    "Organization:Healthcare": "[HEALTHCARE FACILITY]",
    "Organization:Other": "[ORGANIZATION]",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def identity_tuple(person):
    return tuple(note_key(str(person.get(name) or "")) for name in (
        "given_name", "family_name", "birth_date"
    ))


def replacement(span):
    label = span["label"]
    if label in ACTION:
        return ACTION[label]
    if label == "Age_Birthdate":
        slot = span["source_slot"]
        if slot == "patient.birth_date":
            return "[BIRTH DATE]"
        if slot.startswith("patient.age_"):
            return None
        raise ValueError(f"Unknown age-or-birth-date source slot: {slot}")
    if label in {"Date", "Profession"}:
        return None
    raise ValueError(f"Unknown source span type: {label}")


def redact_document(row, span_stats):
    original = row["text"]
    index = 0
    pieces = []
    clinical_evidence = []
    spans = sorted(row["spans"], key=lambda span: (span["begin"], span["end"]))
    for span in spans:
        start, end = span["begin"], span["end"]
        if (
            not isinstance(start, int) or not isinstance(end, int)
            or index > start or not start < end <= len(original)
            or original[start:end] != span["text"]
            or "\n" in span["text"] or "\r" in span["text"]
        ):
            raise ValueError(f"Bad or overlapping annotation offsets in {row['document_id']}")
        clinical_evidence.append(original[index:start])
        pieces.append(original[index:start])
        placeholder = replacement(span)
        if placeholder is not None:
            pieces.append(placeholder)
            clinical_evidence.append(" ")
            span_stats[f"masked/{span['label']}"] += 1
        else:
            pieces.append(span["text"])
            clinical_evidence.append(span["text"])
            span_stats[f"retained/{span['label']}"] += 1
        index = end
    pieces.append(original[index:])
    clinical_evidence.append(original[index:])
    note = normalize("".join(pieces))
    evidence = normalize("".join(clinical_evidence))
    if (
        NUMERIC.findall(note) != NUMERIC.findall(evidence)
        or POLARITY.findall(note) != POLARITY.findall(evidence)
        or note.count("\n") != normalize(original).count("\n")
    ):
        raise ValueError(f"Redaction changed clinical evidence or line breaks in {row['document_id']}")
    return note


def residual_reason(note, metadata):
    if EMAIL.search(note):
        return "residual_email"
    if ADMIN_NUMBER.search(note) or ID_FIELD.search(note):
        return "residual_identifier"
    if ADMIN_LINE.search(note):
        return "residual_administrative_value"
    normalized = note_key(note)
    for person in [metadata["patient"], *metadata.get("caregivers", [])]:
        first_name, last_name, _ = identity_tuple(person)
        for alias in (f"{first_name} {last_name}", f"{last_name} {first_name}"):
            if first_name and last_name and f" {alias} " in f" {normalized} ":
                return "residual_person_name"
    return None


def load_references(scratch_root, reserve_cases):
    index = NoteIndex()
    anchors = {}
    paths = {
        "existing_train_10000": scratch_root / "qwen-scaling/datasets/10000/train.jsonl",
        "existing_test_400": scratch_root / "qwen-scaling/datasets/evaluation/combined/test.jsonl",
        "existing_development": scratch_root / "development/test.jsonl",
        "public_mix_candidates": scratch_root / "qwen-scaling/public-mix-source/train-candidates.jsonl",
        "public_mix_holdout": scratch_root / "qwen-scaling/public-mix-source/test-cases.jsonl",
        "public_scale_reserves": reserve_cases,
    }
    expected = {
        "existing_train_10000": (10000, "06ce0bc636e96885cae3a873f7cf1c79d588b3cfbf07eecd4086d5619bf583dd"),
        "existing_test_400": (400, "f82bcbb31e130eb61b757f714be66f0340eefe910b7fc0372b601ad4a7e7aec9"),
        "existing_development": (80, "ac415319431827f9ad740d137f214787cbfbbb09999f1ce2624f928f4abfba3e"),
        "public_mix_candidates": (1200, "c774270c73d602565b1bd345422105e846ebc8737b927a9f9661b6d461fc90d4"),
        "public_mix_holdout": (85, "40f181937df08d11def959a4078774e66650cc87675dacd8f3a2a207a686d93a"),
        "public_scale_reserves": (142, "73490442191eb96f1747f696261645e8e0a39923a62af1054a98c174c7b3dbc7"),
    }
    for source, path in paths.items():
        contents = path.read_bytes()
        rows = [json.loads(line) for line in contents.splitlines()]
        fingerprint = (len(rows), sha(contents))
        if fingerprint != expected[source]:
            raise ValueError(f"{path}: reference {source} differs from the pinned count or SHA-256")
        for row in rows:
            note = row.get("note") or next(
                message["content"] for message in row["messages"] if message["role"] == "user"
            )
            add_reference(index, note)
        anchors[source] = {"rows": fingerprint[0], "sha256": fingerprint[1]}
    return index, anchors


def release_file(source, name):
    original = source / name
    return original if original.is_file() else source / Path(name).name


def check_downloads(source):
    declared = {
        file: checksum for line in (source / "CHECKSUMS.sha256").read_text().splitlines()
        for checksum, file in [line.split(maxsplit=1)]
    }
    for authority in ("source/development.jsonl", "provenance/source-manifest.json", "LICENSE"):
        filename = release_file(source, authority)
        checksum = sha(filename.read_bytes())
        if checksum != declared[authority]:
            raise ValueError(f"{filename} does not match its published hash")
        if authority == "source/development.jsonl" and checksum != SOURCE_SHA:
            raise ValueError("The authoritative source hash differs from the release pin")
    manifest = json.loads(release_file(source, "provenance/source-manifest.json").read_bytes())
    if manifest["development_documents"] != 6700 or manifest["benchmark_documents"] != 300:
        raise ValueError("Unexpected MedDeID source partition")
    revision_file = source / "revision.txt"
    if revision_file.is_file() and revision_file.read_text().strip() != REVISION:
        raise ValueError("Unexpected MedDeID source revision")
    if sha((source / "README.md").read_bytes()) != PINNED_CARD_SHA:
        raise ValueError("Dataset card does not match the pinned Hub revision")
    return {
        "pinned_sha256": PINNED_CARD_SHA,
        "checksum_file_declared_sha256": declared["README.md"],
    }


def ranked(rows):
    return sorted(rows, key=lambda row: sha(row["case_id"].encode("utf-8")))


def candidates(source, anchor_index, span_stats, rejected):
    raw = release_file(source, "source/development.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 6700 or len({row["document_id"] for row in rows}) != 6700:
        raise ValueError("Unexpected number of distinct source documents")
    case_families = set()
    identities = set()
    for row in rows:
        metadata = row["metadata"]
        source_case = metadata["source_case_id"]
        identity = identity_tuple(metadata["patient"])
        if source_case in case_families or not all(identity) or identity in identities:
            raise ValueError("Source family or synthetic patient identity is ambiguous")
        case_families.add(source_case)
        identities.add(identity)
        if (
            not re.fullmatch(r"en-(?:gb|us)-case-\d+", source_case)
            or metadata["lang"] not in LOCALES
            or metadata["document_type"] not in SOURCE_TYPES
            or metadata["synthetic"] is not True
            or metadata["production"]["independently_authored"] is not True
            or metadata["production"]["copied_source_text"] is not False
        ):
            raise ValueError(f"Invalid synthetic source provenance for {row['document_id']}")
        note = redact_document(row, span_stats)
        residual = residual_reason(note, metadata)
        if residual:
            rejected[residual] += 1
            continue
        if len(note.split()) < 80 or len(CLINICAL_SIGNAL.findall(note)) < 3:
            rejected["insufficient_clinical_content"] += 1
            continue
        duplicate = conflict(anchor_index, note)
        if duplicate:
            rejected[f"anchor_{duplicate}"] += 1
            continue
        yield {
            "case_id": f"meddeid-{row['document_id']}",
            "source_id": row["document_id"],
            "source_type": "meddeid",
            "source_group": f"meddeid-{source_case}",
            "source_revision": REVISION,
            "source_url": SOURCE_URL,
            "license": "CC-BY-4.0",
            "license_url": CC_BY_URL,
            "upstream_split": "development",
            "slice": metadata["document_type"],
            "locale": metadata["lang"],
            "style": metadata["style_profile"]["name"],
            "note_sha256": sha(note.encode("utf-8")),
            "source_note_sha256": sha(row["text"].encode("utf-8")),
            "note": note,
        }


def freeze_reserve(rows, index):
    categories = defaultdict(list)
    for row in ranked(rows):
        categories[row["locale"], row["slice"]].append(row)
    held_out = []
    for locale in LOCALES:
        extra = "emergency_note" if locale == "en-GB" else "nursing_note"
        for kind in sorted(SOURCE_TYPES):
            quota = 5 if kind == extra else 4
            accepted = 0
            for row in categories[locale, kind]:
                if not index.add(row["note"]):
                    held_out.append({**row, "study_split": "evaluation"})
                    accepted += 1
                if accepted == quota:
                    break
            if accepted != quota:
                raise ValueError(f"Not enough independent evaluation notes in {locale}/{kind}")
    if len(held_out) != 50 or len({row["source_group"] for row in held_out}) != 50:
        raise ValueError("The evaluation split needs 50 families")
    return held_out


def save(path, rows):
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    path.write_bytes(raw)
    lengths = sorted(len(row["note"].split()) for row in rows)
    return {
        "rows": len(rows),
        "source_families": len({row["source_group"] for row in rows}),
        "sha256": sha(raw),
        "bytes": len(raw),
        "by_document_type": dict(sorted(Counter(row["slice"] for row in rows).items())),
        "by_locale": dict(sorted(Counter(row["locale"] for row in rows).items())),
        "words": {
            "min": lengths[0],
            "p10": lengths[len(rows) // 10],
            "median": statistics.median(lengths),
            "p90": lengths[len(rows) * 9 // 10],
            "max": lengths[-1],
        },
        "words_by_type_median": {
            kind: statistics.median(len(row["note"].split()) for row in rows if row["slice"] == kind)
            for kind in sorted(SOURCE_TYPES)
            if any(row["slice"] == kind for row in rows)
        },
        "utf8_note_bytes": sum(len(row["note"].encode("utf-8")) for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT,
                        help="study-run directory containing the prior archive")
    parser.add_argument("--source-dir", type=Path, help="pinned MedDeID release directory")
    parser.add_argument("--output-dir", type=Path, help="destination for the rebuilt extracts")
    parser.add_argument("--reserve-cases", type=Path, default=STUDY / "scale-holdout/public-cases.jsonl",
                        help="the 142-row public scale reserve archive")
    args = parser.parse_args()
    root = args.scratch_root / "expanded-public-mix"
    source = args.source_dir or root / "meddeid"
    output = args.output_dir or root / "rebuilt/meddeid"
    card_digests = check_downloads(source)
    anchors, anchor_sources = load_references(args.scratch_root, args.reserve_cases)
    span_stats = Counter()
    rejected = Counter()
    rows = list(candidates(source, anchors, span_stats, rejected))
    evaluation = freeze_reserve(rows, anchors)
    reserved_families = {row["source_group"] for row in evaluation}
    training = []
    for row in ranked(rows):
        if row["source_group"] in reserved_families:
            continue
        duplicate = anchors.add(row["note"])
        if duplicate:
            rejected[f"candidate_{duplicate}"] += 1
            continue
        training.append({**row, "study_split": "train_candidate"})

    output.mkdir(parents=True, exist_ok=True)
    result = {
        "source_revision": REVISION,
        "source_url": SOURCE_URL,
        "source_sha256": SOURCE_SHA,
        "source_card_digests": card_digests,
        "source_counts": {"published_development": 6700, "publisher_benchmark_untouched": 300},
        "license": "CC-BY-4.0",
        "license_url": CC_BY_URL,
        "deduplication": "NFKC/casefold word normalization and >=0.8 word-trigram Jaccard",
        "reference_exclusions": anchor_sources,
        "verified_annotation_spans": sum(span_stats.values()),
        "redacted_span_counts_over_source": dict(sorted(span_stats.items())),
        "local_exclusions": dict(sorted(rejected.items())),
        "training": save(output / "train-candidates.jsonl", training),
        "evaluation": save(output / "evaluation-cases.jsonl", evaluation),
    }
    (output / "qa-manifest.json").write_bytes(
        (json.dumps(result, sort_keys=True, indent=2) + "\n").encode("utf-8")
    )
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
