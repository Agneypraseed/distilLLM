"""Build the unpaid, fixed public note candidate and evaluation splits."""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path


STUDY = Path(__file__).resolve().parent
HERE = STUDY.parents[2] / ".trial-tools/study-run/qwen-scaling/public-mix-source"
sys.path.insert(0, str(STUDY))
from prepare import NoteIndex, note_key

holdout_spec = importlib.util.spec_from_file_location(
    "holdout_source_builder", STUDY / "scale-holdout/build_public_holdout.py"
)
holdout = importlib.util.module_from_spec(holdout_spec)
holdout_spec.loader.exec_module(holdout)

MTS_REVISION = "293e454917c562361409232f65e9d870a45af026"
TEST_QUOTA = 25
TRAIN_MTS_QUOTA = 420
TRAIN_SIMSUM_QUOTA = 780
MAX_SIMSUM_PER_PROFILE = 4
MIN_MTS_SECTION_WORDS = 5
MTS_LICENSE = f"https://github.com/microsoft/clinical_visit_note_summarization_corpus/blob/{MTS_REVISION}/LICENSE"
CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"
BASE = {
    "train": (
        HERE / "../datasets/10000/train.jsonl", 10000,
        "06ce0bc636e96885cae3a873f7cf1c79d588b3cfbf07eecd4086d5619bf583dd",
    ),
    "test": (
        HERE / "../datasets/evaluation/combined/test.jsonl", 400,
        "f82bcbb31e130eb61b757f714be66f0340eefe910b7fc0372b601ad4a7e7aec9",
    ),
    "development": (HERE / "../../development/test.jsonl", 80, None),
}
NAME_OR_CONTACT_FIELD = re.compile(
    r"(?im)^([ \t]*[-*]?[ \t]*(?:patient name|doctor name|physician name|contact name)"
    r"[ \t]*:[ \t]*)([^\n]+)$"
)
DEIDENTIFIED_NAME = re.compile(
    r"\b(?:Dr|Mr|Mrs|Miss|Ms)\.?[ \t]+([A-Z]\.?(?:[ \t]+[A-Z][a-z'’-]+){1,3})\b"
)
LONG_IDENTIFIER = re.compile(r"(?<!\w)\d{7,}(?!\w)")
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
US_PHONE = re.compile(r"(?<!\w)(?:\+1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ranked(values, key):
    return sorted(values, key=lambda value: digest(key(value).encode("utf-8")))


def trigram_set(words):
    return set(zip(words, words[1:], words[2:]))


def add_reference(index, note):
    collision = index.add(note)
    if collision == "near_duplicate":
        # Every locked reference remains a blocker, including near-duplicate references.
        # The regular NoteIndex only retains candidates compatible with earlier members.
        key = note_key(note)
        trigrams = trigram_set(key.split())
        position = len(index.sizes)
        index.exact.add(key)
        index.sizes.append(len(trigrams))
        for gram in trigrams:
            index.postings[gram].append(position)
    return collision


def conflict(index, note):
    key = note_key(note)
    if key in index.exact:
        return "exact_duplicate"
    grams = trigram_set(key.split())
    overlaps = Counter(position for gram in grams for position in index.postings.get(gram, ()))
    if any(9 * shared >= 4 * (index.sizes[position] + len(grams))
           for position, shared in overlaps.items()):
        return "near_duplicate"
    return None


def read_anchors():
    index = NoteIndex()
    devices = {}
    for label, (path, count, expected) in BASE.items():
        raw = path.read_bytes()
        sha = digest(raw)
        rows = holdout.jsonlines(path)
        if len(rows) != count or (expected and expected != sha):
            raise ValueError(f"Unexpected {label} row count or SHA-256")
        prior_collisions = Counter()
        for row in rows:
            note = next(item["content"] for item in row["messages"] if item["role"] == "user")
            match = add_reference(index, note)
            if match:
                prior_collisions[match] += 1
        devices[label] = {
            "path": str(path.resolve()),
            "rows": count,
            "sha256": sha,
            "prior_reference_overlap": dict(prior_collisions),
        }
    return index, devices


def redact_note(text):
    text = holdout.normalize(text)
    names = [match.group(1) for match in DEIDENTIFIED_NAME.finditer(text)]
    prefix_masked = NAME_OR_CONTACT_FIELD.sub(r"\1[NAME]", text)
    sanitized = holdout.redact_administration(prefix_masked, names)
    sanitized = US_PHONE.sub("[ID]", sanitized)
    if LONG_IDENTIFIER.search(sanitized) or EMAIL.search(sanitized):
        return None
    if holdout.POLARITY.findall(text) != holdout.POLARITY.findall(sanitized):
        return None
    if text.count("\n") != sanitized.count("\n"):
        return None
    return sanitized


def case_record(source_type, source_id, family, note, original, *, source_url, split,
                style, revision, partition, extra=None):
    result = {
        "case_id": f"{source_type}-{split}-{source_id}",
        "source_id": source_id,
        "source_type": source_type,
        "source_group": family,
        "source_url": source_url,
        "source_revision": revision,
        "upstream_split": split,
        "study_split": partition,
        "slice": style,
        "license": "CC-BY-4.0",
        "license_url": MTS_LICENSE if source_type == "mts_dialog" else CC_BY_URL,
        "source_note_sha256": digest(original.encode("utf-8")),
        "note_sha256": digest(note.encode("utf-8")),
        "note": note,
    }
    if extra:
        result.update(extra)
    return result


def mts_note_inputs():
    manifest = json.loads((HERE / "mts/source-manifest.json").read_bytes())
    if manifest["source_revision"] != MTS_REVISION:
        raise ValueError("MTS release changed")
    if digest((HERE / "mts/LICENSE").read_bytes()) != manifest["license_sha256"]:
        raise ValueError("MTS license artifact changed")
    source_rows = {}
    for split, metadata in manifest["splits"].items():
        path = HERE / "mts" / metadata["filename"]
        if digest(path.read_bytes()) != metadata["sha256"]:
            raise ValueError(f"MTS {split} differs from the pinned release")
        source_rows[split] = holdout.csv_rows(path)
    return source_rows, manifest


def mts_raw_note(row):
    return f"{row['section_header']}:\n{holdout.normalize(row['section_text'])}"


def eligible_mts(row, split, metadata, rejected):
    original = mts_raw_note(row)
    try:
        section = redact_note(row["section_text"])
    except ValueError:
        rejected["redaction_fidelity"] += 1
        return None
    if not section:
        rejected["residual_identifier"] += 1
        return None
    if len(note_key(section).split()) < MIN_MTS_SECTION_WORDS:
        rejected["short_section"] += 1
        return None
    source_id = row["ID"]
    group = f"mts_dialog-{split}-{source_id}"
    note = f"{row['section_header']}:\n{section}"
    return case_record(
        "mts_dialog", source_id, group, note, original,
        source_url=metadata["source_url"], split=split, style=row["section_header"],
        revision=MTS_REVISION, partition="train_candidate" if split == "train" else "test",
        extra={"section_header": row["section_header"]},
    )


def staggered(by_category):
    queues = {name: deque(values) for name, values in sorted(by_category.items()) if values}
    while queues:
        for name in list(queues):
            queue = queues[name]
            yield queue.popleft()
            if not queue:
                del queues[name]


def stable_mts_order(cases):
    by_header = defaultdict(list)
    for case in ranked(cases, lambda x: x["case_id"]):
        by_header[case["section_header"]].append(case)
    return staggered(by_header)


def read_simsum():
    path = HERE / "../holdout-source/SimSUM.csv"
    sha = digest(path.read_bytes())
    if sha != holdout.SOURCE_HASHES["SimSUM.csv"]:
        raise ValueError("SimSUM differs from the pinned release")
    rows = holdout.csv_rows(path, ";")
    if len(rows) != 10000 or len({row[""] for row in rows}) != 10000:
        raise ValueError("Unexpected SimSUM row count or index duplicates")
    return rows, sha


def simsum_profile(row):
    canonical = "|".join(row[field] for field in holdout.SIMSUM_FAMILY_FIELDS)
    return f"simsum-{digest(canonical.encode('utf-8'))[:20]}"


def simsum_reserved(rows):
    path = STUDY / "scale-holdout/public-cases.jsonl"
    candidates = holdout.jsonlines(path)
    original_rows = {row[""]: row for row in rows}
    reserved = []
    for case in candidates:
        if case["source_type"] != "simsum":
            continue
        original = original_rows[case["source_id"]]
        normalized = holdout.normalize(original["advanced_text"])
        if (
            case["source_group"] != simsum_profile(original)
            or case["note"] != holdout.redact_administration(normalized)
            or case["note_sha256"] != digest(case["note"].encode("utf-8"))
        ):
            raise ValueError(f"SimSUM reserve no longer matches pinned source for {case['case_id']}")
        reserved.append({
            **case,
            "study_split": "test",
            "license_url": CC_BY_URL,
            "source_note_sha256": digest(normalized.encode("utf-8")),
            "style": "compact",
        })
    if len(reserved) != 35 or len({case["source_group"] for case in reserved}) != 35:
        raise ValueError("Expected the original 35 reserved SimSUM profiles")
    return reserved, digest(path.read_bytes())


def simsum_case(row, style, rejected):
    raw_note = holdout.normalize(row["advanced_text" if style == "compact" else "text"])
    try:
        note = redact_note(raw_note)
    except ValueError:
        rejected["redaction_fidelity"] += 1
        return None
    if not note or len(note.split()) < 65 or not holdout.POLARITY.search(note):
        rejected["source_eligibility"] += 1
        return None
    return case_record(
        "simsum", row[""], simsum_profile(row), note, raw_note,
        source_url=f"{holdout.SIMSUM_URL}/blob/{holdout.SIMSUM_REVISION}/SimSUM.csv",
        split="all", style=style, revision=holdout.SIMSUM_REVISION, partition="train_candidate",
        extra={"style": style, "numeric_vital": bool(holdout.VITALS.search(note))},
    )


def select_simsum(rows, reserved, index, quarantined_mts, rejected):
    held_groups = {case["source_group"] for case in reserved}
    by_profile = defaultdict(list)
    for row in ranked(rows, lambda item: f"simsum-{item['']}"):
        family = simsum_profile(row)
        if family in held_groups:
            rejected["held_out_profile"] += 1
        else:
            by_profile[family].append(row)
    accepted = []
    profile_counts = Counter()
    style_counts = Counter()
    for row in staggered(by_profile):
        family = simsum_profile(row)
        if profile_counts[family] >= MAX_SIMSUM_PER_PROFILE:
            rejected["profile_cap"] += 1
            continue
        preference = sorted(("full", "compact"), key=lambda style: (style_counts[style], style))
        for style in preference:
            case = simsum_case(row, style, rejected)
            if case is None:
                continue
            if conflict(quarantined_mts, case["note"]):
                rejected["official_mts_overlap"] += 1
                continue
            duplicate = index.add(case["note"])
            if duplicate:
                rejected[duplicate] += 1
                continue
            profile_counts[family] += 1
            style_counts[style] += 1
            accepted.append(case)
            break
        if len(accepted) == TRAIN_SIMSUM_QUOTA:
            break
    return accepted


def save_rows(path, rows):
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    path.write_bytes(content)
    return {
        "rows": len(rows),
        "bytes": len(content),
        "sha256": digest(content),
        "by_source_type": dict(Counter(row["source_type"] for row in rows)),
        "by_source_split": dict(Counter(
            f"{row['source_type']}/{row['upstream_split']}" for row in rows
        )),
        "unique_source_groups": len({row["source_group"] for row in rows}),
    }


def build(output):
    index, anchors = read_anchors()
    mts_rows, mts_manifest = mts_note_inputs()
    simsum_rows, simsum_sha = read_simsum()
    reserved, reserve_pool_sha = simsum_reserved(simsum_rows)
    rejected = defaultdict(Counter)
    for case in reserved:
        if index.add(case["note"]):
            raise ValueError(f"Reserved SimSUM note overlaps the existing dataset: {case['case_id']}")

    quarantined_mts = NoteIndex()
    distinct_mts_sections = NoteIndex()
    mts_tests = []
    for split in ("test1", "test2"):
        candidates = []
        for row in mts_rows[split]:
            add_reference(quarantined_mts, mts_raw_note(row))
            add_reference(quarantined_mts, row["section_text"])
            case = eligible_mts(row, split, mts_manifest["splits"][split], rejected[f"mts_{split}"])
            if case:
                add_reference(quarantined_mts, case["note"])
                add_reference(quarantined_mts, case["note"].split("\n", 1)[1])
                candidates.append(case)
        accepted = []
        for case in stable_mts_order(candidates):
            section = case["note"].split("\n", 1)[1]
            duplicate = conflict(distinct_mts_sections, section) or index.add(case["note"])
            if duplicate:
                rejected[f"mts_{split}"][duplicate] += 1
                continue
            distinct_mts_sections.add(section)
            accepted.append(case)
            if len(accepted) == TEST_QUOTA:
                break
        if len(accepted) != TEST_QUOTA:
            raise ValueError(f"Only {len(accepted)} distinct MTS {split} sections qualify")
        mts_tests.extend(accepted)

    mts_candidates = []
    mts_stats = rejected["mts_train"]
    for row in mts_rows["train"]:
        original = mts_raw_note(row)
        if conflict(quarantined_mts, original) or conflict(quarantined_mts, row["section_text"]):
            mts_stats["official_test_overlap"] += 1
            continue
        case = eligible_mts(row, "train", mts_manifest["splits"]["train"], mts_stats)
        if case is not None and not (
            conflict(quarantined_mts, case["note"])
            or conflict(quarantined_mts, case["note"].split("\n", 1)[1])
        ):
            mts_candidates.append(case)
        elif case is not None:
            mts_stats["official_test_overlap"] += 1
    mts_train = []
    for case in stable_mts_order(mts_candidates):
        section = case["note"].split("\n", 1)[1]
        duplicate = conflict(distinct_mts_sections, section) or index.add(case["note"])
        if duplicate:
            mts_stats[duplicate] += 1
            continue
        distinct_mts_sections.add(section)
        mts_train.append(case)
        if len(mts_train) == TRAIN_MTS_QUOTA:
            break
    if len(mts_train) != TRAIN_MTS_QUOTA:
        raise ValueError(f"Only {len(mts_train)} distinct MTS training sections qualify")

    simsum_train = select_simsum(
        simsum_rows, reserved, index, quarantined_mts, rejected["simsum_train"]
    )
    test = reserved + mts_tests
    train = simsum_train + mts_train
    if {case["source_group"] for case in test} & {case["source_group"] for case in train}:
        raise ValueError("A case family crosses the new public train/test split")
    if len({case["case_id"] for case in train + test}) != len(train + test):
        raise ValueError("Duplicate case ID")

    output.mkdir(parents=True, exist_ok=True)
    profile_counts = Counter(case["source_group"] for case in simsum_train)
    metadata = {
        "anchors": anchors,
        "simsum_release_sha256": simsum_sha,
        "reserve_pool_sha256": reserve_pool_sha,
        "mts_release": mts_manifest,
        "deduplication": "NFKC word-token exact match and 0.8 Jaccard on word-trigram sets",
        "quarantined_mts_official_test_rows": 400,
        "minimum_mts_section_words": MIN_MTS_SECTION_WORDS,
        "max_simsum_per_training_profile": MAX_SIMSUM_PER_PROFILE,
        "simsum_train_profile_frequency": dict(sorted(Counter(profile_counts.values()).items())),
        "simsum_train_numeric_vital": sum(case["numeric_vital"] for case in simsum_train),
        "simsum_train_styles": dict(Counter(case["style"] for case in simsum_train)),
        "simsum_train_requested": TRAIN_SIMSUM_QUOTA,
        "simsum_train_shortfall": TRAIN_SIMSUM_QUOTA - len(simsum_train),
        "screening_rejections": {name: dict(stats) for name, stats in rejected.items()},
        "train_candidates": save_rows(output / "train-candidates.jsonl", train),
        "test_cases": save_rows(output / "test-cases.jsonl", test),
    }
    (output / "source-split.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({key: metadata[key] for key in (
        "train_candidates", "test_cases", "simsum_train_profile_frequency", "simsum_train_styles",
        "simsum_train_shortfall", "simsum_train_numeric_vital", "screening_rejections",
    )}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    build(args.output_dir)


if __name__ == "__main__":
    main()
