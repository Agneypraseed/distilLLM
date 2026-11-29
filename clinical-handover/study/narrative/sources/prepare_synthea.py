"""Select patient-disjoint source notes from MITRE Synthea encounter text."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata


REVISION = "995cf2fd33e67918d4e33110d9f68ad248002221"
ARTIFACT_SHA256 = "8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445"
SOURCE = "https://github.com/synthetichealth/synthea/releases/tag/v3.3.0"
TERMS = f"https://github.com/synthetichealth/synthea/blob/{REVISION}/LICENSE"
PATIENT_FILE = re.compile(r"(?P<family>[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})(?P<index>[1-9][0-9]*)\.txt")
ENCOUNTER_LINE = re.compile(r"(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2}) : (?P<visit>.+)")
SEP_LINE = re.compile(r"[-=]{5,}")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
FORM_FIELDS = re.compile(r"(?im)^(?:provider address|birth date|marital status|provider|patient name):")
GROUP_SALT = "grounded-handover-synthea-v1"
ENCOUNTER_SECTIONS = {
    "MEDICATIONS:", "CONDITIONS:", "CARE PLANS:", "REPORTS:", "OBSERVATIONS:",
    "PROCEDURES:", "IMMUNIZATIONS:", "IMAGING STUDIES:",
}
CONTINUING_SECTIONS = {"CONDITIONS:", "MEDICATIONS:", "CAREPLANS:"}


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def blocks(lines, headings):
    output = {}
    active = None
    for raw in lines:
        text = " ".join(raw.split())
        if not text or SEP_LINE.fullmatch(text):
            continue
        if text in headings:
            if text in output:
                raise ValueError("repeated heading")
            active = text
            output[active] = []
        elif active is None:
            raise ValueError("unlabelled clinical line")
        else:
            output[active].append(text)
    return {heading: items for heading, items in output.items() if items}


def encounter_at(source):
    lines = source.splitlines()
    begin = lines.index("ENCOUNTER")
    history = lines.index("CONTINUING", begin + 3)
    start = ENCOUNTER_LINE.fullmatch(lines[begin + 1].strip())
    kind = lines[begin + 2].removeprefix("Type: ").strip()
    if not start or not re.fullmatch(r"[a-z][a-z_ -]*", kind) or not lines[begin + 2].startswith("Type: "):
        raise ValueError("unexpected encounter header")
    visit = start["visit"]
    if visit.startswith("Encounter at "):
        # The provider's name is outside the case evidence. Preserve any printed reason.
        _, separator, reason = visit.partition(" : Encounter for ")
        visit = "Encounter for " + reason if separator else ""
    header = f"Encounter date: {start['date']}\nType: {kind}"
    if visit:
        header += f"\n{visit}"
    current = blocks(lines[begin + 3:history], ENCOUNTER_SECTIONS)
    continuing = blocks(lines[history + 1:], CONTINUING_SECTIONS)
    finding_count = sum(len(items) for items in current.values())
    if len(current) < 2 or finding_count < 3:
        raise ValueError("sparse encounter evidence")
    sections = [header]
    for label, content in (("ENCOUNTER", current), ("CONTINUING", continuing)):
        if content:
            sections.append("\n".join([label, *(line for h, items in content.items() for line in (h, *items))]))
    note = "\n\n".join(sections)
    if len(note) > 3000:
        raise ValueError("long encounter")
    patient_name = lines[0].strip()
    if (patient_name and patient_name.casefold() in note.casefold()) or FORM_FIELDS.search(note):
        raise ValueError("identifying header retained")
    return note, kind, len(current), finding_count


def normalized(note):
    return " ".join(unicodedata.normalize("NFKC", note).casefold().split())


def candidates(source, *, paths=None):
    rows, excluded = [], Counter()
    input_hash = sha256()
    families = set()
    for path in sorted(source.glob("*.txt") if paths is None else paths):
        raw = path.read_bytes()
        input_hash.update(path.name.encode("ascii") + b"\0" + sha256(raw).digest())
        identity = PATIENT_FILE.fullmatch(path.name)
        if not identity:
            excluded["unrecognized encounter filename"] += 1
            continue
        family = digest(f"{GROUP_SALT}:{identity['family']}")
        families.add(family)
        try:
            note, kind, section_count, finding_count = encounter_at(raw.decode("utf-8"))
        except (ValueError, IndexError) as error:
            reason = str(error) if str(error) in {
                "repeated heading", "unlabelled clinical line", "unexpected encounter header",
                "sparse encounter evidence", "long encounter", "identifying header retained",
            } else "unrecognized native text"
            excluded[reason] += 1
            continue
        case = digest(f"{GROUP_SALT}:{identity['family']}:{identity['index']}")
        role = "holdout" if int(family[:8], 16) % 100 < 28 else "training"
        row = {
            "case_id": f"synthea-us33-{case[:24]}",
            "source_native_id": f"synthea-export-{case[:24]}",
            "source_group": f"synthea-us33-{family[:24]}",
            "note": note,
            "note_sha256": digest(note),
            "source_type": "synthea_native",
            "source_revision": REVISION,
            "source_url": SOURCE,
            "license": "Apache-2.0",
            "license_url": TERMS,
            "locale": "en-US",
            "upstream_split": "synthetic_export_no_upstream_split",
            "split_role": role,
            "slice": f"synthea_{kind.replace(' ', '_')}",
        }
        template = digest(NUMBER.sub("#", DATE.sub("[date]", normalized(note))))
        score = (-section_count, -min(finding_count, 18), case)
        rows.append((row, template, score))
    return rows, excluded, len(families), input_hash.hexdigest()


def select(rows, role, limit, family_cap, template_cap, forbidden=()):
    by_slice = defaultdict(deque)
    for row, template, score in sorted(rows, key=lambda entry: entry[2]):
        if row["split_role"] == role:
            by_slice[row["slice"]].append((row, template))
    family_counts, template_counts = Counter(), Counter()
    selected, seen = [], set()
    decks = [by_slice[key] for key in sorted(by_slice)]
    while decks and len(selected) < limit:
        for deck in decks:
            while deck:
                row, template = deck.popleft()
                group, fingerprint = row["source_group"], digest(normalized(row["note"]))
                if (family_counts[group] >= family_cap or template_counts[template] >= template_cap
                        or template in forbidden or fingerprint in seen):
                    continue
                selected.append(row)
                seen.add(fingerprint)
                family_counts[group] += 1
                template_counts[template] += 1
                break
            if len(selected) == limit:
                break
        decks = [deck for deck in decks if deck]
    return selected, set(template_counts)


def write_rows(path, rows):
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    path.write_bytes(data.encode("utf-8"))
    return {
        "rows": len(rows),
        "families": len({row["source_group"] for row in rows}),
        "sha256": digest(data),
        "slices": dict(sorted(Counter(row["slice"] for row in rows).items())),
        "characters": [min(len(row["note"]) for row in rows), max(len(row["note"]) for row in rows)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounters", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=600)
    parser.add_argument("--holdout", type=int, default=75)
    args = parser.parse_args()
    if min(args.train, args.holdout) < 1:
        parser.error("both selection targets must be positive")
    rows, excluded, families, input_sha = candidates(args.encounters)
    holdout, reserved = select(rows, "holdout", args.holdout, family_cap=1, template_cap=1)
    train, _ = select(rows, "training", args.train, family_cap=3, template_cap=3, forbidden=reserved)
    if not train or not holdout:
        raise ValueError("Both candidate splits must contain source notes")
    assert not {row["source_group"] for row in train}.intersection(row["source_group"] for row in holdout)
    assert not {row["note_sha256"] for row in train}.intersection(row["note_sha256"] for row in holdout)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "origin": "MITRE Synthea native TextExporter per-encounter output, synthetic",
        "source_revision": REVISION,
        "artifact_sha256": ARTIFACT_SHA256,
        "input_sha256": input_sha,
        "raw_files": len(rows) + sum(excluded.values()),
        "raw_patient_families": families,
        "eligible": len(rows),
        "excluded": dict(sorted(excluded.items())),
        "roles_before_selection": dict(sorted(Counter(row["split_role"] for row, _, _ in rows).items())),
        "training": write_rows(args.out / "synthea-train.jsonl", train),
        "holdout": write_rows(args.out / "synthea-holdout.jsonl", holdout),
    }
    (args.out / "synthea-selection.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
