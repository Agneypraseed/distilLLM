"""Verify joins and flag source-fidelity issues in Distil handover datasets."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

from prepare import NoteIndex, note_key, read_rows, unpack, write_json, write_rows


NUMBER = re.compile(r"(?<![\w.])(?:[xX×]\s*)?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\d)")
CARDINALS = {
    word: Decimal(i) for i, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
CARDINALS.update({"a": Decimal(1), "an": Decimal(1)})
SPELLED_QUANTITY = re.compile(
    r"\b(" + "|".join(CARDINALS) + r")(?:\s+|-(?!time\b))(?=(?:years?|months?|weeks?|days?|hours?|minutes?|"
    r"tablets?|capsules?|doses?|puffs?|times?|liters?|milligrams?|milliliters?)\b)", re.I,
)
MEDICATION_FREQUENCY = re.compile(r"(?<!\w)q(\d+)h\b", re.I)
OBSTETRIC_COUNT = re.compile(r"\b[GP](\d+)\b")
IDENTIFIER = re.compile(
    r"(?im:^\s*(?:patient name|dob|date of birth|mrn|patient id|medical record number|"
    r"contact number|telephone|phone|e-?mail|address)\s*:\s*(?P<label_value>[^\n]+))"
    r"|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"
    r"|(?<!\d)(?:\(\d{3}\)|\d{3})[-. ]\d{3}[-. ]\d{4}\b"
    r"|\b(?:Mr|Mrs|Ms|Dr)\.\s+[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+)?\b"
    r"|\b(?:MRN|[Pp]atient ID|[Ee]ncounter ID)\s*(?:[:#=]\s*)?[A-Z]*\d[\w-]*\b"
)
PLACEHOLDER = re.compile(r"(?i)^(?:\[.+?\]|<.+?>|\*+|x+|redacted|withheld|unknown|omitted|not recorded)$")
MISSING = re.compile(
    r"\b(?:pending|unavailable|awaiting|deferred|not\s+(?:yet\s+)?"
    r"(?:recorded|done|measured|obtained|available|taken|documented|specified|provided|listed)"
    r"|no result|results? (?:still )?to follow"
    r"|no\b[^.!?\n;]{0,45}\b(?:available|provided|recorded))\b", re.I,
)
QUALITATIVE = re.compile(r"\b(?:elevated|low|high|normal|decreased|increased|abnormal|above target|below target|usual range)\b", re.I)
UNCERTAIN = re.compile(r"\b(?:possible|suspected|provisional|may be|might be|rule out|consider)\b", re.I)
NONCURRENT = re.compile(r"\b(?:previously|formerly|historical|used to|stopped|held|discontinued|off of|no longer|not currently|not taking|never started)\b", re.I)
NONCURRENT_EXCEPTION = re.compile(
    r"\b(?:unless stopped(?: earlier)?|as previously (?:prescribed|advised|directed)|no other regular medicines were stopped)\b",
    re.I,
)
SINGLE_ADMIN = re.compile(r"\b(?:one-time|single (?:dose|administration))\b", re.I)
FAMILY = re.compile(r"\b(?:father|mother|sister|brother|grandmother|grandfather|uncle|aunt|daughter|son)\b", re.I)
NEGATED = re.compile(r"\b(?:denies|denied|no|negative for|without)\s+(?:(?:any|reported|associated)\s+)?$", re.I)
PROCEDURE = re.compile(r"\b(?:excision|reconstruction|surgery|operation|biopsy|bronchoscopy|endoscopy|angiography|drainage|resection|repair|implantation|catheterization)\b", re.I)
PLANNED = re.compile(r"\b(?:planned|scheduled|plan to|recommend(?:ed)?|decision was made to|consider(?:ing)?|will undergo|going to)\b", re.I)
COMPLETED = re.compile(r"\b(?:underwent|completed|performed|status post|history of|prior)\b", re.I)
VITALS = {
    "blood pressure": (r"BP|blood pressure", r"(\d{2,3}\s*/\s*\d{2,3})"),
    "pulse": (r"HR|pulse|heart rate", r"(\d{2,3})\b"),
    "oxygen saturation": (r"SpO2|O2 sat(?:uration)?|oxygen saturation", r"(\d{2,3})\s*%"),
    "respiratory rate": (r"RR|resp(?:iratory)? rate|respirations", r"(\d{1,2})\b"),
}
WORD_WINDOW = 12


def file_fingerprint(path):
    return {"file": f"{path.parent.name}/{path.name}", "sha256": sha256(path.read_bytes()).hexdigest()}


def role_text(row, role):
    messages = row.get("messages")
    if not isinstance(messages, list):
        return ""
    contents = [
        entry.get("content") for entry in messages
        if isinstance(entry, dict) and entry.get("role") == role
    ]
    return contents[0] if len(contents) == 1 and isinstance(contents[0], str) else ""


def note_text(row):
    return row["note"] if isinstance(row.get("note"), str) else role_text(row, "user")


def label_text(row):
    return role_text(row, "assistant")


def identities(value):
    return [
        match for match in IDENTIFIER.finditer(value)
        if not PLACEHOLDER.fullmatch((match["label_value"] or match.group()).strip())
    ]


def scrub(value):
    for match in reversed(identities(value)):
        value = value[:match.start()] + "[IDENTIFIER REMOVED]" + value[match.end():]
    return value


def numbers(value):
    return (
        {Decimal(match.replace(",", "")) for match in NUMBER.findall(value)}
        | {CARDINALS[word.casefold()] for word in SPELLED_QUANTITY.findall(value)}
        | {Decimal(match) for match in MEDICATION_FREQUENCY.findall(value)}
        | {Decimal(match) for match in OBSTETRIC_COUNT.findall(value)}
    )


def snippets(note, phrase):
    terms = re.findall(r"[\w-]+", phrase)
    if not terms:
        return []
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(term) for term in terms) + r"(?!\w)"
    excerpts = []
    for match in re.finditer(pattern, note, re.I):
        before = re.split(r"[;!?\n]|\.\s", note[max(0, match.start() - 55):match.start()])[-1]
        after = re.split(r"[;!?\n]|\.\s", note[match.end():match.end() + 55])[0]
        excerpts.append((before, before + match.group() + after))
    return excerpts


def add_flag(flags, kind, section=None, detail=None):
    flags.append({
        "code": kind,
        **({"section": section} if section else {}),
        **({"detail": scrub(detail)[:140]} if detail else {}),
    })


def fidelity_flags(note, report):
    flags = []
    source_numbers = numbers(note)
    for section, facts in report.items():
        values = [" ".join(item.values()) if isinstance(item, dict) else item for item in facts]
        for value in values:
            missing = numbers(value) - source_numbers
            if missing:
                add_flag(flags, "number_not_found_in_source", section, value)

    for observation in report["observations"]:
        name, value = observation["name"], observation["value"]
        mentions = snippets(note, name)
        if MISSING.search(value):
            kind = "qualitative_observation_with_unavailable_detail" if QUALITATIVE.search(value) else "unavailable_value_in_observations"
            add_flag(flags, kind, "observations", f"{name}: {value}")
        elif numbers(value) and mentions and all(
            MISSING.search(excerpt) and not (numbers(value) <= numbers(excerpt))
            for _, excerpt in mentions
        ):
            add_flag(flags, "pending_or_missing_observation_given_value", "observations", f"{name}: {value}")

    for kind, (alias, quantity) in VITALS.items():
        term = rf"\b(?:{alias})\b"
        direct = re.findall(term + r"\s*[:=]?\s*" + quantity, note, re.I)
        observed = [
            re.sub(r"\s+", "", item["value"])
            for item in report["observations"] if re.search(term, item["name"], re.I)
        ]
        expected = [r"(?<![\d.])" + re.escape(re.sub(r"\s+", "", value)) + r"(?![\d.])" for value in direct]
        if any(not any(re.search(pattern, output) for output in observed) for pattern in expected):
            add_flag(flags, "explicit_vital_value_not_found_in_observations", "observations", kind)

    for medication in report["medications"]:
        mentions = snippets(note, medication["name"])
        if medication["status"] != "current":
            continue
        if SINGLE_ADMIN.search(medication["details"]):
            add_flag(flags, "possible_one_time_administration_as_current", "medications", medication["name"])
        elif mentions and all(
            NONCURRENT.search(NONCURRENT_EXCEPTION.sub("", text)) for _, text in mentions
        ):
            add_flag(flags, "possible_incorrect_current_medication_status", "medications", medication["name"])
    for symptom in report["symptoms"]:
        mentions = snippets(note, symptom["finding"])
        if symptom["status"] == "present" and mentions and all(NEGATED.search(before) for before, _ in mentions):
            add_flag(flags, "possible_denial_marked_present", "symptoms", symptom["finding"])
    for history in report["history"]:
        finding = history["finding"]
        if UNCERTAIN.match(finding):
            add_flag(flags, "uncertainty_in_history", "history", finding)
        mentions = snippets(note, finding)
        if history["subject"].casefold() == "patient" and mentions and all(FAMILY.search(text) for _, text in mentions):
            add_flag(flags, "possible_family_history_given_to_patient", "history", finding)
        procedure = PROCEDURE.search(finding)
        if procedure and not PLANNED.search(finding):
            procedure_context = snippets(note, procedure.group())
            if procedure_context and all(PLANNED.search(text) and not COMPLETED.search(text) for _, text in procedure_context):
                add_flag(flags, "possible_planned_procedure_in_history", "history", finding)
    for allergy in report["allergies"]:
        mentions = snippets(note, allergy["allergen"])
        if allergy["status"] == "documented" and mentions and all(UNCERTAIN.search(text) for _, text in mentions):
            add_flag(flags, "possible_unconfirmed_allergy_marked_documented", "allergies", allergy["allergen"])
    if report["missing_information"] and not MISSING.search(note):
        add_flag(flags, "missing_information_without_explicit_source_cue", "missing_information")
    return flags


def windows(note):
    words = note_key(note).split()
    return set(zip(*(words[i:] for i in range(WORD_WINDOW))))


def copy_index(seeds):
    by_window = defaultdict(list)
    sizes = []
    for seed in seeds:
        keys = windows(note_text(seed))
        for key in keys:
            by_window[key].append(len(sizes))
        sizes.append(len(keys))
    return by_window, sizes


def seed_reuse(note, indexed):
    postings, sizes = indexed
    candidate = windows(note)
    overlaps = Counter(i for phrase in candidate for i in postings.get(phrase, ()))
    return any(shared >= 6 and 5 * shared >= 3 * min(sizes[i], len(candidate)) for i, shared in overlaps.items())


def signature(row):
    try:
        note, report = unpack(row)
    except (AttributeError, KeyError, ValueError, TypeError):
        return note_text(row), label_text(row)
    return note, report


def inspect_row(row, number, stage):
    note = note_text(row)
    prediction = label_text(row)
    flags = []
    if identities(note):
        add_flag(flags, "identifier_pattern_in_source_note")
    if any(match.group().casefold() not in note.casefold() for match in identities(prediction)):
        add_flag(flags, "identifier_pattern_added_in_label")
    try:
        _, report = unpack(row)
    except (AttributeError, KeyError, ValueError, TypeError):
        report = None
        add_flag(flags, "invalid_seven_section_schema")
    if report is not None:
        flags.extend(fidelity_flags(note, report))
    identifier = sha256(f"{stage}\0{number}\0{note}".encode()).hexdigest()[:16]
    return {
        "audit_id": identifier,
        "export_row": number,
        "valid_schema": report is not None,
        "flags": flags,
        "source_note": scrub(note),
        "candidate_label": scrub(prediction),
    }


def labels(rows, cases, stage):
    source_notes = [note_text(case) for case in cases]
    if any(not note for note in source_notes) or len(set(source_notes)) != len(source_notes):
        raise ValueError("source case notes are missing or have ambiguous exact duplicates")
    expected = set(source_notes)
    found = set()
    counts = Counter()
    results = []
    for number, row in enumerate(rows, 1):
        result = inspect_row(row, number, stage)
        note = note_text(row)
        if note not in expected:
            counts["unmatched_export_rows"] += 1
            add_flag(result["flags"], "missing_exact_source_join")
        elif note in found:
            counts["repeated_source_joins"] += 1
            add_flag(result["flags"], "duplicate_relabel_for_source")
        else:
            found.add(note)
            counts["exact_source_joins"] += 1
            counts["exact_joins_with_valid_schema"] += int(result["valid_schema"])
        results.append(result)
    counts.update(source_cases=len(cases), expected_sources_missing=len(expected - found))
    return results, dict(counts)


def generated(rows, seeds, avoidance, stage):
    copies = copy_index(seeds)
    previous = NoteIndex()
    for seed in seeds:
        previous.add(note_text(seed))
    for pool in avoidance:
        for row in pool:
            previous.add(note_text(row))
    seed_signatures = [signature(seed) for seed in seeds]
    prefix = 0
    for row, seed in zip(rows, seed_signatures):
        if signature(row) != seed:
            break
        prefix += 1
    novel = []
    for number, row in enumerate(rows[prefix:], prefix + 1):
        result = inspect_row(row, number, stage)
        note = note_text(row)
        if note:
            duplicate = previous.add(note)
            if duplicate:
                add_flag(result["flags"], duplicate)
            if seed_reuse(note, copies):
                add_flag(result["flags"], "substantial_seed_word_span_overlap")
        novel.append(result)
    return novel, {"input_seed_rows": len(seeds), "unchanged_seed_prefix_rows": prefix, "novel_rows_inspected": len(novel)}


def select_review(results, limit):
    ordered = sorted(results, key=lambda item: item["audit_id"])
    selected = {}
    for code in sorted({flag["code"] for row in ordered for flag in row["flags"]}):
        match = next(row for row in ordered if any(flag["code"] == code for flag in row["flags"]))
        selected[match["audit_id"]] = match
        if len(selected) == limit:
            return list(selected.values())
    unflagged = [row for row in ordered if not row["flags"]]
    for row in unflagged[:limit // 3] + ordered:
        selected.setdefault(row["audit_id"], row)
        if len(selected) == limit:
            break
    return list(selected.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("labels", "generated"))
    parser.add_argument("--rows", type=Path, required=True, help="downloaded Distil split JSONL")
    parser.add_argument("--cases", type=Path, help="original case JSONL for label matching")
    parser.add_argument("--seeds", type=Path, help="uploaded generation seed train JSONL")
    parser.add_argument("--avoid", action="append", type=Path, default=[], help="other train or held-out inputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review-size", type=int, default=24)
    args = parser.parse_args()
    if args.review_size <= 0 or (args.mode == "labels" and not args.cases) or (args.mode == "generated" and not args.seeds):
        parser.error("provide positive review size and the matching --cases or --seeds input")

    rows = read_rows(args.rows)
    stage = args.rows.parent.name
    if args.mode == "labels":
        inputs = [args.rows, args.cases]
        results, counts = labels(rows, read_rows(args.cases), stage)
    else:
        inputs = [args.rows, args.seeds, *args.avoid]
        results, counts = generated(rows, read_rows(args.seeds), [read_rows(path) for path in args.avoid], stage)
    review = select_review(results, args.review_size)
    summary = {
        "mode": args.mode,
        "inputs": [file_fingerprint(path) for path in inputs],
        "downloaded_rows": len(rows),
        "assessed_rows": len(results),
        "schema_valid_rows": sum(row["valid_schema"] for row in results),
        "flagged_rows": sum(bool(row["flags"]) for row in results),
        **counts,
        "rows_by_flag": dict(sorted(Counter(
            kind for row in results for kind in {flag["code"] for flag in row["flags"]}
        ).items())),
        "anonymous_rows_for_review": len(review),
        "interpretation": "Lexical flags indicate review targets. The checks do not establish clinical correctness.",
    }
    write_json(args.out / "summary.json", summary)
    write_rows(args.out / "findings.jsonl", (
        {key: value for key, value in row.items() if key not in {"source_note", "candidate_label"}}
        for row in results
    ))
    write_rows(args.out / "review.jsonl", (
        {key: value for key, value in row.items() if key != "export_row"} for row in review
    ))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
