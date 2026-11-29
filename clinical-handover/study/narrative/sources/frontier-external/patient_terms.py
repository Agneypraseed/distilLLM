"""Reproduce a bounded post-hoc audit of unreported patient pronouns or gender labels."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from review_amie import context, evaluate, export, file_hash, json_bytes, read, study


TERMS = re.compile(r"\b(?:he|him|his|she|her|hers|man|woman|male|female|gentleman|lady)\b", re.I)
CATEGORIES = {"unreported_patient_term", "only_other_person", "no_listed_term", "unassessable"}


def packet(run, arm):
    _, audit, _, cases, _ = context(run)
    bundle = run / "bundles/amie-teacher"
    if arm == "teacher":
        path, _ = export(run, "amie-teacher", bundle)
    else:
        path = audit / "offline-first/native-shaped-predictions.jsonl"
        if file_hash(path) != read(path.parent / "lineage.json")["local_adapter_sha256"]:
            raise ValueError("Changed offline first-response adapter")
    predictions = evaluate.predictions(path, evaluate.verify_inputs(cases, bundle / "test.jsonl"))
    rows = []
    for case in cases:
        raw, stop, _ = predictions.get(case.case_id, (None, None, None))
        paragraphs = []
        if isinstance(raw, str) and stop == "stop":
            try:
                body = evaluate.strict_object(raw)["paragraphs"]
                if isinstance(body, list) and body and all(isinstance(p, dict) and isinstance(p.get("text"), str) and p["text"].strip() for p in body):
                    paragraphs = [p["text"] for p in body]
            except (KeyError, ValueError):
                pass
        rows.append({"case_id": case.case_id, "note_sha256": study.sha(case.note), "source": case.note,
                     "candidate_sha256": study.sha(raw) if isinstance(raw, str) else None, "paragraphs": paragraphs,
                     "listed_terms": [m.group() for p in paragraphs for m in TERMS.finditer(p)]})
    return audit / "patient-terms", rows


def count(run, arm, assessments):
    out, rows = packet(run, arm)
    observations = study.read_rows(assessments)
    totals = Counter()
    for record, verdict in zip(rows, observations, strict=True):
        if any(verdict[k] != record[k] for k in ("case_id", "note_sha256", "candidate_sha256")):
            raise ValueError("Annotation is not bound to the correct source and candidate")
        category, candidate_span = verdict["category"], verdict["candidate_span"]
        if category not in CATEGORIES or not verdict.get("reviewer"):
            raise ValueError("Unknown assessment or missing reviewer")
        if not record["paragraphs"] and category != "unassessable":
            raise ValueError("Assessability differs from the preserved first response")
        if record["paragraphs"] and category == "unassessable" and not verdict.get("reason"):
            raise ValueError("An unresolved referent in an inspectable report needs an explanation")
        if category == "no_listed_term" and record["listed_terms"]:
            raise ValueError("A listed term needs source attribution review")
        if category in ("unreported_patient_term", "only_other_person"):
            if not isinstance(candidate_span, str) or not TERMS.search(candidate_span) or not any(candidate_span in p for p in record["paragraphs"]):
                raise ValueError("Positive or relative-only assessment needs a literal candidate phrase")
        elif candidate_span is not None:
            raise ValueError("Unexpected candidate phrase in a negative or unavailable response")
        if category == "only_other_person":
            source_span = verdict.get("source_span")
            if (source_span and source_span not in record["source"]) or (not source_span and not verdict.get("reason")):
                raise ValueError("A third-party referent needs a source anchor or a documented separate attribution issue")
        totals[category] += 1
    summary = {"study": "exploratory AMIE, post-hoc nonclinical source review", "first_response_arm": arm,
               "all_frozen_cases": len(rows), "assessable_reports": len(rows) - totals["unassessable"],
               "unreported_patient_pronoun_or_gender_label": totals["unreported_patient_term"],
               "assessment_counts": {k: totals[k] for k in sorted(CATEGORIES)}, "assessments_sha256": file_hash(assessments)}
    study.write_locked(out / f"{arm}-summary.json", json_bytes(summary))
    return summary


def paired(run, teacher_assessments, student_assessments):
    out, _ = packet(run, "teacher")
    teacher = count(run, "teacher", teacher_assessments)
    offline = count(run, "offline", student_assessments)
    cells = Counter({k: 0 for k in ("both", "teacher_only", "offline_student_only", "neither", "unresolved")})
    for left, right in zip(study.read_rows(teacher_assessments), study.read_rows(student_assessments), strict=True):
        if left["case_id"] != right["case_id"] or left["note_sha256"] != right["note_sha256"]:
            raise ValueError("Patient-term assessments do not align on source identity")
        outcomes = (left["category"], right["category"])
        if "unassessable" in outcomes:
            cells["unresolved"] += 1
        else:
            key = tuple(x == "unreported_patient_term" for x in outcomes)
            cells[{(True, True): "both", (True, False): "teacher_only", (False, True): "offline_student_only", (False, False): "neither"}[key]] += 1
    path = out / "matched-summary.json"
    timestamp = read(path)["reviewed_at_utc"] if path.exists() else datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary = {"study": "post-hoc unreported patient terms in the first teacher and offline completions", "reviewed_at_utc": timestamp,
               "locked_cases": sum(cells.values()), "paired_cases": dict(cells), "teacher": teacher, "offline": offline,
               "source_manifest_sha256": file_hash(run / "sources/frontier-external/panel/manifest.jsonl"),
               "offline_lineage_sha256": file_hash(run / "audit/amie-external/offline-first/lineage.json")}
    study.write_locked(path, json_bytes(summary))
    return summary


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("packet", "count", "paired"))
    parser.add_argument("arm", nargs="?", choices=("teacher", "offline"))
    parser.add_argument("--run", type=Path, default=study.DEFAULT_OUT.parent)
    parser.add_argument("--assessments", type=Path)
    parser.add_argument("--teacher-assessments", type=Path)
    parser.add_argument("--offline-assessments", type=Path)
    args = parser.parse_args()
    if args.mode == "paired":
        if args.arm or not (args.teacher_assessments and args.offline_assessments):
            parser.error("paired requires --teacher-assessments and --offline-assessments")
        print(json.dumps(paired(args.run, args.teacher_assessments, args.offline_assessments), indent=2))
    elif not args.arm:
        parser.error("packet and count require a named arm")
    elif args.mode == "packet":
        out, rows = packet(args.run, args.arm)
        study.write_locked(out / f"{args.arm}-source-review.jsonl", study.encoded(rows))
        print(f"{len(rows)} source-only-plus-candidate annotation records; keep this material in private scratch")
    elif args.assessments:
        print(json.dumps(count(args.run, args.arm, args.assessments), indent=2))
    else:
        parser.error("count requires --assessments")


if __name__ == "__main__":
    main()
