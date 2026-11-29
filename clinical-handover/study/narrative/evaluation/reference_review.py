"""Adjudicate only flagged or unresolved reference quality reviews against fixed sources."""

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import label_gate as gate  # noqa: E402
from evaluate import (  # noqa: E402
    admissible, compact, digest, file_sha, load_cases, new_directory, read_json, read_rows, strict_object,
    structural, verify_inputs, write_json, write_rows,
)
from reference_repair import examples  # noqa: E402

SPLITS = ("test", "development")
JUDGMENTS = {"confirmed_error", "false_positive", "unusable"}


def quality_inputs(scratch, split):
    refs = scratch / "audit" / "reference-final" / (split + ".jsonl")
    manifest = scratch / "inputs" / split / "manifest.jsonl"
    review = scratch / "checked" / ("reference-quality-" + split)
    export = scratch / "downloads" / ("reference-quality-" + split) / "predictions.jsonl"
    cases = load_cases(manifest, split)
    matched = verify_inputs(cases, refs, reference_required=True)
    prompts, _ = gate.material(read_rows(refs))
    summary = read_json(review / "summary.json")
    if (summary["input_sha256"], summary["native_export_sha256"], summary["expected"]) != (
        file_sha(refs), [file_sha(export)], len(cases)
    ):
        raise ValueError(f"{split}: quality review differs from the exact checked reference archive")

    def check(key, item):
        return gate.check(prompts[key], item), item["issue"]

    native, errors = gate.native_reviews([export], prompts, gate.TASK, check, parse_verdict=gate.parse_verdict)
    decisions = read_rows(review / "decisions.jsonl")
    if [row["review_id"] for row in decisions] != list(prompts):
        raise ValueError(f"{split}: decisions omit or reorder source references")
    inspected = {}
    for row in decisions:
        key = row["review_id"]
        kind, issue = native.get(key, ("unresolved", None))
        if row["verdict"] != kind or row["diagnostic"] != errors.get(key):
            raise ValueError(f"{split}: checked decision disagrees with the native review")
        if kind == "accept":
            continue
        case, target = matched[prompts[key]["numbered_note"]]
        inspected[case.case_id] = {
            **case.metadata(), "review_id": key, "gate_verdict": kind, "gate_issue": issue,
            "gate_diagnostic": errors.get(key), "before_sha256": digest(target),
            "numbered_note": case.numbered, "candidate": strict_object(target),
        }
    return cases, matched, inspected, {
        "reference_sha256": file_sha(refs), "source_manifest_sha256": file_sha(manifest),
        "native_gate_export_sha256": file_sha(export),
    }


def packet(args):
    _, _, inspected, proof = quality_inputs(args.scratch, args.split)
    new_directory(args.out)
    write_rows(args.out / "review-packet.jsonl", inspected.values())
    write_json(args.out / "packet-proof.json", {**proof, "cases": len(inspected),
                                               "packet_sha256": file_sha(args.out / "review-packet.jsonl")})


def evidence_ok(case, evidence):
    return (isinstance(evidence, list) and bool(evidence) and all(
        isinstance(item, dict) and type(item.get("source")) is int and 1 <= item["source"] <= len(case.spans) and
        isinstance(item.get("quote"), str) and item["quote"].strip() and item["quote"] in case.spans[item["source"] - 1]
        for item in evidence
    ))


def resolve(case, target, raw, review):
    if (review.get("before_sha256"), review.get("note_sha256"), review.get("gate_verdict")) != (
        raw["before_sha256"], raw["note_sha256"], raw["gate_verdict"]
    ):
        raise ValueError(f"{case.case_id}: local review was for a different source/response")
    classification = review["gate_judgment"]
    if classification not in JUDGMENTS or ((classification == "unusable") != (raw["gate_verdict"] == "unresolved")):
        raise ValueError(f"{case.case_id}: gate judgment conflicts with the original transport status")
    if not isinstance(review.get("reason"), str) or not review["reason"].strip() or not evidence_ok(case, review["evidence"]):
        raise ValueError(f"{case.case_id}: review needs an evidence-linked rationale")
    candidate = strict_object(target)
    edits = review.get("edits", [])
    authored = review.get("reference")
    if edits and authored is not None:
        raise ValueError(f"{case.case_id}: use a patch or a locally authorship-labeled replacement")
    for edit in edits:
        index = edit["paragraph"]
        if type(index) is not int or not 1 <= index <= len(candidate["paragraphs"]):
            raise ValueError(f"{case.case_id}: patch targets an unknown paragraph")
        paragraph = candidate["paragraphs"][index - 1]
        before, after = edit["before"], edit["after"]
        if not isinstance(before, str) or not before or paragraph["text"].count(before) != 1 or not isinstance(after, str):
            raise ValueError(f"{case.case_id}: requested original wording differs")
        paragraph["text"] = paragraph["text"].replace(before, after).strip()
        if "sources" in edit:
            paragraph["sources"] = edit["sources"]
    if authored is not None:
        candidate = authored
    changed = bool(edits) or authored is not None
    after = compact(candidate) if changed else target
    if not admissible(structural(after, case.spans)):
        raise ValueError(f"{case.case_id}: reference fails exact app validation")
    if classification == "confirmed_error" and not changed:
        raise ValueError(f"{case.case_id}: confirmed gate finding needs a documented correction")
    author = ("internal AI source-authored reference" if authored is not None else
              "High Thinking reference with internal AI source edits" if edits else "High Thinking reference retained")
    return after, {**case.metadata(), "gate_verdict": raw["gate_verdict"], "gate_judgment": classification,
                   "review_id": raw["review_id"], "reason": review["reason"], "evidence": review["evidence"],
                   "before_sha256": raw["before_sha256"], "after_sha256": digest(after),
                   "changed": changed, "reference_author": author, "edit_count": len(edits)}


def finalize(args):
    annotations = read_json(args.adjudications)
    completed, ledger, used = {}, [], set()
    splits = (args.split,) if args.split else SPLITS
    for split in splits:
        cases, matched, inspected, proof = quality_inputs(args.scratch, split)
        approved = {}
        affected = []
        for case in cases:
            target = matched[case.numbered][1]
            if case.case_id in inspected:
                review = annotations.get(case.case_id)
                if review is None:
                    continue
                target, record = resolve(case, target, inspected[case.case_id], review)
                affected.append(record)
                used.add(case.case_id)
            approved[case.numbered] = target
        completed[split] = (cases, approved, {
            **proof, "locked_cases": len(cases), "ready": len(approved), "pending": len(cases) - len(approved),
            "initial_gate_accepts": len(cases) - len(inspected), "locally_reviewed": len(affected),
            "local_decisions": dict(Counter(r["gate_judgment"] for r in affected)),
            "local_corrections": sum(r["changed"] for r in affected),
            "locally_authored": sum(r["reference_author"].startswith("internal AI source-authored") for r in affected),
        })
        ledger.extend(affected)
    if used != set(annotations):
        raise ValueError("one or more annotations target an accepted, foreign or unchecked case")
    new_directory(args.out)
    summary = {}
    for split, (cases, approved, counts) in completed.items():
        name = split + ("-partial.jsonl" if counts["pending"] else ".jsonl")
        path = args.out / name
        write_rows(path, examples(cases, approved))
        if not counts["pending"]:
            verify_inputs(cases, path, reference_required=True)
        summary[split] = {**counts, "output_sha256": file_sha(path), "output_filename": name}
    write_rows(args.out / "adjudication-ledger.jsonl", ledger)
    write_json(args.out / "summary.json", {"splits": summary, "annotations_sha256": file_sha(args.adjudications),
                                          "ledger_sha256": file_sha(args.out / "adjudication-ledger.jsonl")})
    print(compact(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    cmd = sub.add_parser("packet")
    cmd.add_argument("--split", choices=SPLITS, required=True)
    cmd.set_defaults(handler=packet)
    cmd = sub.add_parser("finalize")
    cmd.add_argument("--split", choices=SPLITS)
    cmd.add_argument("--adjudications", type=Path, required=True)
    cmd.set_defaults(handler=finalize)
    for command in sub.choices.values():
        command.add_argument("--scratch", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
