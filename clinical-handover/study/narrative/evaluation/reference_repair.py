"""Repair mechanical fixed-reference defects without changing any source input."""

import argparse
import calendar
from datetime import date
from pathlib import Path
import re

from evaluate import (
    SYSTEM_PROMPT, admissible, compact, digest, file_sha, load_cases, messages, new_directory,
    read_json, read_rows, strict_object, structural, user_message, verify_splits, write_json, write_rows,
)

HIGH = "zai.glm-5.3-high-thinking"
SPLITS = ("test", "development")
REPAIR_TASK = SYSTEM_PROMPT + """

This is a fixed-source reference repair. Write a new source-grounded reference from the unmodified numbered note. Copy every numeric literal exactly as written in a cited excerpt, including leading zeroes, ISO dates, document labels, and compact medication frequencies. Do not estimate names, ages, masked dates, pain scores, doses or measurements. Report patient and source attribution, negation, and exactly what happened or is pending. Use one to three connected paragraphs and cite each supporting excerpt in the same paragraph. Use the paragraph JSON only."""
MONTHS = {long.lower(): index for index, long in enumerate(calendar.month_name) if long}
NAME = "|".join(MONTHS)
LONG_DATE = re.compile(rf"\b(?:(?P<d1>\d{{1,2}}) (?P<m1>{NAME}) (?P<y1>\d{{4}})|(?P<y2>\d{{4}}) (?P<m2>{NAME}) (?P<d2>\d{{1,2}}))\b", re.I)


def anchored_literal(literal, span):
    return re.search(r"(?<!\d)" + re.escape(literal) + r"(?!\d)", span) is not None


def restore_dates(report, case):
    edits = []
    for number, paragraph in enumerate(report["paragraphs"], 1):
        if not isinstance(paragraph, dict) or not isinstance(paragraph.get("text"), str):
            continue
        refs = paragraph.get("sources")
        if not isinstance(refs, list) or any(type(i) is not int or not 1 <= i <= len(case.spans) for i in refs):
            continue
        for match in list(LONG_DATE.finditer(paragraph["text"]))[::-1]:
            first = match.group("m1") is not None
            year, month, day = ((match.group("y1"), match.group("m1"), match.group("d1")) if first else
                                (match.group("y2"), match.group("m2"), match.group("d2")))
            try:
                iso = date(int(year), MONTHS[month.lower()], int(day)).isoformat()
            except ValueError:
                continue
            evidence = [index for index in refs if anchored_literal(iso, case.spans[index - 1])]
            if not evidence:
                continue
            paragraph["text"] = paragraph["text"][:match.start()] + iso + paragraph["text"][match.end():]
            edits.append({"kind": "restore_exact_iso_date", "paragraph": number, "before": match.group(),
                          "after": iso, "existing_sources_with_identical_date": evidence})
    return edits


def append_evidence(paragraph, index):
    if index not in paragraph["sources"]:
        paragraph["sources"].append(index)


def apply_reviewed(report, edits, case):
    records = []
    for edit in edits:
        kind = edit["kind"]
        position = edit["paragraph"] - 1
        paragraphs = report["paragraphs"]
        paragraph = paragraphs[position]
        if kind == "merge_adjacent":
            following = paragraphs[position + 1]
            if paragraph["text"][:len(edit["first_starts"])] != edit["first_starts"] or \
                following["text"][:len(edit["second_starts"])] != edit["second_starts"]:
                raise ValueError(f"{case.case_id}: paragraph merge precondition differs")
            paragraph["text"] += " " + following["text"]
            paragraph["sources"] = list(dict.fromkeys(paragraph["sources"] + following["sources"]))
            del paragraphs[position + 1]
        elif kind in {"add_matching_citation", "restore_exact_dose_frequency", "restore_spoken_number"}:
            index, quote, claim = edit["source"], edit["quote"], edit["claim"]
            if (type(index) is not int or not 1 <= index <= len(case.spans) or not quote or not claim or
                quote not in case.spans[index - 1] or claim not in paragraph["text"]):
                raise ValueError(f"{case.case_id}: reviewed citation anchor differs")
            if kind != "add_matching_citation":
                before, after = edit["before"], edit["after"]
                literal = edit.get("spoken_number", after)
                if (not before or not after or not literal or before not in claim or literal not in after or
                    literal not in quote or paragraph["text"].count(before) != 1):
                    raise ValueError(f"{case.case_id}: reviewed wording precondition differs")
                paragraph["text"] = paragraph["text"].replace(before, after)
            append_evidence(paragraph, index)
        else:
            raise ValueError(f"{case.case_id}: unsupported repair operation")
        records.append(edit)
    return records


def exact_rows(path, cases):
    by_numbered = {case.numbered: case for case in cases}
    result = {}
    for row in read_rows(path):
        numbered, target = user_message(messages(row, "messages"))
        if numbered not in by_numbered or numbered in result or not target:
            raise ValueError(f"{path}: invalid or repeated reference row")
        result[numbered] = target
    return result


def native_targets(path, cases, task, reference):
    by_numbered = {case.numbered: case for case in cases}
    received = {}
    for row in read_rows(path):
        prompt = messages(row, "prompt")
        if len(prompt) != 2 or prompt[0] != ("system", task) or prompt[1][0] != "user":
            raise ValueError(f"{path}: native reference prompt does not match its assigned task")
        source = prompt[1][1]
        if source not in by_numbered or source in received:
            raise ValueError(f"{path}: unknown or repeated source row")
        if row.get("completion") != {"role": "assistant", "content": reference}:
            raise ValueError(f"{path}: native completion placeholder differs")
        prediction = row.get("prediction")
        target = prediction.get("content") if isinstance(prediction, dict) and prediction.get("role") == "assistant" else None
        received[source] = (target, row.get("finish_reason", "stop"))
    return received


def examples(cases, labels):
    for case in cases:
        if case.numbered in labels:
            yield {"messages": [{"role": "user", "content": case.numbered},
                                {"role": "assistant", "content": labels[case.numbered]}]}


def prepare(args):
    root = args.scratch
    cases_by_split = {split: load_cases(root / "inputs" / split / "manifest.jsonl", split) for split in SPLITS}
    verify_splits(case for cases in cases_by_split.values() for case in cases)
    verified = read_json(args.edits) if args.edits else {}
    selected_ids = set()
    pending, ledger, deltas = [], [], {}
    snapshot = {}
    new_directory(args.out)
    for split, cases in cases_by_split.items():
        checked = root / "checked" / (split + "-refs")
        native = root / "downloads" / (split + "-refs") / "predictions.jsonl"
        fixed = exact_rows(checked / "accepted.jsonl", cases)
        missing = {row["case_id"]: row["issue"] for row in read_rows(checked / "rejected.jsonl")}
        received = native_targets(native, cases, SYSTEM_PROMPT, '{"unlabeled":true}')
        if any(received.get(source, (None, None))[0] != target for source, target in fixed.items()):
            raise ValueError(f"{split}: accepted text differs from its native reference")
        expected_failures = {case.case_id for case in cases if case.numbered not in fixed}
        if expected_failures != set(missing):
            raise ValueError(f"{split}: initial reference verdicts do not match the source manifest")
        for case in cases:
            if case.numbered in fixed:
                continue
            before, finish = received.get(case.numbered, (None, None))
            metrics = structural(before, case.spans, finish_reason=finish)
            after = before
            operations = []
            if metrics["json_object"]:
                obj = strict_object(before)
                if isinstance(obj.get("paragraphs"), list):
                    declared = verified.get(case.case_id)
                    if declared:
                        if declared["before_sha256"] != digest(before):
                            raise ValueError(f"{case.case_id}: asserted manual evidence was for another reference")
                        operations.extend(apply_reviewed(obj, declared["operations"], case))
                        selected_ids.add(case.case_id)
                    operations.extend(restore_dates(obj, case))
                    if operations:
                        after = compact(obj)
            success = bool(operations) and admissible(structural(after, case.spans, finish_reason=finish))
            item = {**case.metadata(), "split": split, "native_sha256": digest(before) if before else None,
                    "original_issue": missing[case.case_id], "operations": operations}
            if success:
                fixed[case.numbered] = after
                item.update(disposition="mechanical_source_bound_repair", repaired_sha256=digest(after))
            else:
                pending.append(case)
                item.update(disposition="awaiting_fixed_source_teacher_regeneration",
                            remaining_issue=structural(after, case.spans, finish_reason=finish)["issue"])
            ledger.append(item)
        partial = args.out / (split + "-partial.jsonl")
        write_rows(partial, examples(cases, fixed))
        snapshot[split] = {"native_export_sha256": file_sha(native), "partial_sha256": file_sha(partial),
                           "source_manifest_sha256": file_sha(root / "inputs" / split / "manifest.jsonl")}
        deltas[split] = {"locked_cases": len(cases), "native_accepted": len(cases) - len(missing),
                         "mechanical_repairs": len(fixed) - (len(cases) - len(missing)), "ready": len(fixed),
                         "pending": len(cases) - len(fixed)}
    if selected_ids != set(verified):
        raise ValueError("one or more manual edits were not applied to the rejected cases")
    if pending:
        # The identifiers key local provenance; the reviewer receives the exact numbered source with no candidate.
        dataset = args.out / "dataset"
        dataset.mkdir()
        write_json(dataset / "config.yaml", {
            "base": {"task": "question-answering", "student_model_name": "Qwen3.5-4B",
                     "teacher_model_name": HIGH, "llm_num_parallel_requests": 32},
            "evaluation": {"llm_as_a_judge_model_name": "zai.glm-5.3-low-thinking"},
            "synthgen": {"output_is_json": True, "teacher_temperature": 0.5, "teacher_max_tokens": 4096},
        })
        write_json(dataset / "job_description.json", {
            "task_description": REPAIR_TASK,
            "llm_as_a_judge_instructions": "This is a labeling interface. Return <score>1</score> for a JSON object and <score>0</score> otherwise.",
        })
        write_rows(dataset / "test.jsonl", examples(pending, {case.numbered: '{"unlabeled":true}' for case in pending}))
    write_rows(args.out / "repair-ledger.jsonl", ledger)
    write_json(args.out / "repair-plan.json", {
        "action": "original_source_preserved_reference_repair", "scope": deltas, "inputs": snapshot,
        "pending_case_ids": [case.case_id for case in pending],
        "test_request_sha256": file_sha(args.out / "dataset" / "test.jsonl") if pending else None,
        "correction_rubric_sha256": digest(REPAIR_TASK),
        "mechanical_edits_ledger_sha256": file_sha(args.out / "repair-ledger.jsonl"),
    })
    print(compact(deltas))


def merge(args):
    root, stage = args.scratch, args.stage
    plan = read_json(stage / "repair-plan.json")
    if plan["correction_rubric_sha256"] != digest(REPAIR_TASK):
        raise ValueError("fixed-source correction rubric changed")
    planned_test = stage / "dataset" / "test.jsonl"
    if plan.get("test_request_sha256") != file_sha(planned_test):
        raise ValueError("fixed-source repair upload changed")
    cases_by_split = {split: load_cases(root / "inputs" / split / "manifest.jsonl", split) for split in SPLITS}
    pending = [case for cases in cases_by_split.values() for case in cases if case.case_id in plan["pending_case_ids"]]
    returned = native_targets(args.export, pending, REPAIR_TASK, '{"unlabeled":true}')
    for packaged, case in zip(read_rows(planned_test), pending, strict=True):
        if user_message(messages(packaged, "messages")) != (case.numbered, '{"unlabeled":true}'):
            raise ValueError("retry inputs differ from the locked source")
    new_directory(args.out)
    results = {}
    ledger = []
    for split, cases in cases_by_split.items():
        manifest = root / "inputs" / split / "manifest.jsonl"
        first = stage / (split + "-partial.jsonl")
        if (plan["inputs"][split]["partial_sha256"], plan["inputs"][split]["source_manifest_sha256"]) != (
            file_sha(first), file_sha(manifest)
        ):
            raise ValueError(f"{split}: original reference or source manifest changed")
        accepted = exact_rows(first, cases)
        for case in cases:
            if case.numbered in accepted:
                continue
            output, finish = returned.get(case.numbered, (None, None))
            metrics = structural(output, case.spans, finish_reason=finish)
            item = {**case.metadata(), "split": split, "metrics": metrics, "teacher_reply_sha256": digest(output) if output else None}
            if admissible(metrics):
                accepted[case.numbered] = output
                item["disposition"] = "accepted_fixed_source_teacher_regeneration"
            else:
                item["disposition"] = "pending_after_fixed_source_regeneration"
            ledger.append(item)
        rendered = args.out / (split + ".jsonl" if len(cases) == len(accepted) else split + "-partial.jsonl")
        write_rows(rendered, examples(cases, accepted))
        results[split] = {"locked_cases": len(cases), "ready": len(accepted), "remaining": len(cases) - len(accepted),
                          "reference_sha256": file_sha(rendered)}
    write_rows(args.out / "teacher-repair-ledger.jsonl", ledger)
    write_json(args.out / "summary.json", {"splits": results, "repair_plan_sha256": file_sha(stage / "repair-plan.json"),
                                          "native_repair_export_sha256": file_sha(args.export)})
    print(compact(results))


def finalize(args):
    root, stage, initial = args.scratch, args.stage, args.merged
    previous = read_json(initial / "summary.json")
    plan = read_json(stage / "repair-plan.json")
    if (previous["repair_plan_sha256"], previous["native_repair_export_sha256"], plan["correction_rubric_sha256"]) != (
        file_sha(stage / "repair-plan.json"), file_sha(args.export), digest(REPAIR_TASK)
    ):
        raise ValueError("reference repair provenance differs")
    verified = read_json(args.edits)
    reviewed = {row["case_id"] for row in read_rows(initial / "teacher-repair-ledger.jsonl")
                if row["disposition"] == "pending_after_fixed_source_regeneration"}
    if set(verified) != reviewed:
        raise ValueError("local repairs must cover exactly the remaining source-bound cases")
    cases_by_split = {split: load_cases(root / "inputs" / split / "manifest.jsonl", split) for split in SPLITS}
    request_ids = set(plan["pending_case_ids"])
    requested = [case for cases in cases_by_split.values() for case in cases if case.case_id in request_ids]
    exports = native_targets(args.export, requested, REPAIR_TASK, '{"unlabeled":true}')
    ledger, final = [], {}
    for split, cases in cases_by_split.items():
        counts = previous["splits"][split]
        manifest = root / "inputs" / split / "manifest.jsonl"
        partial = initial / (split + "-partial.jsonl" if counts["remaining"] else split + ".jsonl")
        if file_sha(partial) != counts["reference_sha256"] or file_sha(manifest) != plan["inputs"][split]["source_manifest_sha256"]:
            raise ValueError(f"{split}: intermediate targets or source manifest changed")
        targets = exact_rows(partial, cases)
        for case in cases:
            if case.numbered in targets:
                continue
            edit = verified[case.case_id]
            before, finish = exports[case.numbered]
            if not before or digest(before) != edit["before_sha256"]:
                raise ValueError(f"{case.case_id}: manual evidence was for another native response")
            obj = strict_object(before)
            operations = apply_reviewed(obj, edit["operations"], case)
            after = compact(obj)
            if not operations or not admissible(structural(after, case.spans, finish_reason=finish)):
                raise ValueError(f"{case.case_id}: final repair did not clear the offline formatter")
            targets[case.numbered] = after
            ledger.append({**case.metadata(), "split": split, "native_target_sha256": digest(before),
                           "changed_target_sha256": digest(after), "operations": operations,
                           "reviewer": "internal AI source review"})
        final[split] = targets
    new_directory(args.out)
    for split, cases in cases_by_split.items():
        write_rows(args.out / (split + ".jsonl"), examples(cases, final[split]))
    write_rows(args.out / "final-mechanical-edits.jsonl", ledger)
    summary = {split: {"cases": len(cases), "sha256": file_sha(args.out / (split + ".jsonl"))}
               for split, cases in cases_by_split.items()}
    write_json(args.out / "summary.json", {"splits": summary, "intermediate_summary_sha256": file_sha(initial / "summary.json"),
                                          "reviewed_edits_sha256": file_sha(args.edits), "local_repairs": len(ledger)})
    print(compact(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--edits", type=Path)
    command.set_defaults(handler=prepare)
    command = commands.add_parser("merge")
    command.add_argument("--stage", type=Path, required=True)
    command.add_argument("--export", type=Path, required=True)
    command.set_defaults(handler=merge)
    command = commands.add_parser("finalize")
    command.add_argument("--stage", type=Path, required=True)
    command.add_argument("--merged", type=Path, required=True)
    command.add_argument("--export", type=Path, required=True)
    command.add_argument("--edits", type=Path, required=True)
    command.set_defaults(handler=finalize)
    for command in commands.choices.values():
        command.add_argument("--scratch", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
