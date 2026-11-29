"""Validate fixed-input scaling references and their independent source-fidelity reviews."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import holdout

sys.path.insert(0, str(holdout.NARRATIVE / "sources/frontier-external"))
import label_gate as gate
import reference_repair as repair
import reference_review as review
from review_amie import export

ev, data = holdout.evaluate, holdout.data
INITIAL = "scale-fresh-references"
MANIFEST_SHA = "c9e0c5c2b36e4ee281355ba0f0c67667a97d3606d2255e1b0695b26a846bf5b2"
GENDER = re.compile(r"\b(?:he|him|his|she|her|hers|male|female|man|woman|boy|girl|gentleman|lady)\b", re.I)


def cohort(directory):
    manifest = directory / "manifest.jsonl"
    if ev.file_sha(manifest) != MANIFEST_SHA:
        raise ValueError("Unexpected fresh scaling cohort")
    cases = ev.load_cases(manifest, "test")
    ev.verify_inputs(cases, directory / "inputs.jsonl")
    return cases


def record(path, value):
    data.write_locked(path, holdout.json_bytes(value))


def copy_tree(original, destination):
    for path in original.rglob("*"):
        if path.is_file():
            data.write_locked(destination / path.relative_to(original), path.read_bytes())


def inventory(run, directory, jobs):
    if not jobs or jobs[0] != "scale-inventory" or len(set(jobs)) != len(jobs):
        raise ValueError("Start with the original source-inventory job, followed by distinct strict retries")
    lock = directory / "blind-lock/lock.json"
    args = argparse.Namespace(lock=lock, manifest=directory / "manifest.jsonl", inputs=directory / "inputs.jsonl",
                              inventory_plan=directory / "source-inventory/inventory-plan.json", ledger=None, reviewer=None, reviewer_kind=None)
    _, fixed, _ = ev.open_lock(lock, args.manifest, args.inputs)
    prompts, cases = holdout.blind.inventory_prompts(fixed)
    paths, receipts = [], []
    for i, name in enumerate(jobs):
        source = directory / ("source-inventory" if i == 0 else f"inventory-retry-{i}") / "dataset"
        path, receipt = export(run, name, source)
        if ev.read_json(source / "config.yaml")["base"]["teacher_model_name"] != holdout.REVIEWER:
            raise ValueError("Source inventory teacher changed")
        paths.append(path)
        receipts.append(receipt)
    args.export = paths
    _, valid, errors = holdout.blind.inventory_results(args.inventory_plan, paths, prompts, cases, ev.file_sha(lock))
    summary = {"source_lock_sha256": ev.file_sha(lock), "cases": len(fixed), "usable": len(valid),
               "missing_or_invalid": len(fixed) - len(valid), "issue_counts": dict(Counter(errors.values())), "native_jobs": receipts}
    with TemporaryDirectory(dir=directory) as temporary:
        args.out = Path(temporary) / "result"
        if len(valid) != len(fixed):
            holdout.blind.retry_inventory(args)
            description = args.out / "dataset/job_description.json"
            desc = ev.read_json(description)
            desc["synthetic_data_generation_instructions"] = holdout.ATTRIBUTION
            description.write_bytes(holdout.json_bytes(desc))
            dest = directory / f"inventory-retry-{len(jobs)}"
            summary["retry_dataset"] = (dest / "dataset").relative_to(directory).as_posix()
        else:
            holdout.blind.lock_inventory(args)
            dest = directory / "facts"
            facts = ev.read_json(args.out / "facts-lock.json")
            summary.update(facts=facts["facts"], critical_facts=facts["critical_facts"], facts_lock_sha256=ev.file_sha(args.out / "facts-lock.json"))
        copy_tree(args.out, dest)
    record(directory / f"inventory-verification-{len(jobs)}.json", summary)
    return summary


def local_edit(case, before, supplied):
    if (supplied["note_sha256"], supplied["before_sha256"]) != (ev.digest(case.note), ev.digest(before) if before else None):
        raise ValueError(f"{case.case_id}: source or native reference differs from the proposed edit")
    if not supplied.get("reason") or not review.evidence_ok(case, supplied.get("evidence")):
        raise ValueError(f"{case.case_id}: local correction needs a reason and literal source evidence")
    obj = supplied.get("reference")
    if obj is not None:
        if "operations" in supplied:
            raise ValueError("Use reviewed operations or a fully attributed replacement")
        return ev.compact(obj), "internal AI source-authored reference"
    obj = ev.strict_object(before)
    if not supplied.get("operations"):
        raise ValueError("Expected at least one source-bound correction")
    repair.apply_reviewed(obj, supplied["operations"], case)
    return ev.compact(obj), "High Thinking reference with internal AI source edits"


def acquire(run, directory, jobs, edits_path, out):
    cases = cohort(directory)
    if not jobs or jobs[0] != INITIAL or len(set(jobs)) != len(jobs):
        raise ValueError("Start with the initial named High job, followed by distinct targeted retries")
    edits = ev.read_json(edits_path) if edits_path else {}
    accepted, history, receipts, last = {}, [], [], {}
    for i, name in enumerate(jobs):
        pending = [case for case in cases if case.case_id not in accepted]
        dataset = directory / (f"reference-stage-{i}/retry/dataset" if i else f"bundles/{INITIAL}")
        prompt = repair.REPAIR_TASK if i else ev.SYSTEM_PROMPT
        if ev.read_json(dataset / "job_description.json")["task_description"] != prompt or ev.config_fields(dataset / "config.yaml", "base", ["teacher_model_name"])["teacher_model_name"] != repair.HIGH:
            raise ValueError("Unexpected teacher or fixed-source task")
        submitted = ev.verify_inputs(pending, dataset / "test.jsonl", reference_required=True)
        if {target for _, target in submitted.values()} != {holdout.cloud_inputs.PLACEHOLDER}:
            raise ValueError("Source-acquisition placeholder changed")
        native, receipt = export(run, name, dataset)
        receipts.append(receipt)
        received = repair.native_targets(native, pending, prompt, holdout.cloud_inputs.PLACEHOLDER)
        for case in pending:
            before, finish = received.get(case.numbered, (None, None))
            last[case.case_id] = before
            metrics = ev.structural(before, case.spans, finish)
            original_issue = metrics["issue"]
            after, changes = before, []
            if not ev.admissible(metrics) and metrics["paragraph_schema"]:
                obj = ev.strict_object(before)
                changes = repair.restore_dates(obj, case)
                if changes:
                    after = ev.compact(obj)
                    metrics = ev.structural(after, case.spans, finish)
            use = ev.admissible(metrics)
            if use:
                accepted[case.case_id] = after
            history.append({**case.metadata(), "job_id": receipt["job_id"], "received": case.numbered in received,
                            "native_target_sha256": ev.digest(before) if before else None, "original_issue": original_issue,
                            "approved_sha256": ev.digest(after) if use else None, "structural_issue": metrics["issue"],
                            "disposition": "retained_reference" if use and not changes else "source_date_restored" if use else "unresolved",
                            "operations": changes})
    pending = [case for case in cases if case.case_id not in accepted]
    if not set(edits) <= {case.case_id for case in pending}:
        raise ValueError("A local structural correction targets an accepted or unknown reference")
    for case in pending:
        if case.case_id not in edits:
            continue
        after, author = local_edit(case, last[case.case_id], edits[case.case_id])
        if not ev.admissible(ev.structural(after, case.spans)):
            raise ValueError(f"{case.case_id}: proposed local correction fails the app contract")
        accepted[case.case_id] = after
        history.append({**case.metadata(), "job_id": receipts[-1]["job_id"], "disposition": author,
                        "approved_sha256": ev.digest(after), **edits[case.case_id]})
    pending = [case for case in cases if case.case_id not in accepted]
    targets = {c.numbered: accepted[c.case_id] for c in cases if c.case_id in accepted}
    rows = list(repair.examples(cases, targets))
    draft = out / ("partial.jsonl" if pending else "draft.jsonl")
    data.write_locked(draft, data.encoded(rows))
    data.write_locked(out / "acquisition-ledger.jsonl", data.encoded(history))
    if pending:
        dataset = out / "retry/dataset"
        initial = directory / "bundles" / INITIAL
        desc = ev.read_json(initial / "job_description.json")
        desc["task_description"] = repair.REPAIR_TASK
        record(dataset / "job_description.json", desc)
        data.write_locked(dataset / "config.yaml", (initial / "config.yaml").read_bytes())
        placeholders = {case.numbered: holdout.cloud_inputs.PLACEHOLDER for case in pending}
        data.write_locked(dataset / "test.jsonl", data.encoded(repair.examples(pending, placeholders)))
    else:
        ev.verify_inputs(cases, draft, reference_required=True)
        prompts, _ = gate.material(rows)
        with TemporaryDirectory(dir=out) as temp:
            path = Path(temp)
            gate.save_bundle(path, gate.MODEL, gate.TASK, prompts)
            description = path / "dataset/job_description.json"
            desc = ev.read_json(description)
            desc["synthetic_data_generation_instructions"] = holdout.ATTRIBUTION
            description.write_bytes(holdout.json_bytes(desc))
            copy_tree(path, out / "quality")
    summary = {"locked": len(cases), "ready": len(rows), "pending_case_ids": [c.case_id for c in pending],
               "manifest_sha256": MANIFEST_SHA, "draft_sha256": ev.file_sha(draft), "native_jobs": receipts,
               "acquisition_ledger_sha256": ev.file_sha(out / "acquisition-ledger.jsonl"),
               "local_edits_sha256": ev.file_sha(edits_path) if edits_path else None, "placeholder_scores_used": False}
    record(out / "summary.json", summary)
    return summary


def quality(run, directory, stage, job, annotations, out):
    cases = cohort(directory)
    draft = stage / "draft.jsonl"
    acquisition = ev.read_json(stage / "summary.json")
    if (acquisition["manifest_sha256"], acquisition["draft_sha256"], acquisition["ready"]) != (MANIFEST_SHA, ev.file_sha(draft), len(cases)):
        raise ValueError("The complete acquired reference set differs from its source or label lock")
    dataset = stage / "quality/dataset"
    path, receipt = export(run, job, dataset)
    if ev.read_json(dataset / "config.yaml")["base"]["teacher_model_name"] != gate.MODEL or ev.read_json(dataset / "job_description.json")["task_description"] != gate.TASK:
        raise ValueError("Independent reference reviewer changed")
    labels = ev.verify_inputs(cases, draft, reference_required=True)
    prompts, _ = gate.material(ev.read_rows(draft))
    packaged = [ev.messages(row, "messages") for row in ev.read_rows(dataset / "test.jsonl")]
    if sorted(v[0][1] for v in packaged) != sorted(map(ev.compact, prompts.values())):
        raise ValueError("The independent review did not receive every exact source/reference pair")
    native, errors = gate.native_reviews([path], prompts, gate.TASK, lambda k, v: (gate.check(prompts[k], v), v["issue"]), parse_verdict=gate.parse_verdict)
    decisions, packet, final, ledger = [], {}, {}, []
    supplied = ev.read_json(annotations) if annotations else {}
    for key, payload in prompts.items():
        case, target = labels[payload["numbered_note"]]
        kind, issue = native.get(key, ("unresolved", None))
        has_gender_term = any(GENDER.search(p["text"]) for p in payload["candidate"]["paragraphs"])
        gender_terms = has_gender_term and not GENDER.search(case.note)
        # A dialogue can use a gendered term exclusively for a named relative or speaker.
        dialogue_attribution = has_gender_term and case.source_type == "mts_dialog"
        decisions.append({**case.metadata(), "review_id": key, "verdict": kind, "diagnostic": errors.get(key),
                          "target_sha256": ev.digest(target), "gender_term_without_source_marker": bool(gender_terms),
                          "dialogue_term_attribution_check": dialogue_attribution})
        if kind != "accept" or gender_terms or dialogue_attribution:
            item = {**case.metadata(), "review_id": key, "gate_verdict": kind, "gate_issue": issue,
                    "gate_diagnostic": errors.get(key), "gender_term_without_source_marker": bool(gender_terms), "dialogue_term_attribution_check": dialogue_attribution,
                    "before_sha256": ev.digest(target), "numbered_note": case.numbered, "candidate": payload["candidate"]}
            packet[case.case_id] = item
            if case.case_id not in supplied:
                continue
            target, logged = review.resolve(case, target, item, supplied[case.case_id])
            ledger.append({**logged, "gender_term_without_source_marker": bool(gender_terms),
                           "dialogue_term_attribution_check": dialogue_attribution,
                           "reviewer": "internal nonclinical AI source adjudication"})
        final[case.numbered] = target
    if set(supplied) - set(packet):
        raise ValueError("A source adjudication was submitted for an unknown or unflagged case")
    for name, rows in (("verdicts", decisions), ("review-packet", packet.values()), ("adjudication-ledger", ledger)):
        data.write_locked(out / (name + ".jsonl"), data.encoded(rows))
    result = out / ("test.jsonl" if len(cases) == len(final) else "partial.jsonl")
    data.write_locked(result, data.encoded(repair.examples(cases, final)))
    if len(final) == len(cases):
        ev.verify_inputs(cases, result, reference_required=True)
    summary = {"source_lock_sha256": MANIFEST_SHA, "native_high_acquisition_sha256": ev.file_sha(stage / "summary.json"),
               "acquisition_teacher": repair.HIGH, "quality_reviewer": gate.MODEL, "human_clinical_validation": False,
               "native_independent_review": receipt, "locked": len(cases), "ready": len(final),
               "pending": len(cases) - len(final), "quality_gate": dict(Counter(row["verdict"] for row in decisions)),
               "independent_accepts_with_separate_attribution_check": sum(r["gate_verdict"] == "accept" for r in packet.values()),
               "case_reviews_required": len(packet), "locally_reviewed": len(ledger), "locally_changed": sum(r["changed"] for r in ledger),
               "local_authorship": dict(Counter(r["reference_author"] for r in ledger)), "placeholder_scores_used": False,
               "annotations_sha256": ev.file_sha(annotations) if annotations else None, "ledger_sha256": ev.file_sha(out / "adjudication-ledger.jsonl"),
               "reference_filename": result.name, "reference_sha256": ev.file_sha(result)}
    record(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=data.DEFAULT_OUT.parent)
    commands = parser.add_subparsers(dest="action", required=True)
    source = commands.add_parser("inventory")
    source.add_argument("jobs", nargs="*", default=["scale-inventory"])
    sub = commands.add_parser("acquire")
    sub.add_argument("jobs", nargs="*", default=[INITIAL])
    sub.add_argument("--edits", type=Path)
    sub.add_argument("--out", type=Path)
    sub = commands.add_parser("quality")
    sub.add_argument("--stage", type=Path, required=True)
    sub.add_argument("--job", default="scale-reference-quality")
    sub.add_argument("--annotations", type=Path)
    sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = args.run / "scaling/holdout"
    if args.action == "inventory":
        result = inventory(args.run, directory, args.jobs)
    elif args.action == "acquire":
        result = acquire(args.run, directory, args.jobs, args.edits, args.out or directory / f"reference-stage-{len(args.jobs)}")
    else:
        result = quality(args.run, directory, args.stage, args.job, args.annotations, args.out)
    print(ev.compact(result))


if __name__ == "__main__":
    main()
