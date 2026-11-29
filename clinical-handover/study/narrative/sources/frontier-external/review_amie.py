"""Verify fixed-input AMIE exports and stage strictly targeted source-inventory retries."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from prepare_evaluation import MANIFEST_SHA, NOTICE_SHA, attach_notice, blind, copy_locked, evaluate, file_hash, study


COPY_ID_TASK = blind.INVENTORY_TASK.replace(
    'Only return JSON of the form {"review_id":"unchanged","facts":',
    'Return exactly one JSON object with the keys review_id and facts. For review_id, '
    'copy the actual 24 hexadecimal characters from the input review_id into the output '
    'review_id character for character. The following example illustrates only the facts property: {"facts":',
)


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def export(run, job, bundle):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", job):
        raise ValueError("Invalid local job name")
    receipts, downloaded = run / "receipts", run / "downloads" / job
    inputs, root, request, sent = (read(receipts / f"{job}-{suffix}.json") for suffix in ("inputs", "root", "request", "job"))
    if set(inputs) != {"config.yaml", "job_description.json", "test.jsonl"} or any(file_hash(bundle / k) != v for k, v in inputs.items()):
        raise ValueError(f"{job}: submitted files differ from its expected evaluation bundle")
    completed = read(downloaded / "export-manifest.json")
    if (root["id"] != request["parent"] or root["id"] != sent["dataset_id"] or request["operation"] != "teacher" or
            (completed["job_id"], completed["kind"], completed["status"]) != (sent["id"], "teacher-evaluation", "JOB_SUCCESS")):
        raise ValueError(f"{job}: official dataset, job or success receipt mismatch")
    for name in ("config.yaml", "job_description.json"):
        if completed["files"][name] != inputs[name] or file_hash(downloaded / name) != inputs[name]:
            raise ValueError(f"{job}: downloaded job configuration or task differs from submission")
    predictions = downloaded / "predictions.jsonl"
    if file_hash(predictions) != completed["files"][predictions.name]:
        raise ValueError(f"{job}: official prediction export digest differs from the collection receipt")
    return predictions, {"job": job, "job_id": sent["id"], "dataset_id": root["id"],
                         "predictions_sha256": file_hash(predictions), "collection_sha256": file_hash(downloaded / "export-manifest.json")}


def context(run):
    panel = run / "sources/frontier-external/panel"
    audit = run / "audit/amie-external"
    if file_hash(panel / "manifest.jsonl") != MANIFEST_SHA or file_hash(panel / "ATTRIBUTION.txt") != NOTICE_SHA:
        raise ValueError("External source freeze or attribution differs")
    args = argparse.Namespace(lock=audit / "source-lock/lock.json", manifest=audit / "external-test-role.jsonl", inputs=panel / "inputs.jsonl")
    cases, chosen, _ = evaluate.open_lock(args.lock, args.manifest, args.inputs)
    if len(chosen) != len(cases) or {c.case_id for c in chosen} != {r["case_id"] for r in study.read_rows(panel / "manifest.jsonl")}:
        raise ValueError("Source-first lock does not contain precisely the external panel")
    return panel, audit, args, cases, chosen


def teacher(run):
    panel, audit, _, cases, _ = context(run)
    bundle = run / "bundles/amie-teacher"
    native, proof = export(run, "amie-teacher", bundle)
    matched = evaluate.verify_inputs(cases, bundle / "test.jsonl", reference_required=True)
    available = evaluate.predictions(native, matched)
    rows, missing, issues = [], [], Counter()
    for case in cases:
        present = case.case_id in available
        content, finish, _ = available.get(case.case_id, (None, None, None))
        metrics = evaluate.structural(content, case.spans, finish)
        usable = evaluate.admissible(metrics)
        if not usable:
            issues[metrics.get("issue") or "failed structural check"] += 1
        if not metrics["returned"]:
            missing.append(case.numbered)
        rows.append({"case_id": case.case_id, "note_sha256": evaluate.digest(case.note), "exported": present,
                     "candidate_sha256": evaluate.digest(content) if isinstance(content, str) else None,
                     "eligible_for_blinded_grading": usable, "metrics": metrics})
    summary = {"cohort": "exploratory_external_amie", "cases": len(cases), "exported": len(available),
               "returned": sum(r["metrics"]["returned"] for r in rows),
               "eligible_for_blinded_grading": sum(r["eligible_for_blinded_grading"] for r in rows),
               "present_but_unusable": sum(r["metrics"]["returned"] and not r["eligible_for_blinded_grading"] for r in rows),
               "issues": dict(issues), "source_manifest_sha256": MANIFEST_SHA,
               "first_teacher_export": proof, "placeholder_scores_used": False}
    out = audit / "teacher-first"
    study.write_locked(out / "rows.jsonl", study.encoded(rows))
    study.write_locked(out / "summary.json", json_bytes(summary))
    if missing:
        # This is a recoverability check. The first export stays frozen for the paired analysis.
        source = {r["messages"][0]["content"]: r for r in study.read_rows(bundle / "test.jsonl")}
        target = out / "missing-only-dataset"
        for name in ("config.yaml", "job_description.json"):
            study.write_locked(target / name, (bundle / name).read_bytes())
        study.write_locked(target / "test.jsonl", study.encoded([source[key] for key in missing]))
    return summary


def inventory(run, jobs):
    if not jobs or jobs[0] != "amie-inventory" or len(set(jobs)) != len(jobs):
        raise ValueError("Start with the original external inventory, followed by distinct retry jobs in order")
    panel, audit, args, _, chosen = context(run)
    sources, receipts = [], []
    for attempt, job in enumerate(jobs):
        parent = audit / ("source-inventory" if not attempt else f"inventory-retry-{attempt}")
        source, proof = export(run, job, parent / "dataset")
        receipts.append(proof)
        sources.append(source)
    args.inventory_plan = audit / "source-inventory/inventory-plan.json"
    args.export = sources
    prompts, cases = blind.inventory_prompts(chosen)
    _, valid, errors = blind.inventory_results(args.inventory_plan, sources, prompts, cases, file_hash(args.lock))
    summary = {"cohort": "exploratory_external_amie", "locked_cases": len(chosen), "usable": len(valid),
               "missing_or_invalid": len(prompts) - len(valid), "issues": dict(Counter(errors.values())), "exports": receipts}
    with TemporaryDirectory(dir=audit) as tmp:
        args.out = Path(tmp) / "result"
        if len(valid) == len(prompts):
            args.ledger = args.reviewer = args.reviewer_kind = None
            blind.lock_inventory(args)
            copy_locked(args.out, audit / "facts")
            summary["facts"] = read(args.out / "facts-lock.json")["facts"]
            summary["critical_facts"] = read(args.out / "facts-lock.json")["critical_facts"]
            summary["facts_lock_sha256"] = file_hash(args.out / "facts-lock.json")
        else:
            blind.retry_inventory(args)
            attach_notice(args.out / "dataset/job_description.json", (panel / "ATTRIBUTION.txt").read_text(encoding="utf-8"))
            target = audit / f"inventory-retry-{len(jobs)}"
            copy_locked(args.out, target)
            summary["retry_path_relative_to_audit"] = f"{target.name}/dataset"
    study.write_locked(audit / f"inventory-verification-{len(jobs)}.json", json_bytes(summary))
    return summary


def inventory_copy_id(run, jobs):
    """Retain verified native facts across both versions of the transport-level ID instruction."""
    if len(jobs) < 2 or jobs[0] != "amie-inventory" or len(set(jobs)) != len(jobs) or COPY_ID_TASK == blind.INVENTORY_TASK:
        raise ValueError("Provide the two original-rubric attempts followed by any ID-clarified retries")
    panel, audit, args, _, chosen = context(run)
    plan_path = audit / "source-inventory/inventory-plan.json"
    original_plan = read(plan_path)
    prompts, cases = blind.inventory_prompts(chosen)
    if (original_plan["source_lock_sha256"], original_plan["rubric_sha256"], original_plan["prompt_sha256"]) != (
            file_hash(args.lock), evaluate.digest(blind.INVENTORY_TASK), evaluate.digest(evaluate.compact(prompts))):
        raise ValueError("Original source-only inventory plan or payloads differ")
    valid, receipts, origins, errors = {}, [], {}, {}
    for i, job in enumerate(jobs):
        parent = "source-inventory" if i == 0 else "inventory-retry-1" if i == 1 else f"inventory-copy-id-retry-{i}"
        dataset = audit / parent / "dataset"
        pending = {k: p for k, p in prompts.items() if k not in valid}
        expected_task = blind.INVENTORY_TASK if i < 2 else COPY_ID_TASK
        if read(dataset / "job_description.json")["task_description"] != expected_task:
            raise ValueError("Native source-only rubric differs from the intended ID transport version")
        if read(dataset / "config.yaml")["base"]["teacher_model_name"] != original_plan["reviewer"]:
            raise ValueError("Independent source-inventory reviewer changed")
        submitted = []
        for row in study.read_rows(dataset / "test.jsonl"):
            entries = evaluate.messages(row, "messages")
            if len(entries) != 2 or entries[0][0] != "user" or entries[1] != ("assistant", evaluate.compact(blind.PLACEHOLDER)):
                raise ValueError("Invalid native source inventory row")
            submitted.append(entries[0][1])
        if sorted(submitted) != sorted(map(evaluate.compact, pending.values())):
            raise ValueError("Retry did not contain exactly the original unaccepted numbered sources and IDs")
        path, receipt = export(run, job, dataset)

        def inspect(key, verdict):
            blind.requirements(verdict, "review_id facts", "external source inventory")
            return blind.check_facts(cases[key], verdict["facts"])

        checked, errors = blind.native_reviews([path], pending, expected_task, inspect)
        valid.update(checked)
        origins.update({key: receipt["job_id"] for key in checked})
        receipts.append({**receipt, "task_sha256": evaluate.digest(expected_task), "accepted_from_attempt": len(checked)})
    pending = {k: p for k, p in prompts.items() if k not in valid}
    summary = {"cohort": "exploratory_external_amie", "original_rubric_sha256": evaluate.digest(blind.INVENTORY_TASK),
               "clarified_rubric_sha256": evaluate.digest(COPY_ID_TASK), "locked_cases": len(chosen),
               "usable": len(valid), "missing_or_invalid": len(pending), "issues": dict(Counter(errors.values())), "exports": receipts}
    with TemporaryDirectory(dir=audit) as temporary:
        stage = Path(temporary) / "result"
        if pending:
            blind.save_bundle(stage, original_plan["reviewer"], COPY_ID_TASK, pending)
            attach_notice(stage / "dataset/job_description.json", (panel / "ATTRIBUTION.txt").read_text(encoding="utf-8"))
            target = audit / f"inventory-copy-id-retry-{len(jobs)}"
            study.write_locked(stage / "retry-proof.json", json_bytes({**summary, "pending_ids": sorted(pending),
                               "original_plan_sha256": file_hash(plan_path), "test_sha256": file_hash(stage / "dataset/test.jsonl")}))
            copy_locked(stage, target)
            summary["retry_path_relative_to_audit"] = f"{target.name}/dataset"
        else:
            args.ledger = Path(temporary) / "verified-inventory.jsonl"
            args.inventory_plan, args.export = None, []
            args.out, args.reviewer = stage, original_plan["reviewer"]
            args.reviewer_kind = "independent_llm_source_inventory_with_id_copy_clarification"
            study.write_locked(args.ledger, study.encoded([{"case_id": cases[key].case_id, "note_sha256": study.sha(cases[key].note),
                                                           "facts": facts} for key, facts in sorted(valid.items())]))
            blind.lock_inventory(args)
            study.write_locked(stage / "native-inventory-evidence.json", json_bytes({**summary, "accepted_review_id_to_native_job": origins,
                               "reviewed_ledger_sha256": file_hash(args.ledger)}))
            study.write_locked(stage / "verified-inventory.jsonl", args.ledger.read_bytes())
            copy_locked(stage, audit / "facts")
            locked = read(stage / "facts-lock.json")
            summary.update(facts=locked["facts"], critical_facts=locked["critical_facts"], facts_lock_sha256=file_hash(stage / "facts-lock.json"))
    study.write_locked(audit / f"inventory-copy-id-verification-{len(jobs)}.json", json_bytes(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=study.DEFAULT_OUT.parent)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("teacher")
    source = modes.add_parser("inventory")
    source.add_argument("jobs", nargs="*", default=["amie-inventory"])
    corrected = modes.add_parser("inventory-copy-id")
    corrected.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    if args.mode == "teacher":
        results = teacher(args.run)
    elif args.mode == "inventory-copy-id":
        results = inventory_copy_id(args.run, args.jobs)
    else:
        results = inventory(args.run, args.jobs)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
