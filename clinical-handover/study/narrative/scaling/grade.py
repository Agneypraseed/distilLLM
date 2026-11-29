"""Package and verify the matched, blinded source-first scale audit without model calls."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from holdout import ATTRIBUTION, REVIEWER, blind, data, evaluate as ev, json_bytes
from holdout_references import export
from results import DEFAULT_RUN, HIGH, SIZES, STUDENTS, TEACHER, tag


TEACHER_SHA = "243538e62c806cf1c55a7bcd6a56b1bded90afc02084c01cc9d05a83ecda4abf"
LOCK_SHA = "6f8f42cc620d35722560671270c01cce0e75a76c150273bf5b271204927d0812"
FACTS_SHA = "c801cb4127b6ab3d2bce8b5f92cd41bcfdf97f0f1c74716aa7d7c3cb5df4aff9"
TEST_SHA = "1b825577c3a068e3d29c2dc631a695511c665fca7111fa28076ab591c8a891d7"
BASE_GRADE_SHA = "e7b717d1526b2daa83b32f5d4d0b6663c05d764d79eb466ee386a7850bb4bcd8"
FORMAT_GRADE_SHA = "66fa1c63ba50b1299366203ce015fe87a24706b2dba16256623d80784e1d94cb"
MIN_ORIGINAL_ATTEMPTS = 5
FAILURE = {"JOB_FAILED", "JOB_FAILURE", "JOB_CANCELED", "JOB_CANCELLED"}


def context(run):
    if (ev.digest(blind.GRADE_TASK), ev.digest(blind.CITATION_FORMAT_TASK)) != (BASE_GRADE_SHA, FORMAT_GRADE_SHA):
        raise ValueError("The fixed clinical rubric or consistency reminder changed")
    scale = run / "scaling"
    measured = scale / "measured/native.json"
    result = ev.read_json(measured)
    holdout = scale / "holdout"
    args = SimpleNamespace(lock=holdout / "blind-lock/lock.json", facts_lock=holdout / "facts/facts-lock.json",
                           inputs=holdout / "inputs.jsonl", manifest=holdout / "manifest.jsonl", references=holdout / "reference-final/test.jsonl",
                           teacher_first=f"{TEACHER}={TEACHER_SHA}", reviewer=REVIEWER, verify_native_grades=True)
    models, records = result["finalists"], result["records"]
    if (len(models) != 2 or len(set(models)) != 2 or not set(models) <= set(STUDENTS) or
            (result["test_notes"], result["audit_notes"], result["teacher_arm"]) != (100, 60, TEACHER) or
            (result["source_lock_sha256"], result["references_sha256"]) != (LOCK_SHA, TEST_SHA) or
            (ev.file_sha(args.lock), ev.file_sha(args.facts_lock), ev.file_sha(args.references)) != (LOCK_SHA, FACTS_SHA, TEST_SHA) or
            ev.file_sha(measured.with_name("measure-summary.json")) != result["measure_summary_sha256"]):
        raise ValueError("Fresh source lock, facts, references or both finalist architectures differ")
    students = {tag(model, size): (model, size) for model in models for size in SIZES}
    if (set(records) != set(students) | {TEACHER} or len({r["job_id"] for r in records.values()}) != 7 or
            records[TEACHER]["prediction_export_sha256"] != TEACHER_SHA):
        raise ValueError("Expected all six distinct native trials and the prespecified High teacher archive")
    args.arm = []
    for name, row in records.items():
        directory = run / "downloads" / name
        source = directory / "predictions.jsonl"
        native = ev.read_json(directory / "export-manifest.json")
        expected_model, expected_size = students.get(name, (HIGH, None))
        if (row["model"], row["train_rows"]) != (expected_model, expected_size):
            raise ValueError(f"{name}: wrong trial size or base model")
        if (row["arm"] != name or row["prediction_export_sha256"] != ev.file_sha(source) or
                native["files"]["predictions.jsonl"] != row["prediction_export_sha256"] or
                (native["job_id"], native["status"], native["kind"]) != (row["job_id"], "JOB_SUCCESS", "slm" if name in students else "teacher-evaluation")):
            raise ValueError(f"{name}: measured record or archived prediction file differs")
        args.arm.append(f"{name}={source}")
    args.compare = [f"{left}={right}" for left, right in combinations(records, 2)]
    return args, records, ev.file_sha(measured)


def notice(directory):
    path = directory / "job_description.json"
    description = ev.read_json(path)
    description["synthetic_data_generation_instructions"] = ATTRIBUTION
    path.write_bytes(json_bytes(description))


def commit_directory(stage, destination):
    try:
        stage.rename(destination)
    except FileExistsError:
        if not destination.is_dir():
            raise


def packet(run, args, records, measured_sha, size, *, create):
    root = run / "scaling/audit"
    root.mkdir(parents=True, exist_ok=True)
    package = root / "masked"
    args.plan = package / "private-review-plan.json"
    if create and not package.exists():
        if not 1 <= size <= 420:
            raise ValueError("Grade shard size must be between 1 and 420")
        with TemporaryDirectory(dir=root) as temp:
            args.out = Path(temp) / "masked"
            blind.pack_grades(args)
            notice(args.out / "dataset")
            ev.write_json(args.out / "binding.json", {"native_sha256": measured_sha, "shard_size": size,
                          "plan_sha256": ev.file_sha(args.out / "private-review-plan.json")})
            commit_directory(args.out, package)
    binding = ev.read_json(package / "binding.json")
    if (binding["native_sha256"], binding["plan_sha256"]) != (measured_sha, ev.file_sha(args.plan)) or create and size != binding["shard_size"]:
        raise ValueError("The original mask, native measurement or locked shard size changed")
    _, chosen, _ = ev.open_lock(args.lock, args.manifest, args.inputs)
    fixed, _ = blind.read_inventory(args.facts_lock, chosen, LOCK_SHA)
    plan = blind.grading_plan(args.plan, chosen, LOCK_SHA, FACTS_SHA, fixed)
    if (plan["references_sha256"] != TEST_SHA or plan["reviewer"] != REVIEWER or plan["fixed_teacher_export"] != args.teacher_first or
            len(plan["cases"]) != 420 or {k:v["prediction_export_sha256"] for k,v in plan["exports"].items()} !=
            {k:v["prediction_export_sha256"] for k,v in records.items()} or ev.file_sha(package / "dataset/test.jsonl") != plan["test_sha256"]):
        raise ValueError("The masked cases no longer match all seven measured arms")
    return root, plan, binding


def round_datasets(root, number, prompts, binding, format_cases):
    directory = root / f"round-{number:02d}"
    size = binding["shard_size"]
    plan, tasks = {}, {}
    for keys, task in ((set(prompts) - set(format_cases), blind.GRADE_TASK), (set(format_cases), blind.CITATION_FORMAT_TASK)):
        ids = sorted(keys)
        for start in range(0, len(ids), size):
            name = f"scale-grade-r{number:02d}-s{len(plan) + 1:02d}"
            plan[name] = ids[start:start + size]
            tasks[name] = task
    stamp = {"round": number, "plan_sha256": binding["plan_sha256"], "shards": plan}
    if format_cases:
        evidence = data.encoded(format_cases[key] for key in sorted(format_cases))
        stamp.update(rubrics={name:ev.digest(task) for name, task in tasks.items()},
                     format_version=blind.CITATION_FORMAT_VERSION, private_format_eligibility_sha256=ev.digest(evidence))
    if not directory.exists():
        with TemporaryDirectory(dir=root) as temp:
            stage = Path(temp) / "round"
            for name, keys in plan.items():
                blind.save_bundle(stage / name, REVIEWER, tasks[name], {k:prompts[k] for k in keys})
                notice(stage / name / "dataset")
            if format_cases:
                data.write_locked(stage / "private-format-eligibility.jsonl", evidence)
            ev.write_json(stage / "round.json", stamp)
            commit_directory(stage, directory)
    if ev.read_json(directory / "round.json") != stamp:
        raise ValueError("Round no longer contains the complete pending mask")
    if format_cases and (directory / "private-format-eligibility.jsonl").read_bytes() != evidence:
        raise ValueError("Consistency remedy no longer matches the original returned attempts")
    for name, keys in plan.items():
        bundle = directory / name / "dataset"
        descriptor = ev.read_json(bundle / "job_description.json")
        if (descriptor["task_description"] != tasks[name] or descriptor.get("synthetic_data_generation_instructions") != ATTRIBUTION or
                ev.config_fields(bundle / "config.yaml", "base", ["teacher_model_name"])["teacher_model_name"] != REVIEWER):
            raise ValueError(f"{name}: independent rubric, source notice or reviewer changed")
        expected = [[("user", ev.compact(prompts[k])), ("assistant", ev.compact(blind.PLACEHOLDER))] for k in keys]
        if [ev.messages(r, "messages") for r in ev.read_rows(bundle / "test.jsonl")] != expected:
            raise ValueError(f"{name}: reviewer input differs from the frozen original pairs")
    return directory, plan, tasks


def failed(run, name, dataset):
    receipts = run / "receipts"
    terminal = receipts / f"{name}-terminal.json"
    if not terminal.exists():
        return None
    end = ev.read_json(terminal)
    sent, request, original, supplied = (ev.read_json(receipts / f"{name}-{suffix}.json") for suffix in ("job", "request", "root", "inputs"))
    if (end["status"] not in FAILURE or end["job_id"] != sent["id"] or sent["dataset_id"] != original["id"] or
            request != {"operation":"teacher", "parent":original["id"]} or supplied != {p.name:ev.file_sha(p) for p in dataset.iterdir() if p.is_file()}):
        raise ValueError(f"{name}: upstream failure lacks a matching dataset and terminal receipt")
    return {"job":name, "job_id":sent["id"], "terminal":end["status"], "valid":0}


def grade(run, action, size):
    args, records, measured_sha = context(run)
    root, plan, binding = packet(run, args, records, measured_sha, size, create=action == "pack")
    remaining = dict(plan["prompts"])
    paths, receipts, format_exports = [], [], []
    original_counts, last_error, attempts = Counter(), {}, {}
    reminded, late = {}, {}
    number = 1
    while remaining:
        qualified = {}
        for key in remaining:
            if key not in reminded and original_counts[key] >= MIN_ORIGINAL_ATTEMPTS and last_error.get(key) == blind.CITATION_CONSISTENCY_ERROR:
                row = plan["cases"][key]
                qualified[key] = {"review_id":key, "case_id":row["case_id"], "arm":row["arm"], "note_sha256":row["note_sha256"],
                                  "candidate_sha256":row["candidate_sha256"], "verified_original_appearances":original_counts[key],
                                  "latest_validation_error":last_error[key], "attempts":list(attempts[key])}
        eligible = {} if reminded else qualified
        late = qualified if reminded else {}
        outstanding = {key:prompt for key, prompt in remaining.items() if key not in reminded and key not in late}
        if not outstanding:
            break
        directory, shards, tasks = round_datasets(root, number, outstanding, binding, eligible)
        for key in eligible:
            reminded[key] = {**eligible[key], "round":number, "status":"awaiting"}
        public_status = {"round": number, "locked_pairs": len(plan["cases"]), "requested_this_round": len(outstanding),
                         "immutable_plan_sha256": binding["plan_sha256"], "quality_dir": str(directory), "jobs": list(shards)}
        if eligible or reminded:
            public_status.update(consistency_reminders_this_round=len(eligible), held_unresolved=len(remaining)-len(outstanding))
        if action == "pack":
            return public_status
        awaiting = []
        for name, keys in shards.items():
            dataset = directory / name / "dataset"
            reminder = tasks[name] == blind.CITATION_FORMAT_TASK
            mode = blind.CITATION_FORMAT_VERSION if reminder else blind.GRADE_TRANSPORT_VERSION
            if not (run / "downloads" / name / "export-manifest.json").exists():
                failure = failed(run, name, dataset)
                if failure is None:
                    awaiting.append(name)
                else:
                    receipts.append({**failure, "mode":mode, "rubric_sha256":ev.digest(tasks[name])})
                    for key in keys:
                        last_error[key] = None
                        if reminder:
                            reminded[key].update(status="unresolved", job_id=failure["job_id"], diagnostic=failure["terminal"])
                continue
            path, proof = export(run, name, dataset)
            subset = {k:remaining[k] for k in keys}
            appeared = Counter()
            valid, errors = blind.native_reviews([path], subset, blind.GRADE_TASK, lambda k,v:blind.check_grade(subset[k], v),
                                                format_exports=[path] if reminder else [], attempt_counts=appeared)
            paths.append(path)
            if reminder:
                format_exports.append(path)
            else:
                original_counts.update(appeared)
            receipts.append({**proof, "mode":mode, "rubric_sha256":ev.digest(tasks[name]), "valid":len(valid),
                             "unresolved":len(keys)-len(valid), "invalid_reasons":dict(Counter(errors.values()))})
            for key in keys:
                if reminder:
                    reminded[key].update(job_id=proof["job_id"], predictions_sha256=proof["predictions_sha256"],
                                         status="accepted" if key in valid else "unresolved",
                                         diagnostic=None if key in valid else errors.get(key, "missing exported verdict"))
                elif key not in valid:
                    last_error[key] = errors.get(key)
                    attempts.setdefault(key, []).append({"round":number, "job_id":proof["job_id"], "predictions_sha256":proof["predictions_sha256"],
                                                        "returned":bool(appeared[key]), "diagnostic":last_error[key]})
            for k in valid:
                del remaining[k]
        if awaiting:
            return {**public_status, "awaiting": awaiting}
        number += 1
    if reminded:
        evidence_path = root / "private-format-outcomes.jsonl"
        data.write_locked(evidence_path, data.encoded(reminded[key] for key in sorted(reminded)))
    if late:
        late_path = root / "private-late-format-holds.jsonl"
        data.write_locked(late_path, data.encoded(late[key] for key in sorted(late)))
    recovery = {"original_rubric_sha256":BASE_GRADE_SHA, "reminder_rubric_sha256":FORMAT_GRADE_SHA,
                "min_verified_original_appearances":MIN_ORIGINAL_ATTEMPTS, "pairs_sent_reminder":len(reminded),
                "accepted_after_reminder":sum(row["status"] == "accepted" for row in reminded.values()),
                "unresolved_after_reminder":sum(row["status"] == "unresolved" for row in reminded.values()),
                "newly_qualified_after_reminder_round":len(late), "private_late_holds_sha256":ev.file_sha(late_path) if late else None,
                "private_outcomes_sha256":ev.file_sha(evidence_path) if reminded else None}
    if remaining:
        if set(remaining) != set(late) | {key for key,row in reminded.items() if row["status"] == "unresolved"}:
            raise ValueError("A pending case lacks an active retry or a documented final format failure")
        status = {"status":"review_required", "locked_pairs":420, "requested_grades":len(plan["prompts"]),
                  "verified_grades":len(plan["prompts"])-len(remaining), "format_recovery":recovery}
        data.write_locked(root / "format-reminder-review-required.json", json_bytes(status))
        return status
    args.export = [path for path in paths if path not in format_exports]
    args.format_export = format_exports
    with TemporaryDirectory(dir=root) as temp:
        args.out = Path(temp) / "final"
        blind.aggregate(args)
        result = ev.read_json(args.out / "audit-summary.json")
        if result["valid_grades"] != len(plan["prompts"]) or any(item["notes"] != 60 or item["unresolved"] for item in result["arms"].values()):
            raise ValueError("The final audit has an unverified source/candidate verdict")
        if reminded and result["citation_format_reminder"]["usable"] != recovery["accepted_after_reminder"]:
            raise ValueError("The shared grader and per-shard source ledger disagree on recovered verdicts")
        # The shared aggregator's architecture-only ranking belongs to the earlier four-student study.
        result.pop("student_selection")
        result.update(native_measurement_sha256=measured_sha, grade_rounds=number-1, grade_jobs=receipts, format_recovery=recovery,
                      selection_method="scaling/results.py rank on the six matched trials")
        ev.write_json(args.out / "audit-summary.json", result)
        final = root / "final"
        for path in sorted(args.out.iterdir()):
            data.write_locked(final / path.name, path.read_bytes())
    return {"status":"complete", "locked_pairs":420, "requested_grades":result["requested_grades"], "valid_grades":result["valid_grades"],
            "rounds":number-1, "summary":str(final / "audit-summary.json"), "summary_sha256":ev.file_sha(final / "audit-summary.json")}


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("action", choices=("pack", "collect"))
    cmd.add_argument("--run", type=Path, default=DEFAULT_RUN)
    cmd.add_argument("--shard-size", type=int, default=96, help="Maximum requests in each native job at initial masking")
    options = cmd.parse_args()
    print(ev.compact(grade(options.run, options.action, options.shard_size)))
