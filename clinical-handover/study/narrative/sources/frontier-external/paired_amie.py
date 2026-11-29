"""Blind first responses from the external teacher and the source-ranked offline winner."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_evaluation import MANIFEST_SHA, attach_notice, blind, copy_locked, evaluate, file_hash, study
from review_amie import context, export, json_bytes, read, teacher


TEACHER, STUDENT = "GLM-High-first", "offline-student-first"
REVIEWER = "moonshotai.kimi-k3.1-pro"


def first_response_rows(cases, results):
    rows, counts = [], Counter()
    for case, row in zip(cases, results, strict=True):
        if (row["case_id"], row["source_type"], row["note_sha256"]) != (case.case_id, case.source_type, study.sha(case.note)):
            raise ValueError("Local batch used a different case, input or order")
        if row["normalized_for_inference"] is not False:
            raise ValueError(f"{case.case_id}: local inference changed its source text")
        attempts = row["attempts"]
        if not isinstance(attempts, list) or len(attempts) > 2 or row["status"] not in ("displayable", "failed"):
            raise ValueError(f"{case.case_id}: unexpected offline attempt record")
        counts[row["status"]] += 1
        counts["automatic_revisions"] += len(attempts) == 2
        first = attempts[0] if attempts else {}
        if attempts:
            if (first.get("system_content_sha256"), first.get("user_content_sha256")) != (
                    study.sha(evaluate.SYSTEM_PROMPT), study.sha(case.numbered)):
                raise ValueError(f"{case.case_id}: initial CPU wire prompt differs from the frozen teacher task and source")
            counts["verified_first_prompt"] += 1
        text = first.get("content") if first.get("http_status") == 200 else None
        if text is not None and not isinstance(text, str):
            raise ValueError(f"{case.case_id}: invalid raw content")
        rows.append({"prompt": [{"role": "system", "content": evaluate.SYSTEM_PROMPT}, {"role": "user", "content": case.numbered}],
                     "completion": {"role": "assistant", "content": '{"unlabeled":true}'},
                     "prediction": {"role": "assistant", "content": text}, "finish_reason": first.get("finish_reason")})
    return rows, counts


def bind_winner(args):
    native, artifact = read(args.cloud_export), read(args.artifact / "export-manifest.json")
    job = artifact["distil_job_id"]
    scale_selection = getattr(args, "scale_selection", None)
    if scale_selection:
        selection = read(scale_selection)
        chosen = selection["winner"]
        winner, size, arm = chosen["model"], chosen["train_rows"], chosen["arm"]
        holdout = args.run / "scaling/holdout"
        if (winner not in evaluate.RANKED_STUDENTS or type(size) is not int or size not in (3000, 7000, 10000) or
                arm != f'scale-{size}-{winner.lower().replace(".", "p")}' or chosen["job_id"] != job or
                selection["source_lock_sha256"] != file_hash(holdout / "blind-lock/lock.json") or
                selection["facts_lock_sha256"] != file_hash(holdout / "facts/facts-lock.json")):
            raise ValueError("Scaled winner, training size, job or fresh source-first selection lock differs")
        archive = args.run / "downloads" / arm
        if (file_hash(archive / "export-manifest.json") != file_hash(args.cloud_export) or
                file_hash(archive / "predictions.jsonl") != chosen["prediction_export_sha256"] or
                read(args.run / "receipts" / (arm + "-job.json"))["id"] != job or
                evaluate.config_fields(archive / "config.yaml", "base", ["student_model_name"])["student_model_name"] != winner):
            raise ValueError("Scaled result differs from the measured native student archive")
        export_sha = chosen["prediction_export_sha256"]
        ranking_proof = {"scale_selection_sha256": file_hash(scale_selection), "scale_arm": arm, "train_rows": size,
                         "scale_source_lock_sha256": selection["source_lock_sha256"], "scale_facts_lock_sha256": selection["facts_lock_sha256"]}
    else:
        original = read(args.primary_results)
        ranking = original["student_selection"]["ranking"]
        if not ranking or original["source_lock_sha256"] != file_hash(args.run / "audit/source-lock/lock.json"):
            raise ValueError("Primary source-ranked winner is not yet bound")
        winner = ranking[0]
        export_sha = original["arms"][winner]["prediction_export_sha256"]
        ranking_proof = {"primary_ranking_sha256": file_hash(args.primary_results)}
    if (artifact["base_repo"] != f"Qwen/{winner}" or (native["job_id"], native["kind"], native["status"]) != (job, "slm", "JOB_SUCCESS") or
            native["files"]["predictions.jsonl"] != export_sha):
        raise ValueError("Source-ranked model selection and measured checkpoint do not match")
    descriptor, model = args.artifact / "job_description.json", args.artifact / "narrative-Q4_K_M.gguf"
    if (model.name != artifact["model"]["filename"] or model.stat().st_size != artifact["model"]["bytes"] or
            file_hash(model) != artifact["model"]["sha256"] or file_hash(descriptor) != artifact["job_description_sha256"] or
            read(descriptor)["task_description"] != evaluate.SYSTEM_PROMPT):
        raise ValueError("Q4 artifact, descriptor or system string mismatch")
    summary = read(args.batch.with_suffix(args.batch.suffix + ".summary.json"))
    if ((summary["distil_job_id"], summary["model_sha256"], summary["job_description_sha256"]) !=
            (job, artifact["model"]["sha256"], artifact["job_description_sha256"]) or
            (summary["input_sha256"], summary["output_sha256"], summary["rows"]) != (MANIFEST_SHA, file_hash(args.batch), 20)):
        raise ValueError("Offline server batch differs from frozen notes, checkpoint or raw outputs")
    return summary, {"architecture": winner, "distil_job_id": job, "q4_sha256": artifact["model"]["sha256"],
                     "q4_bytes": artifact["model"]["bytes"], "raw_local_batch_sha256": file_hash(args.batch),
                     "cpu_batch_receipt_sha256": file_hash(args.batch.with_suffix(args.batch.suffix + ".summary.json")),
                     **ranking_proof, "cloud_model_export_sha256": file_hash(args.cloud_export)}


def pack(args):
    panel, audit, lock_args, cases, chosen = context(args.run)
    first = teacher(args.run)["first_teacher_export"]
    native = args.run / "downloads/amie-teacher/predictions.jsonl"
    summary, proof = bind_winner(args)
    rows, counts = first_response_rows(cases, study.read_rows(args.batch))
    if any(counts[key] != summary[key] for key in ("displayable", "failed")):
        raise ValueError("Local result counts differ from the batch receipt")
    transport = audit / "offline-first/native-shaped-predictions.jsonl"
    study.write_locked(transport, study.encoded(rows))
    proof.update(automatic_revisions_excluded=counts["automatic_revisions"], app_displayable_any_attempt=counts["displayable"],
                 first_prompt_hashes_matched=counts["verified_first_prompt"],
                 local_adapter_sha256=file_hash(transport), transport="Derived from raw CPU logs for rubric compatibility")
    study.write_locked(transport.parent / "lineage.json", json_bytes(proof))
    facts = audit / "facts/facts-lock.json"
    out = audit / "paired-grading"
    plan_path = out / "private-review-plan.json"
    if not plan_path.exists():
        if out.exists():
            raise ValueError("The existing blinded directory lacks its original private plan")
        lock_args.facts_lock = facts
        lock_args.references = args.run / "bundles/amie-teacher/test.jsonl"
        lock_args.arm = [f"{TEACHER}={native}", f"{STUDENT}={transport}"]
        lock_args.teacher_first = f"{TEACHER}={first['predictions_sha256']}"
        lock_args.reviewer = REVIEWER
        with TemporaryDirectory(dir=audit) as temporary:
            lock_args.out = Path(temporary) / "blind"
            blind.pack_grades(lock_args)
            if (lock_args.out / "dataset").is_dir():
                attach_notice(lock_args.out / "dataset/job_description.json", (panel / "ATTRIBUTION.txt").read_text(encoding="utf-8"))
            # Commit the random masking nonce and its exact requests together.
            try:
                lock_args.out.rename(out)
            except FileExistsError:
                if not plan_path.is_file():
                    raise
    fixed, _ = blind.read_inventory(facts, chosen, file_hash(lock_args.lock))
    plan = blind.grading_plan(plan_path, chosen, file_hash(lock_args.lock), file_hash(facts), fixed)
    if (plan["exports"][TEACHER]["prediction_export_sha256"] != first["predictions_sha256"] or
            plan["exports"][STUDENT]["prediction_export_sha256"] != file_hash(transport)):
        raise ValueError("Frozen masked comparisons identify different first responses")
    return {"rows_requested": len(plan["prompts"]), "locked_model_note_pairs": len(plan["cases"]), "source_notes": len(chosen),
            "student": proof, "private_plan_sha256": file_hash(plan_path), "dataset": str(out / "dataset")}


def collect(run, jobs):
    if not jobs or len(set(jobs)) != len(jobs):
        raise ValueError("Supply the external grading job and any distinct retries in effective order")
    panel, audit, args, _, chosen = context(run)
    args.plan = audit / "paired-grading/private-review-plan.json"
    args.facts_lock = audit / "facts/facts-lock.json"
    fixed, _ = blind.read_inventory(args.facts_lock, chosen, file_hash(args.lock))
    plan = blind.grading_plan(args.plan, chosen, file_hash(args.lock), file_hash(args.facts_lock), fixed)
    args.export = []
    proofs = []
    for index, job in enumerate(jobs):
        bundle = audit / ("paired-grading" if not index else f"grades-retry-{index}") / "dataset"
        path, proof = export(run, job, bundle)
        args.export.append(path)
        proofs.append(proof)
    prompts = plan["prompts"]
    verified, errors = blind.native_reviews(args.export, prompts, blind.GRADE_TASK, lambda key, grade: blind.check_grade(prompts[key], grade))
    summary = {"scope": "exploratory_20_simulated_histories", "locked_notes": len(chosen), "requested_grades": len(prompts),
               "usable_grades": len(verified), "grading_issues": dict(Counter(errors.values())), "verified_exports": proofs}
    with TemporaryDirectory(dir=audit) as temporary:
        args.out = Path(temporary) / "result"
        if len(verified) < len(prompts):
            blind.retry_grades(args)
            attach_notice(args.out / "dataset/job_description.json", (panel / "ATTRIBUTION.txt").read_text(encoding="utf-8"))
            target = audit / f"grades-retry-{len(jobs)}"
            copy_locked(args.out, target)
            summary["retry_dataset"] = str(target / "dataset")
        else:
            args.compare = [f"{TEACHER}={STUDENT}"]
            blind.aggregate(args)
            final = read(args.out / "audit-summary.json")
            records = study.read_rows(args.out / "audit-details.jsonl")
            labels = {r["case_id"]: r for r in study.read_rows(panel / "manifest.jsonl")}
            by_case = defaultdict(dict)
            for row in records:
                by_case[row["case_id"]][row["arm"]] = row
            example = None
            for field in ("clinical_pass", "source_grounded_pass"):
                different = [key for key, arms in by_case.items() if all(r["state"] == "adjudicated" for r in arms.values())
                             and arms[TEACHER][field] != arms[STUDENT][field]]
                if different:
                    key = min(different, key=lambda value: study.sha("amie-external-example-v1/" + value))
                    example = {"case_id": key, "note_sha256": labels[key]["note_sha256"], "divergent_outcome": field}
                    break
            strata = {}
            for dimension in ("locale", "slice"):
                groups = defaultdict(lambda: defaultdict(dict))
                for row in records:
                    groups[labels[row["case_id"]][dimension]][row["arm"]][row["case_id"]] = row
                strata[dimension] = {key: {"paired": blind.pairs(arms[TEACHER], arms[STUDENT]),
                                           "source_grounded_passes": {name: sum(r["source_grounded_pass"] is True for r in vals.values())
                                                                      for name, vals in arms.items()}} for key, arms in sorted(groups.items())}
            summary.update(arms=final["arms"], paired=final["paired"], by_stratum=strata, reviewer=plan["reviewer"],
                           inventory=final["inventory"], winner=read(audit / "offline-first/lineage.json"),
                           example_for_source_check=example,
                           grade_plan_sha256=file_hash(args.plan), source_lock_sha256=file_hash(args.lock),
                           first_teacher=read(audit / "teacher-first/summary.json")["first_teacher_export"])
            copy_locked(args.out, audit / "paired-final")
    study.write_locked(audit / f"grade-verification-{len(jobs)}.json", json_bytes(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=study.DEFAULT_OUT.parent)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("pack")
    for arg in ("batch", "artifact", "cloud-export"):
        prepare.add_argument(f"--{arg}", type=Path, required=True)
    selection = prepare.add_mutually_exclusive_group(required=True)
    selection.add_argument("--scale-selection", type=Path, help="Final six-student ranking on the independent scaling test")
    selection.add_argument("--primary-results", type=Path, help="Original 3,000-row study ranking for historical replay")
    report = modes.add_parser("collect")
    report.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    print(json.dumps(pack(args) if args.mode == "pack" else collect(args.run, args.jobs), indent=2))


if __name__ == "__main__":
    main()
