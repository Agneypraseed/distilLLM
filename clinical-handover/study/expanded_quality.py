"""Validate publication-safe aggregates for the expanded training-label review."""

from hashlib import sha256
import json
import math
import re
from uuid import UUID


BROAD_JUDGE = "openai.gpt-oss-120b"
FOLLOWUP_JUDGE = "Qwen3.8-2.4T-A95B-medium-thinking"
GRADE_STATES = ("accepted", "flagged", "invalid", "missing")
DISPOSITIONS = ("retained", "confirmed_reject", "grader_reject", "quarantined_invalid", "quarantined_missing")
CATEGORIES = ("definite", "uncertain", "no_clear_error")
DIMENSIONS = ("medication_chronology", "experiencer_and_polarity", "timing_and_events", "documentation_and_uncertainty")


def document(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a SHA-256 digest in quality evidence")
    return value


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer count in quality evidence")
    return value


def count_block(raw, fields, *, sparse=False):
    if set(raw) - set(fields) or (not sparse and set(raw) != set(fields)):
        raise ValueError("unexpected count categories in quality evidence")
    return {key: count(raw.get(key, 0)) for key in fields}


def bound_rows(path, expected_digest, expected_rows):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest(expected_digest) or sum(bool(line.strip()) for line in raw.splitlines()) != expected_rows:
        raise ValueError(f"{path.name}: row count or digest differs from the verified training review")


def ordered_subset(parent, child):
    with parent.open("rb") as original, child.open("rb") as selected:
        for row in selected:
            if row.strip() and not any(candidate == row for candidate in original):
                raise ValueError("a quality stage changed, reordered, or reintroduced a training row")


def gate_evidence(path, mode, judge):
    raw = path.read_bytes()
    source = json.loads(raw)
    if source["mode"] != mode or source["judge"] != judge:
        raise ValueError("unexpected native training-label grader or review stage")
    rows = count(source["requested_rows"])
    grades = count_block(source["grader_counts"], GRADE_STATES)
    dispositions = count_block(source["dispositions"], DISPOSITIONS, sparse=True)
    retained = dispositions["retained"]
    rejected = count(source["rejected_rows"])
    if (sum(grades.values()) != rows or sum(dispositions.values()) != rows
            or retained + rejected != rows or retained > grades["accepted"]):
        raise ValueError("grader coverage and training dispositions do not reconcile")
    outputs = {name: digest(source["artifacts_sha256"][name])
               for name in ("accepted.jsonl", "adjudications.jsonl", "verdicts.jsonl")}
    for filename, denominator in (("accepted.jsonl", retained), ("adjudications.jsonl", rejected), ("verdicts.jsonl", rows)):
        bound_rows(path.with_name(filename), outputs[filename], denominator)

    native = {}
    for label, result in source["shards"].items():
        if re.fullmatch(r"semantic-(?:gate|followup)-[0-9]+", label) is None:
            raise ValueError("unexpected production review shard label")
        status = result["status"]
        if status not in ("JOB_SUCCESS", "JOB_FAILURE", "JOB_FAILED", "JOB_CANCELLED", "JOB_CANCELED"):
            raise ValueError("production review still has a nonterminal shard")
        shard = {"job_id": str(UUID(result["distil_job_id"])), "status": status,
                 "requested_rows": count(result["requested_rows"]), "returned_rows": count(result["returned_rows"]),
                 "receipt_sha256": digest(result["receipt_sha256"])}
        if status == "JOB_SUCCESS":
            if result["native_teacher_model"] != judge:
                raise ValueError("native shard settings identify a different grader")
            shard["predictions_sha256"] = digest(result["predictions_sha256"])
            shard["config_sha256"] = digest(result["native_config_sha256"])
        elif shard["returned_rows"]:
            raise ValueError("a failed review shard unexpectedly supplied accepted predictions")
        native[label] = shard
    if (not native or len({job["job_id"] for job in native.values()}) != len(native)
            or sum(job["requested_rows"] for job in native.values()) != rows
            or sum(job["returned_rows"] for job in native.values()) < rows - grades["missing"]):
        raise ValueError("native shard totals do not cover the reported review")
    return {
        "judge": judge, "requested_rows": rows, "retained_rows": retained,
        "excluded_rows": rejected, "grader_counts": grades, "dispositions": dispositions,
        "request_sha256": digest(source["request_sha256"]), "summary_sha256": sha256(raw).hexdigest(),
        "original_pool_sha256": digest(source["training_pool_sha256"]),
        "requested_config_sha256": digest(source["requested_grader_config_sha256"]), "outputs_sha256": outputs,
        "native_shards": native,
    }, source


def reviewed_sample(raw, denominator):
    totals = count_block(raw["counts"], CATEGORIES)
    if count(raw["n"]) != denominator or sum(totals.values()) != denominator:
        raise ValueError("source-text review counts do not match the prespecified sample")
    fraction = totals["definite"] / denominator
    if type(raw["definite_fraction"]) not in (int, float) or not math.isclose(raw["definite_fraction"], fraction, abs_tol=1e-8):
        raise ValueError("confirmed-error fraction differs from its denominator")
    return {"n": denominator, "counts": totals, "definite_fraction": fraction, "packet_sha256": digest(raw["packet_sha256"])}


def residual_evidence(path, assembly, broad, followup):
    raw = path.read_bytes()
    summary = json.loads(raw)
    candidates = count_block(summary["candidates"], (
        "broad_retained", "qwen_retained", "new_confirmed_removed", "reviewed_definite_unique", "already_withheld_by_qwen", "final_retained",
    ))
    if (candidates["broad_retained"] != broad["retained_rows"] or candidates["qwen_retained"] != followup["retained_rows"]
            or candidates["qwen_retained"] - candidates["new_confirmed_removed"] != candidates["final_retained"]):
        raise ValueError("residual review counts do not reconcile with both production gates")
    prospective = reviewed_sample(summary["prospective_40"], 40)
    residual = reviewed_sample(summary["residual_24"], 24)
    overlap, new_reviews = (count(summary[key]) for key in ("overlap_40_and_24", "newly_reviewed_for_24"))
    if overlap + new_reviews != residual["n"]:
        raise ValueError("the residual review's prospective and newly reviewed counts disagree")
    retention = {}
    for key in CATEGORIES:
        row = summary["qwen_retention_on_prospective_40"][key]
        reviewed, retained = count(row["reviewed"]), count(row["retained"])
        dispositions = count_block(row["dispositions"], DISPOSITIONS, sparse=True)
        fraction = retained / reviewed if reviewed else None
        if (reviewed != prospective["counts"][key] or sum(dispositions.values()) != reviewed
                or dispositions["retained"] != retained or (row["fraction"] is None) != (fraction is None)
                or (fraction is not None and not math.isclose(row["fraction"], fraction, abs_tol=1e-8))):
            raise ValueError("prospective Qwen retention does not reconcile with its reviewed-category denominator")
        retention[key] = {"reviewed": reviewed, "retained": retained, "fraction": fraction, "dispositions": dispositions}
    if not max(residual["counts"]["definite"], retention["definite"]["retained"]) <= candidates["new_confirmed_removed"] <= (
        residual["counts"]["definite"] + retention["definite"]["retained"]
    ):
        raise ValueError("confirmed removals do not reconcile with the two residual review samples")
    if (candidates["already_withheld_by_qwen"] != prospective["counts"]["definite"] - retention["definite"]["retained"]
            or candidates["reviewed_definite_unique"] != candidates["already_withheld_by_qwen"] + candidates["new_confirmed_removed"]):
        raise ValueError("confirmed residual errors overlap incorrectly with Qwen exclusions")

    accepted = digest(summary["accepted_sha256"])
    bound_rows(path.with_name("accepted.jsonl"), accepted, candidates["final_retained"])
    expected_input = {"filename": f"{path.parent.name}/accepted.jsonl", "sha256": accepted}
    duplicates = sum(count(n) for n in assembly["novel_duplicates_removed_at_final_merge"].values())
    assembled_rows = count(assembly["novel_selected"])
    if (assembly["input_exports"].count(expected_input) != 1
            or candidates["final_retained"] != assembled_rows + duplicates
            or assembly["novel_distinct_across_exports"] != assembled_rows
            or assembly["arms"]["augmented"]["train"]["rows"] - assembly["arms"]["control"]["train"]["rows"] != assembled_rows):
        raise ValueError("the final training assembly does not use the verified residual-filtered pool")
    recorded_digests = summary["evidence_sha256"]
    evidence = {key: digest(recorded_digests[key]) for key in (
        "first_pass", "broad_accepted", "broad_summary", "qwen_accepted", "qwen_summary", "original_sample",
        "confirmed_status", "prospective_selection", "residual_selection",
    )}
    for category in ("prospective_assessments", "additional_assessments"):
        evidence[category] = [digest(value) for value in recorded_digests[category]]
    return {
        "candidates": candidates, "prospective_40": prospective, "residual_24": residual,
        "qwen_retention_on_prospective_40": retention, "overlap_40_and_24": overlap, "newly_reviewed_for_24": new_reviews,
        "accepted_sha256": accepted, "evidence_sha256": evidence,
        "summary_sha256": sha256(raw).hexdigest(), "actual_training_additions": assembled_rows,
        "removed_at_final_deduplication": duplicates,
    }


def diagnostic_pilot(path, receipt_path):
    source = document(path)
    archive = source["archive"]
    receipt = document(receipt_path)
    cases, responses = count(source["case_count"]), count(source["expected_responses"])
    matrix = {key: count_block(source["dimension_counts"][key], GRADE_STATES) for key in DIMENSIONS}
    categories = {key: count_block(source["calibration"][key], GRADE_STATES) for key in CATEGORIES}
    grades = {key: sum(row[key] for row in matrix.values()) for key in GRADE_STATES}
    returned = count(archive["returned_rows"])
    if (source["judge"] != BROAD_JUDGE or (cases, responses) != (24, 96)
            or any(sum(row.values()) != cases for row in matrix.values())
            or [sum(row.values()) for row in categories.values()] != [14, 4, 6]
            or returned != responses - grades["missing"] or archive["status"] != "JOB_SUCCESS"
            or receipt["status"] != "JOB_SUCCESS" or receipt["job_id"] != archive["job_id"]
            or receipt["rows"] != returned or receipt["sha256"] != archive["predictions_sha256"]
            or sha256(receipt_path.read_bytes()).hexdigest() != archive["receipt_sha256"]):
        raise ValueError("diagnostic pilot counts or Distil receipt do not match the archived review")
    return {
        "scope": "Diagnostic training-label pilot", "used_for_production_selection": False, "judge": BROAD_JUDGE,
        "case_count": cases, "requested_responses": responses, "returned_responses": returned,
        "grade_counts": grades, "dimension_counts": matrix, "calibration_by_source_review": categories,
        "request_sha256": digest(source["request_sha256"]), "summary_sha256": sha256(path.read_bytes()).hexdigest(),
        "distil_job_id": str(UUID(archive["job_id"])), "predictions_sha256": digest(archive["predictions_sha256"]),
        "receipt_sha256": digest(archive["receipt_sha256"]),
    }


def quality_evidence(args, assembly, root):
    broad, broad_raw = gate_evidence(args.broad_review_summary, "full", BROAD_JUDGE)
    followup, followup_raw = gate_evidence(args.followup_review_summary, "followup", FOLLOWUP_JUDGE)
    parent = followup_raw["parent"]
    if (parent["request_sha256"] != broad["request_sha256"] or parent["summary_sha256"] != broad["summary_sha256"]
            or parent["accepted_sha256"] != broad["outputs_sha256"]["accepted.jsonl"]
            or parent["verdicts_sha256"] != broad["outputs_sha256"]["verdicts.jsonl"]
            or parent["adjudications_sha256"] != broad["outputs_sha256"]["adjudications.jsonl"]
            or parent["native_jobs"] != {key: value["job_id"] for key, value in broad["native_shards"].items()}
            or parent["requested_rows"] != broad["requested_rows"] or parent["rejected_rows"] != broad["excluded_rows"]
            or parent["retained_rows"] != broad["retained_rows"] or followup["requested_rows"] != broad["retained_rows"]
            or followup["original_pool_sha256"] != broad["original_pool_sha256"]
            or followup_raw["confirmed_rejections"] != broad_raw["confirmed_rejections"]):
        raise ValueError("the restrictive follow-up does not bind the verified broad gate")
    confirmed = broad_raw["confirmed_rejections"]
    counts = {key: count(confirmed[key]) for key in ("sample_confirmed", "additional_confirmed", "overlap", "total_unique")}
    if (counts["total_unique"] != 34
            or counts["sample_confirmed"] + counts["additional_confirmed"] - counts["overlap"] != counts["total_unique"]):
        raise ValueError("the original source-confirmed exclusion counts do not reconcile")
    if broad["dispositions"]["confirmed_reject"] != counts["total_unique"]:
        raise ValueError("the broad gate did not preserve the source-confirmed exclusions")
    counts["additional_manifest_sha256"] = digest(confirmed["additional_manifest_sha256"])

    initial_path = root / "assembly/glm-production-first-pass/novel-summary.json"
    initial = document(initial_path)
    screen = count_block(initial["counts"], ("export_rows", "exact_duplicate", "held_for_fidelity", "invalid_schema",
                                            "non_placeholder_identifier_in_generated_pair"))
    retained = count(initial["accepted"])
    origin = assembly["novel_generation"]
    if (screen["export_rows"] != retained + sum(value for key, value in screen.items() if key != "export_rows")
            or screen["export_rows"] != origin["export_rows"] or initial["generation_job_id"] != origin["generation_job_id"]
            or retained != broad["requested_rows"]):
        raise ValueError("initial generation screening does not reconcile with the reviewed and assembled pool")
    bound_rows(initial_path.with_name("accepted.jsonl"), broad["original_pool_sha256"], retained)
    residual = residual_evidence(args.quality_summary, assembly, broad, followup)
    parents = {
        "first_pass": broad["original_pool_sha256"], "broad_accepted": broad["outputs_sha256"]["accepted.jsonl"],
        "broad_summary": broad["summary_sha256"], "qwen_accepted": followup["outputs_sha256"]["accepted.jsonl"],
        "qwen_summary": followup["summary_sha256"], "confirmed_status": counts["additional_manifest_sha256"],
        "original_sample": sha256((root / "qa/production-sample/review.jsonl").read_bytes()).hexdigest(),
    }
    if any(residual["evidence_sha256"][stage] != expected for stage, expected in parents.items()):
        raise ValueError("residual evidence differs from the original and reviewed training pools")
    accepted_paths = [path.with_name("accepted.jsonl") for path in (
        initial_path, args.broad_review_summary, args.followup_review_summary, args.quality_summary,
    )]
    for ancestor, descendant in zip(accepted_paths, accepted_paths[1:]):
        ordered_subset(ancestor, descendant)
    return {
        "initial_generation_screen": {"generation_job_id": str(UUID(initial["generation_job_id"])),
                                      "counts": screen, "retained_rows": retained,
                                      "summary_sha256": sha256(initial_path.read_bytes()).hexdigest()},
        "broad_gate": broad, "restrictive_followup": followup, "prior_confirmed_rejections": counts,
        "residual_source_review": residual,
        "diagnostic_pilot": diagnostic_pilot(args.dimension_pilot_summary, root / "collected/dimension-preview.json"),
    }
