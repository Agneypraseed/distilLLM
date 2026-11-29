"""Render figures from validated narrative audit results or archived training logs."""

import argparse
from ast import literal_eval
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
import re
from types import SimpleNamespace
from uuid import UUID

import matplotlib

from blind import DISTINCTIONS
from evaluate import (
    DISTIL_METRICS, RANKED_STUDENTS, admissible, compact, config_fields, digest, file_sha, load_cases, messages,
    new_directory, open_lock, parse_assignments, predictions, read_json, read_rows, strict_object, structural,
    user_message, verify_inputs, write_json,
)
from reference_repair import restore_dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from report import save_svg  # noqa: E402
from training_loss import RECORD, extract  # noqa: E402

COLORS = ("#184969", "#00756d", "#945222", "#684c88", "#476743", "#526b79")
LINES = ("-", "--", "-.", ":")
SOURCE_LABELS = {
    "mts_dialog": "MTS Dialog",
    "synthetic_hospital": "Synthetic Hospital",
    "synthea_native": "Synthea",
    "meddeid": "MedDeID",
    "simsum": "SimSUM",
    "aci_bench": "ACI-Bench",
}
MODEL_LABELS = {"teacher-first": "GLM 5.3 High Thinking", "scale-teacher": "GLM 5.3 High Thinking"}
ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")
WORKER_INTERRUPTION = re.compile(
    rb"(?m)^(?:\x1b\[[0-9;]*m)*The job cluster is preempted or failed\.(?:\x1b\[[0-9;]*m)*[ \t]*\r?(?:\n|$)"
)
LABEL_BUILD = re.compile(r"Building labels for train dataset:\s*100%[^\r\n]*?\|\s*([0-9,]+)/([0-9,]+)", re.I)
ROW_OBSERVATIONS = {
    "explicit_post_tokenization_training_rows": re.compile(
        r"\b(?:post[- ]tokenization train(?:ing)? (?:rows|examples|samples)|train(?:ing)? (?:rows|examples|samples) after tokenization)\s*[:=]\s*([0-9,]+)", re.I),
    "explicit_truncated_training_rows": re.compile(
        r"\b(?:truncated\s+([0-9,]+)\s+train(?:ing)? (?:rows|examples|samples)|truncated train(?:ing)? (?:rows|examples|samples)\s*[:=]\s*([0-9,]+))", re.I),
    "explicit_filtered_training_rows": re.compile(
        r"\b(?:filtered\s+([0-9,]+)\s+train(?:ing)? (?:rows|examples|samples)|filtered train(?:ing)? (?:rows|examples|samples)\s*[:=]\s*([0-9,]+))", re.I),
}


def figure_settings(salt):
    return {"svg.hashsalt": salt, "svg.fonttype": "none", "axes.spines.top": False,
            "axes.spines.right": False, "font.size": 10.5}


def plot_audit(args):
    data = read_json(args.summary)
    notes = data["source_notes"]
    labels = list(args.arm or data["arms"])
    if len(labels) != len(set(labels)) or not labels or type(notes) is not int or notes < 1:
        raise ValueError("expected named arms with a positive, shared locked sample size")
    rows = [data["arms"][name] for name in labels]
    passed = [row["source_grounded_passes"] for row in rows]
    unresolved = [row["unresolved"] for row in rows]
    for row, count, missing in zip(rows, passed, unresolved, strict=True):
        states = row["state_counts"]
        if (row["notes"] != notes or row["strict_full_denominator"] != notes or
            sum(states.values()) != notes or states.get("unadjudicated", 0) != missing or
            not 0 <= count <= states.get("adjudicated", 0)):
            raise ValueError("an audit arm differs from the shared cohort or observed pass counts")
    new_directory(args.out)
    with plt.rc_context(figure_settings("grounded-narrative-independent-audit")):
        fig, ax = plt.subplots(figsize=(8.4, max(3.2, .45 * len(labels) + 2)), layout="constrained")
        display = [MODEL_LABELS.get(name, name) for name in labels]
        ax.barh(display, passed, color="#00756d", label="Demonstrated passes")
        if any(unresolved):
            ax.barh(display, unresolved, left=passed, facecolor="white", edgecolor="#684c88",
                    linewidth=1.25, hatch="///", label="Unresolved grades")
        for y, (count, missing) in enumerate(zip(passed, unresolved, strict=True)):
            ax.annotate(f"{count}/{notes}" + (f"  ·  {missing} unresolved" if missing else ""),
                        (count + missing, y), xytext=(5, 0), textcoords="offset points", va="center")
        ax.invert_yaxis()
        ax.set(xlim=(0, notes * 1.28), xlabel="Cases in the common locked audit",
               title="Handovers that passed the independent source-grounding check")
        ax.set_xticks(sorted({0, notes // 4, notes // 2, 3 * notes // 4, notes}))
        ax.grid(axis="x", color="#e2e8e8")
        ax.set_axisbelow(True)
        if any(unresolved):
            ax.legend(loc="lower right", frameon=False)
        save_svg(fig, args.out / "source-grounded-pass.svg", Title=ax.get_title(),
                 Description="Demonstrated passes use all locked notes per arm. Unresolved grades are shown separately.")
        plt.close(fig)
    write_json(args.out / "source-grounded-pass.json", {
        "summary_sha256": file_sha(args.summary),
        "locked_notes_per_arm": notes,
        "arms": {name: {"passed": count, "unresolved": missing}
                 for name, count, missing in zip(labels, passed, unresolved, strict=True)},
    })
    plot_error_slices(labels, rows, args.out, file_sha(args.summary))
    if all("by_source" in row for row in rows):
        plot_source_errors(labels, rows, args.out, file_sha(args.summary))


def plot_error_slices(labels, rows, out, parent_sha):
    row_counts = [row["state_counts"].get("adjudicated", 0) for row in rows]
    error_counts = [row["clinical_error_cases_by_distinction"] for row in rows]
    for count, errors in zip(row_counts, error_counts, strict=True):
        if not set(errors) <= set(DISTINCTIONS) or any(type(value) is not int or not 0 <= value <= count for value in errors.values()):
            raise ValueError("clinical error slices disagree with the adjudicated case count")
    values = [[errors.get(label, 0) / count if count else float("nan") for label in DISTINCTIONS]
              for count, errors in zip(row_counts, error_counts, strict=True)]
    if not any(row_counts):
        return
    with plt.rc_context(figure_settings("grounded-narrative-error-distinctions")):
        fig, ax = plt.subplots(figsize=(10.1, max(3.1, .49 * len(labels) + 2)), layout="constrained")
        colors = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(DISTINCTIONS)), [word.replace("_", "\n").title() for word in DISTINCTIONS], fontsize=8.4)
        ax.set_yticks(range(len(labels)), [f"{MODEL_LABELS.get(name, name)} · n={count}"
                                         for name, count in zip(labels, row_counts, strict=True)])
        ax.tick_params(axis="both", length=0)
        for y, (count, errors) in enumerate(zip(row_counts, error_counts, strict=True)):
            for x, label in enumerate(DISTINCTIONS):
                value = errors.get(label, 0)
                ax.text(x, y, f"{value}" if count else "—", va="center", ha="center",
                        color="white" if count and value / count > .54 else "#10272e")
        ax.set_title("Cases with a critical error by distinction", loc="left", fontweight="bold")
        bar = fig.colorbar(colors, ax=ax, fraction=.027, pad=.014)
        bar.set_label("Share of adjudicated cases")
        bar.set_ticks((0, .25, .5, .75, 1), labels=("0%", "25%", "50%", "75%", "100%"))
        save_svg(fig, out / "critical-error-distinctions.svg", Title=ax.get_title(),
                 Description="A case can contribute to multiple categories. The row label gives its adjudicated denominator.")
        plt.close(fig)
    write_json(out / "critical-error-distinctions.json", {
        "audit_summary_sha256": parent_sha, "distinctions": list(DISTINCTIONS),
        "arms": {name: {"adjudicated_notes": count, "cases_with_error": errors}
                 for name, count, errors in zip(labels, row_counts, error_counts, strict=True)},
    })


def plot_source_errors(labels, rows, out, parent_sha):
    cohorts = list(rows[0]["by_source"])
    cohorts.sort(key=lambda name: (list(SOURCE_LABELS).index(name) if name in SOURCE_LABELS else len(SOURCE_LABELS), name))
    metrics = {}
    for arm, row in zip(labels, rows, strict=True):
        if set(row["by_source"]) != set(cohorts):
            raise ValueError("the blind arms use different source groups")
        metrics[arm] = {}
        for source in cohorts:
            group = row["by_source"][source]
            states = group["state_counts"]
            total = group["notes"]
            confirmed = group["critical_error_cases_among_adjudicated"]
            unusable = states.get("format_failure", 0) + states.get("missing_output", 0)
            unresolved = group["unresolved"]
            if (sum(states.values()) != total or confirmed > states.get("adjudicated", 0) or
                confirmed + unusable != group["critical_error_or_unusable_cases"] or
                total != rows[0]["by_source"][source]["notes"] or total < 1):
                raise ValueError("source counts disagree with the blind outcome totals")
            metrics[arm][source] = {"notes": total, "confirmed_critical_error": confirmed,
                                    "unusable": unusable, "unresolved": unresolved}
        if sum(item["notes"] for item in metrics[arm].values()) != row["notes"] or sum(
            item["confirmed_critical_error"] + item["unusable"] for item in metrics[arm].values()
        ) != row["critical_error_or_unusable_cases"]:
            raise ValueError("source totals disagree with the complete blind cohort")
    values = [[(item["confirmed_critical_error"] + item["unusable"]) / item["notes"]
               for item in metrics[arm].values()] for arm in labels]
    with plt.rc_context(figure_settings("grounded-narrative-blind-source-errors")):
        fig, ax = plt.subplots(figsize=(8.6, max(3.1, .54 * len(labels) + 2)), layout="constrained")
        colors = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(cohorts)), [SOURCE_LABELS.get(source, source) for source in cohorts])
        ax.set_yticks(range(len(labels)), [MODEL_LABELS.get(name, name) for name in labels])
        ax.tick_params(axis="both", length=0)
        for y, arm in enumerate(labels):
            for x, item in enumerate(metrics[arm].values()):
                label = f"{item['confirmed_critical_error']} + {item['unusable']} / {item['notes']}"
                if item["unresolved"]:
                    label += f"\n{item['unresolved']} unresolved"
                ax.text(x, y, label, va="center", ha="center", fontsize=9,
                        color="white" if values[y][x] > .54 else "#10272e")
        ax.set_title("Blind audit failures by source", loc="left", fontweight="bold")
        ax.set_xlabel("Cell counts show critical-error cases + unusable drafts / locked notes")
        bar = fig.colorbar(colors, ax=ax, fraction=.035, pad=.018)
        bar.set_label("Share of locked cases")
        bar.set_ticks((0, .25, .5, .75, 1), labels=("0%", "25%", "50%", "75%", "100%"))
        save_svg(fig, out / "audit-by-source.svg", Title=ax.get_title(),
                 Description="Each cell shows confirmed clinical-critical errors and unusable drafts over locked notes.")
        plt.close(fig)
    write_json(out / "audit-by-source.json", {"audit_summary_sha256": parent_sha, "arms": metrics})


def plot_composition(args):
    summary_path = args.cohort / "summary.json"
    summary = read_json(summary_path)
    root = read_json(args.root_receipt)
    upload = read_json(args.input_receipt)
    roundtrip_path = args.roundtrip / "export-manifest.json"
    roundtrip = read_json(roundtrip_path)
    dataset = args.cohort / "dataset"
    expected_files = {"config.yaml", "job_description.json", "train.jsonl", "test.jsonl"}
    if (root["operation"] != "direct_upload" or root["status"] != "JOB_SUCCESS" or
        set(upload) != expected_files or upload != summary["dataset_sha256"] or
        any(file_sha(dataset / name) != digest for name, digest in upload.items())):
        raise ValueError("the direct-upload receipt differs from the frozen cohort bytes")
    if ((roundtrip["job_id"], roundtrip["kind"], roundtrip["status"]) != (root["id"], "dataset", "JOB_SUCCESS") or
        any(roundtrip["files"].get(name) != value or file_sha(args.roundtrip / name) != value
            for name, value in upload.items())):
        raise ValueError("the native dataset redownload differs from the direct upload")
    if file_sha(args.train_manifest) != summary["train_manifest_sha256"]:
        raise ValueError("training source manifest differs from the frozen cohort")
    train_cases = {case.numbered: case for case in load_cases(args.train_manifest, "train")}
    test_cases, audit_cases, _ = open_lock(args.lock, args.manifest, args.inputs)
    if (summary["test_manifest_sha256"] != file_sha(args.manifest) or
        summary["references_sha256"] != upload["test.jsonl"] or summary["test_cases"] != len(test_cases)):
        raise ValueError("the uploaded test differs from the original locked evaluation")
    verify_inputs(test_cases, dataset / "test.jsonl", reference_required=True)
    selected = set()
    for row in read_rows(dataset / "train.jsonl"):
        context, target = user_message(messages(row, "messages"))
        if context not in train_cases or context in selected or not target:
            raise ValueError("uploaded training pair is repeated, unlabelled or absent from the frozen source manifest")
        selected.add(context)
    counts = {
        "Training upload": Counter(train_cases[note].source_type for note in selected),
        "Held-out test": Counter(case.source_type for case in test_cases),
        "Blind audit subset": Counter(case.source_type for case in audit_cases),
    }
    exposures = Counter(train_cases[note].previous_exposure for note in selected)
    if (len(selected) != summary["student_training_rows"] or
        counts["Training upload"] != summary["training_by_source"] or exposures != summary["training_by_prior_exposure"]):
        raise ValueError("reconstructed training sources or prior exposures differ from the frozen summary")
    totals = {name: sum(group.values()) for name, group in counts.items()}
    new_directory(args.out)
    evidence = {
        "dataset_id": str(UUID(root["id"])), "uploaded_sha256": upload, "cohort_summary_sha256": file_sha(summary_path),
        "upload_receipt_sha256": file_sha(args.root_receipt), "uploaded_files_receipt_sha256": file_sha(args.input_receipt),
        "provider_roundtrip_manifest_sha256": file_sha(roundtrip_path),
        "source_lock_sha256": file_sha(args.lock), "train_source_manifest_sha256": file_sha(args.train_manifest),
        "test_source_manifest_sha256": file_sha(args.manifest),
        "training_by_prior_exposure": dict(sorted(exposures.items())),
        "groups": {label: {"notes": totals[label], "source_counts": dict(sorted(group.items()))}
                   for label, group in counts.items()},
    }
    write_json(args.out / "dataset-composition.json", evidence)
    render_composition(evidence, args.out / "dataset-composition.svg")


def render_composition(evidence, svg):
    groups = evidence["groups"]
    counts = {name: group["source_counts"] for name, group in groups.items()}
    totals = {name: group["notes"] for name, group in groups.items()}
    if not groups or any(sum(group.values()) != totals[name] or totals[name] < 1 for name, group in counts.items()):
        raise ValueError("invalid composition denominators")
    observed = set().union(*(set(value) for value in counts.values()))
    cohorts = [source for source in SOURCE_LABELS if source in observed]
    if set(cohorts) != observed:
        raise ValueError("one or more sources lack a composition figure label")
    with plt.rc_context(figure_settings("grounded-narrative-dataset-composition")):
        fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
        offsets = [0.] * len(counts)
        for source, color in zip(cohorts, COLORS, strict=False):
            values = [group.get(source, 0) for group in counts.values()]
            widths = [100 * value / total for value, total in zip(values, totals.values(), strict=True)]
            ax.barh(range(len(counts)), widths, left=offsets, color=color, height=.56,
                    label=SOURCE_LABELS.get(source, source))
            for y, (left, width, value) in enumerate(zip(offsets, widths, values, strict=True)):
                if width >= 6:
                    ax.text(left + width / 2, y, f"{value:,}", color="white", va="center", ha="center", fontsize=9)
            offsets = [left + width for left, width in zip(offsets, widths, strict=True)]
        ax.set_yticks(range(len(counts)), [f"{label}  ·  {totals[label]:,}" for label in counts])
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), xlabel="Share of notes in each group",
               title="Sources in the frozen narrative training and evaluation sets")
        ax.set_xticks((0, 25, 50, 75, 100), labels=("0%", "25%", "50%", "75%", "100%"))
        ax.grid(axis="x", color="white", alpha=.35)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=min(3, len(cohorts)), frameon=False)
        save_svg(fig, svg, Title=ax.get_title(),
                 Description="Each bar shows a source mix and counts. The 60-note audit is part of the held-out test.")
        plt.close(fig)


def native_arm(path, measured, kind, metric, first_key, second_key=None, student=None):
    manifest = read_json(path / "export-manifest.json")
    config = path / "config.yaml"
    receipts = {name: file_sha(path / name) for name in ("metrics.json", "predictions.jsonl", config.name)}
    if (manifest.get("kind") != kind or manifest.get("status") != "JOB_SUCCESS" or
        any(manifest["files"].get(name) != value for name, value in receipts.items()) or
        measured["prediction_export_sha256"] != receipts["predictions.jsonl"]):
        raise ValueError(f"{path}: missing successful native receipt or different prediction archive")
    results = read_json(path / "metrics.json")

    def value(key):
        score = results[key][metric]
        if type(score) not in (int, float) or not isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{path}: invalid native {key} score")
        return score

    aggregate = value(first_key)
    exported = measured["distil_mean"]
    if exported is None or not isclose(aggregate, exported, rel_tol=0, abs_tol=.00005):
        raise ValueError(f"{path}: native score disagrees with the complete matched export")
    models = config_fields(config, "base", ("teacher_model_name", "student_model_name"))
    models.update(config_fields(config, "evaluation", ("llm_as_a_judge_model_name",)))
    result = {"job_id": str(UUID(manifest["job_id"])), "score": aggregate, "sha256": receipts, **models}
    if second_key:
        result["base_aggregate"] = value(second_key)
    if student is not None:
        if result["student_model_name"] != student:
            raise ValueError(f"{path}: native config identifies a different student")
        result["training_configuration"] = config_fields(
            config, "tuning", ("num_train_epochs", "per_device_train_batch_size", "gradient_accumulation_steps",
                               "learning_rate")
        )
    return result


def teacher_baseline(args):
    run_names = ("teacher-first", "teacher-repeat")
    measured = read_json(args.measured / "measure-summary.json")
    detail_path = args.measured / "measure-details.jsonl"
    details = read_rows(detail_path)
    notes, metric = measured["test_notes"], measured["distil_metric"]
    if metric != DISTIL_METRICS[0] or not isinstance(notes, int) or notes <= 0:
        raise ValueError("use a nonempty Distil reference-based measurement")
    native = {
        name: native_arm(path, measured["arms"][name], "teacher-evaluation", metric, "teacher_performance")
        for name, path in zip(run_names, (args.first, args.repeat), strict=True)
    }
    if native[run_names[0]]["job_id"] == native[run_names[1]]["job_id"]:
        raise ValueError("teacher repeat must be a separate native job")
    if {(row["teacher_model_name"], row["llm_as_a_judge_model_name"]) for row in native.values()} != {
        ("zai.glm-5.3-high-thinking", "zai.glm-5.3-low-thinking")
    }:
        raise ValueError("teacher baseline must use the designated writing model and common judge")
    upload = read_json(args.receipts / "scored-teacher-inputs.json")
    dataset_id = str(UUID(read_json(args.receipts / "scored-teacher-root.json")["id"]))
    if upload.get("test.jsonl") != measured["references_sha256"]:
        raise ValueError("uploaded dataset differs from the measured reference file")
    for name, row in native.items():
        submission_path = args.receipts / (name + "-job.json")
        request_path = args.receipts / (name + "-request.json")
        quote_path = args.receipts / (name + "-quote.json")
        request, submission = read_json(request_path), read_json(submission_path)
        if (request["operation"], request["parent"], submission["dataset_id"], submission["id"]) != (
            "teacher", dataset_id, dataset_id, row["job_id"]
        ):
            raise ValueError("teacher jobs do not trace to the same uploaded test")
        price = read_json(quote_path)["price"]["usd"]
        if type(price) not in (int, float) or not isfinite(price) or price < 0:
            raise ValueError("invalid Distil evaluation quote")
        row.update(quoted_usd=price, request_sha256=file_sha(request_path), submission_sha256=file_sha(submission_path),
                   quote_sha256=file_sha(quote_path))
    cases = {label: {} for label in run_names}
    for row in details:
        if row["arm"] not in cases:
            continue
        group = cases[row["arm"]]
        if row["case_id"] in group or row["distil_score"] is None or not row["has_export_row"]:
            raise ValueError("repeated, missing or unscored teacher row")
        group[row["case_id"]] = row
    first, repeat = (cases[name] for name in run_names)
    if len(first) != notes or first.keys() != repeat.keys():
        raise ValueError("teacher repeats do not have the same locked cohort")
    source_groups = defaultdict(list)
    for key, original in first.items():
        other = repeat[key]
        if (original["source_type"], original["note_sha256"]) != (other["source_type"], other["note_sha256"]):
            raise ValueError("paired source identity differs")
        source_groups[original["source_type"]].append((original, other))
    source_counts = {name: len(pairs) for name, pairs in source_groups.items()}
    if source_counts != measured["test_source_counts"]:
        raise ValueError("paired source counts differ from the frozen test")

    both_returned = [(a["prediction_content_sha256"], b["prediction_content_sha256"])
                     for a, b in zip(first.values(), (repeat[k] for k in first), strict=True)
                     if a["prediction_content_sha256"] and b["prediction_content_sha256"]]
    identical = sum(a == b for a, b in both_returned)
    paired = next((x for x in measured["paired"] if (x["left"], x["right"]) == run_names), None)
    if not paired or (paired["matched_score_count"], paired["matched_returned_outputs"], paired["identical_output_bytes"]) != (
        notes, len(both_returned), identical
    ):
        raise ValueError("teacher pairing disagrees with measured matching and equality")
    for label, rows in cases.items():
        for key in ("app_renderable_one_pass", "app_renderable_with_relationship_review", "returned"):
            if sum(row[key] for row in rows.values()) != measured["arms"][label]["counts"][key]:
                raise ValueError("teacher mechanical counts do not match their per-case evidence")
        native[label]["mechanical_counts"] = measured["arms"][label]["counts"]
        admissible_scores, rejected_scores = [], []
        reasons = Counter()
        for row in rows.values():
            if admissible(row):
                admissible_scores.append(row["distil_score"])
            else:
                rejected_scores.append(row["distil_score"])
                reasons[row["issue"] or "extra prose or citation constraint"] += 1
        if len(admissible_scores) != native[label]["mechanical_counts"]["admissible"]:
            raise ValueError("teacher app-admissibility count disagrees with individual policy checks")
        native[label]["admissibility_rejection_reasons"] = dict(reasons)
        native[label]["distil_means_by_app_admissibility"] = {
            kind: {"notes": len(scores), "mean": sum(scores) / len(scores) if scores else None}
            for kind, scores in (("admissible", admissible_scores), ("rejected", rejected_scores))
        }
    first_rejected, repeat_rejected = ({case_id for case_id, item in rows.items() if not admissible(item)}
                                       for rows in (first, repeat))
    if file_sha(args.references) != measured["references_sha256"]:
        raise ValueError("diagnostic references differ from the measured test")
    source_cases = load_cases(args.manifest, "test")
    if {case.case_id for case in source_cases} != set(first) or any(
        first[case.case_id]["note_sha256"] != case.metadata()["note_sha256"] for case in source_cases
    ):
        raise ValueError("diagnostic sources differ from the measured test")
    matched = verify_inputs(source_cases, args.references, reference_required=True)
    blind_mechanical = None
    if args.lock or args.inputs:
        if not args.lock or not args.inputs or file_sha(args.lock) != measured["lock_sha256"]:
            raise ValueError("blind-eligibility counts require the measured source lock and original inputs")
        _, chosen, _ = open_lock(args.lock, args.manifest, args.inputs)
        grouped = defaultdict(Counter)
        for case in chosen:
            grouped[case.source_type]["locked_notes"] += 1
            grouped[case.source_type]["admissible"] += admissible(first[case.case_id])
        blind_mechanical = {
            "locked_notes": len(chosen),
            "admissible": sum(group["admissible"] for group in grouped.values()),
            "by_source": dict(grouped),
        }
    for name, path in zip(run_names, (args.first, args.repeat), strict=True):
        exported = predictions(path / "predictions.jsonl", matched, metric)
        count = Counter()
        for case in source_cases:
            row = cases[name][case.case_id]
            if row["issue"] != "Unmatched numerical finding" or not row["paragraph_schema"]:
                continue
            raw, finish, _ = exported[case.case_id]
            candidate = strict_object(raw)
            if restore_dates(candidate, case) and admissible(structural(compact(candidate), case.spans, finish_reason=finish)):
                count[case.source_type] += 1
        native[name]["would_pass_after_sourced_iso_date_rendering_only"] = dict(count)
    summaries = {name: {"notes": len(pairs),
                        "teacher_first_mean": sum(a["distil_score"] for a, _ in pairs) / len(pairs),
                        "teacher_repeat_mean": sum(b["distil_score"] for _, b in pairs) / len(pairs)}
                 for name, pairs in sorted(source_groups.items())}
    new_directory(args.out)
    write_json(args.out / "teacher-baseline.json", {
        "metric": metric, "test_notes": notes, "source_lock_sha256": measured["lock_sha256"],
        "reference_rows_sha256": measured["references_sha256"],
        "dataset_id": dataset_id, "uploaded_file_sha256": upload,
        "measure_summary_sha256": file_sha(args.measured / "measure-summary.json"),
        "private_measure_details_sha256": file_sha(detail_path), "fixed_blind_arm": run_names[0],
        "runs": native, "paired": paired, "by_source": summaries, "first_run_blind_eligibility": blind_mechanical,
        "app_admissibility_pairing": {"rejected_both": len(first_rejected & repeat_rejected),
                                       "rejected_first_only": len(first_rejected - repeat_rejected),
                                       "rejected_repeat_only": len(repeat_rejected - first_rejected)},
    })


def plot_native(args):
    summary = read_json(args.summary)
    notes, metric = summary["test_notes"], summary["distil_metric"]
    students, teacher_runs = parse_assignments(args.student), parse_assignments(args.teacher)
    if set(students) != set(RANKED_STUDENTS) or metric not in DISTIL_METRICS:
        raise ValueError("provide the four declared tuned students on a known Distil metric")
    if not teacher_runs or set(students) & set(teacher_runs) or type(notes) is not int or notes < 1:
        raise ValueError("provide disjoint student and teacher labels for the same positive-size cohort")
    if any(summary["arms"][label]["distil_score_rows"] != notes for label in (*students, *teacher_runs)):
        raise ValueError("one or more native arms miss rows from the common denominator")
    results = {label: native_arm(Path(students[label]), summary["arms"][label], "slm", metric,
                                 "tuned_model_performance", "base_model_performance", student=label)
               for label in RANKED_STUDENTS}
    teachers = {label: native_arm(Path(folder), summary["arms"][label], "teacher-evaluation", metric, "teacher_performance")
                for label, folder in teacher_runs.items()}
    arms = [*results.values(), *teachers.values()]
    if len({row["job_id"] for row in arms}) != len(arms):
        raise ValueError("the cohort requires distinct native jobs")
    if len({(row["teacher_model_name"], row["llm_as_a_judge_model_name"]) for row in arms}) != 1:
        raise ValueError("the native arms disagree on the writing teacher or reference judge")
    if len({compact(row["training_configuration"]) for row in results.values()}) != 1:
        raise ValueError("student optimization settings differ")
    shared_training = None
    if args.cohort or args.receipts or args.composition:
        if not all((args.cohort, args.receipts, args.composition)):
            raise ValueError("verify native submissions with the cohort, composition proof and receipts together")
        shared_training = bind_student_submissions(results, summary["references_sha256"], args)
    new_directory(args.out)
    observed = [row["score"] for row in teachers.values()]
    teacher_mean = sum(observed) / len(observed)
    for name, row in results.items():
        row["mechanical_counts"] = summary["arms"][name]["counts"]
        row["gain_percentage_points"] = 100 * (row["score"] - row["base_aggregate"])
        row["gap_to_teacher_percentage_points"] = 100 * (teacher_mean - row["score"])
        if "teacher-first" in teachers:
            row["gap_to_first_teacher_percentage_points"] = 100 * (teachers["teacher-first"]["score"] - row["score"])
    evidence = {
        "measure_summary_sha256": file_sha(args.summary), "references_sha256": summary["references_sha256"],
        "test_notes": notes, "metric": metric, "students": results, "teachers": teachers,
        "teacher_mean": teacher_mean, "teacher_observed_range": [min(observed), max(observed)],
        "paired_output_comparisons": summary["paired"], "shared_training": shared_training,
    }
    write_json(args.out / "native-scores.json", evidence)
    render_native(evidence, args.out / "native-scores.svg")


def render_native(evidence, svg):
    minimum, maximum = evidence["teacher_observed_range"]
    teacher_mean = evidence["teacher_mean"]
    results, notes, metric = evidence["students"], evidence["test_notes"], evidence["metric"]
    with plt.rc_context(figure_settings("grounded-narrative-native-scores")):
        fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
        if minimum != maximum:
            ax.axvspan(100 * minimum, 100 * maximum, color="#e9e5ec")
        ax.axvline(100 * teacher_mean, ls="--", color="#62516e", label="Teacher reference")
        for index, (model, row) in enumerate(results.items()):
            base, tuned = 100 * row["base_aggregate"], 100 * row["score"]
            ax.plot((base, tuned), (index, index), color="#aab7bf", lw=2)
            ax.scatter(base, index, edgecolor="#425360", color="white", zorder=3, label="Base aggregate" if index == 0 else None)
            ax.scatter(tuned, index, color="#00756d", zorder=3, label="Fine-tuned" if index == 0 else None)
            ax.annotate(f"{row['gain_percentage_points']:+.1f} pp", (103, index), va="center", color="#184969")
        ax.set_yticks(range(len(results)), list(results))
        ax.invert_yaxis()
        label = "Reference-based" if metric == DISTIL_METRICS[0] else "Reference-free"
        ax.set(xlim=(0, 116), xticks=range(0, 101, 20), xlabel=label + " Distil judge score (%)",
               title=f"Native judge scores on {notes} held-out narrative notes")
        ax.grid(axis="x", color="#e2e8e8")
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), ncol=3, frameon=False)
        save_svg(fig, svg, Title=ax.get_title(),
                 Description="Base points are provider aggregates; tuned and teacher points match private per-note exports.")
        plt.close(fig)


def bind_student_submissions(results, reference_sha, args):
    composition = read_json(args.composition)
    cohort_path = args.cohort / "summary.json"
    cohort = read_json(cohort_path)
    dataset = composition["dataset_id"]
    if (composition["cohort_summary_sha256"] != file_sha(cohort_path) or
        composition["uploaded_sha256"] != cohort["dataset_sha256"] or
        cohort["dataset_sha256"]["test.jsonl"] != reference_sha):
        raise ValueError("training cohort receipts do not refer to the measured test")
    for student, row in results.items():
        label = student.lower().replace(".", "p")
        request_path = args.receipts / (label + "-request.json")
        job_path = args.receipts / (label + "-job.json")
        quote_path = args.receipts / (label + "-quote.json")
        request, job, quote = (read_json(path) for path in (request_path, job_path, quote_path))
        config = args.cohort / "configs" / (label + ".yaml")
        if ((request["operation"], request["parent"], job["source"], job["dataset_id"], job["id"]) !=
            ("student", dataset, "dataset", dataset, row["job_id"]) or
            cohort["students"][label] != {"model": student, "config_sha256": file_sha(config)} or
            request["config_sha256"] != file_sha(config) or
            config_fields(config, "tuning", tuple(row["training_configuration"])) != row["training_configuration"]):
            raise ValueError(f"the native {student} submission differs from the frozen cohort")
        cost = quote["price"]["usd"]
        if type(cost) not in (int, float) or not isfinite(cost) or cost < 0:
            raise ValueError("invalid native training quote")
        row["submission_proof"] = {"quoted_usd": cost, "created_at": job["created_at"],
                                   "request_sha256": file_sha(request_path), "job_sha256": file_sha(job_path),
                                   "quote_sha256": file_sha(quote_path), "requested_config_sha256": file_sha(config)}
    return {"dataset_id": dataset, "approved_training_rows": cohort["student_training_rows"],
            "training_file_sha256": cohort["dataset_sha256"]["train.jsonl"],
            "composition_certificate_sha256": file_sha(args.composition)}


def plot_loss(args):
    runs = {}
    ids = set()
    for argument in args.run:
        fields = argument.split("=", 2)
        if len(fields) != 3 or not all(fields):
            raise ValueError("training log arguments must be STUDENT=SLM_ID=RAW_WORKER_LOG")
        label, job, path = fields
        job = str(UUID(job))
        if label in runs or job in ids:
            raise ValueError("training logs must designate distinct labels and job IDs")
        worker = Path(path)
        raw = worker.read_bytes()
        manifest_sha = None
        if args.verify_native:
            manifest_path = worker.with_name("export-manifest.json")
            config = worker.with_name("config.yaml")
            manifest = read_json(manifest_path)
            if ((manifest["job_id"], manifest["kind"], manifest["status"]) != (job, "slm", "JOB_SUCCESS") or
                manifest["files"].get(worker.name) != digest(raw) or
                manifest["files"].get(config.name) != file_sha(config) or
                config_fields(config, "base", ("student_model_name",))["student_model_name"] != label):
                raise ValueError("worker log differs from the completed native student archive")
            manifest_sha = file_sha(manifest_path)
        runs[label] = worker_loss(worker, job, raw, manifest_sha)
        if manifest_sha:
            runs[label]["collection_manifest_sha256"] = manifest_sha
        ids.add(job)
    new_directory(args.out)
    metadata = {"series": ["logged_fractional_epoch", "logged_training_loss"], "runs": runs}
    write_json(args.out / "training-loss.json", metadata)
    render_loss(metadata, args.out / "training-loss.svg")


def worker_loss(path, job, raw, manifest_sha):
    original_sha = digest(raw)
    interruptions = list(WORKER_INTERRUPTION.finditer(raw))
    if not interruptions:
        return {**extract(path, job, include_timing=True, source_bytes=raw), "worker_evidence": worker_evidence(raw)}
    replay = None
    for repeated_marker in interruptions[1:]:
        width = repeated_marker.start() - interruptions[0].start()
        transcript = raw[:width]
        if len(raw) < width * 2 or transcript != raw[width:width * 2]:
            continue
        end = width * 2
        while raw[end:end + width] == transcript:
            end += width
        replay = {"exact_copies_omitted": end // width - 1, "transcript_bytes": width,
                  "transcript_sha256": digest(transcript)}
        raw = transcript + raw[end:]
        interruptions = list(WORKER_INTERRUPTION.finditer(raw))
        break
    ends = [match.end() for match in interruptions] + [len(raw)]
    attempts = []
    for index, (begin, end) in enumerate(zip([0, *ends[:-1]], ends, strict=True), 1):
        segment = raw[begin:end]
        loss = extract(path, job, include_timing=True, source_bytes=segment, allow_incomplete=True)
        log = ANSI_COLOR.sub("", segment.decode("utf-8"))
        task_lines = "\n".join(line for line in log.splitlines() if f"(finetune-{job}," in line)
        optimizer = task_lines.rfind("Training complete.")
        deploying = task_lines.rfind("Generating deployment artifacts")
        finish = task_lines.rfind("Finetuning complete.")
        terminal = loss["completed_epoch"] is not None and 0 <= optimizer < deploying < finish
        interrupted = index <= len(interruptions)
        state = "interrupted" if interrupted else "native_complete" if manifest_sha and terminal else "terminal_unverified"
        slice_sha = loss.pop("raw_log_sha256")
        attempts.append({**loss, "attempt": index, "state": state, "log_slice_sha256": slice_sha,
                         "worker_completion_sequence_observed": terminal, "worker_evidence": worker_evidence(segment)})
    final = attempts[-1]
    selected = final if final["state"] == "native_complete" else None
    return {
        **(selected or {"run_id": job, "points": []}), "raw_log_sha256": original_sha,
        "cluster_interruptions": len(interruptions), "selected_attempt": selected["attempt"] if selected else None,
        "selection_basis": "post-interruption worker training and deployment completion plus native success archive"
        if selected else "terminal worker attempt could not be linked to native success",
        "other_attempts": attempts[:-1] if selected else attempts, "exact_transcript_replay": replay,
    }


def render_loss(evidence, svg):
    runs = evidence["runs"]
    with plt.rc_context(figure_settings("grounded-narrative-training-loss")):
        fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
        for index, (label, run) in enumerate(runs.items()):
            if run["points"]:
                epochs, losses = zip(*run["points"], strict=True)
                selected = f" · attempt {run['selected_attempt']}" if run.get("selected_attempt") else ""
                ax.plot(epochs, losses, color=COLORS[index % len(COLORS)], linestyle=LINES[index % len(LINES)],
                        marker="." if len(epochs) <= 12 else None, linewidth=1.8,
                        label=f"{label}{selected} · {len(epochs)} logged points")
            for attempt in run.get("other_attempts", []):
                if attempt["points"]:
                    epochs, losses = zip(*attempt["points"], strict=True)
                    state = "interrupted" if attempt["state"] == "interrupted" else "terminal link unverified"
                    ax.plot(epochs, losses, color="#78909d", linestyle=(0, (2, 3)), alpha=.8, linewidth=1.2,
                            label=f"{label} · attempt {attempt['attempt']}, {state}")
        ax.set(xlabel="Logged fractional epoch", ylabel="Training loss",
               title="SFT loss on grounded narrative targets")
        ax.set_ylim(bottom=0)
        ax.grid(color="#e2e8e8")
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
        save_svg(fig, svg, Title=ax.get_title(),
                 Description="Each curve joins numeric training-loss observations recorded by its Distil worker.")
        plt.close(fig)


def worker_evidence(raw):
    """Record literal training-stage counters and distinguish preprocessing from SFT."""
    log = ANSI_COLOR.sub("", raw.decode("utf-8"))
    rows = defaultdict(set)
    stage = None
    tokenization_seen = False
    for line in log.splitlines():
        lowered = line.lower()
        tokenization_seen |= "tokenizing training/evaluation dataset" in lowered
        if "running training" in lowered:
            stage = "train"
        if "running evaluation" in lowered:
            stage = "evaluation"
        if stage == "train":
            observed = re.search(r"\bNum examples\s*[=:]\s*([0-9,]+)", line, re.I)
            if observed:
                rows["trainer_reported_examples"].add(int(observed.group(1).replace(",", "")))
        for first, total in LABEL_BUILD.findall(line):
            if first == total:
                rows["completed_training_label_build_rows"].add(int(total.replace(",", "")))
        for label, pattern in ROW_OBSERVATIONS.items():
            for matched in pattern.finditer(line):
                literal = next(group for group in matched.groups() if group is not None)
                rows[label].add(int(literal.replace(",", "")))
    for match in RECORD.finditer(log):
        entry = literal_eval(match.group())
        tokens = entry.get("num_tokens")
        if "train_runtime" in entry and type(tokens) in (int, float) and isfinite(tokens) and tokens >= 0 and int(tokens) == tokens:
            rows["trainer_summary_num_tokens"].add(int(tokens))
    return {
        "tokenization_stage_logged": tokenization_seen,
        "literal_observed_counters": {name: sorted(values) for name, values in sorted(rows.items())},
        "effective_rows_observed": bool(rows["trainer_reported_examples"] or rows["explicit_post_tokenization_training_rows"]),
    }


def replay(args):
    new_directory(args.out)
    rendered = []
    for name, render in (("dataset-composition", render_composition),
                         ("native-scores", render_native), ("training-loss", render_loss)):
        source = args.results / (name + ".json")
        if source.is_file():
            render(read_json(source), args.out / (name + ".svg"))
            rendered.append(name)
    audit = args.results / "audit-summary.json"
    if audit.is_file():
        plot_audit(SimpleNamespace(summary=audit, arm=None, out=args.out / "audit"))
        rendered.append("audit")
    if not rendered:
        raise ValueError("no available public composition, native, loss or audit result sidecars")
    print("Replayed " + ", ".join(rendered))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("audit")
    command.add_argument("--summary", type=Path, required=True)
    command.add_argument("--arm", action="append")
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(handler=plot_audit)
    command = commands.add_parser("composition")
    for arg in ("cohort", "root-receipt", "input-receipt", "roundtrip", "train-manifest", "lock", "manifest", "inputs", "out"):
        command.add_argument("--" + arg, type=Path, required=True)
    command.set_defaults(handler=plot_composition)
    command = commands.add_parser("teacher-baseline")
    command.add_argument("--measured", type=Path, required=True)
    command.add_argument("--first", type=Path, required=True)
    command.add_argument("--repeat", type=Path, required=True)
    command.add_argument("--receipts", type=Path, required=True)
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--references", type=Path, required=True)
    command.add_argument("--lock", type=Path)
    command.add_argument("--inputs", type=Path)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(handler=teacher_baseline)
    command = commands.add_parser("native")
    command.add_argument("--summary", type=Path, required=True)
    command.add_argument("--student", action="append", required=True, metavar="STUDENT=EXPORT_FOLDER")
    command.add_argument("--teacher", action="append", required=True, metavar="LABEL=EXPORT_FOLDER")
    for arg in ("cohort", "receipts", "composition"):
        command.add_argument("--" + arg, type=Path)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(handler=plot_native)
    command = commands.add_parser("loss")
    command.add_argument("--run", action="append", required=True, metavar="STUDENT=SLM_ID=RAW_WORKER_LOG")
    command.add_argument("--verify-native", action="store_true")
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(handler=plot_loss)
    command = commands.add_parser("replay")
    command.add_argument("--results", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(handler=replay)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
