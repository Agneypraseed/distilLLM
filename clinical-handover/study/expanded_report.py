"""Verify the expanded handover study's Distil exports and render matched results."""

import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
from uuid import UUID

from audit.study_audit import load_cases, read_document, validated_predictions
from prepare import write_json
from report import METRIC, export_summary, paired_interval, save_svg, score_chart
from scale_report import subset_scores
from scale_study import fingerprint as content_fingerprint
from training_loss import STYLES, extract, numeric


MODEL = "Qwen3.5-4B"
JUDGE = "zai.glm-5.3-low-thinking"
TEACHER_REPEATS = ("glm-reference-1", "glm-reference-2")
ARMS = {
    "original-10k": ("baseline", "Original 10k", "#184969"),
    "public-mix": ("control", "Public mix", "#007d74"),
    "public-plus-glm": ("augmented", "Public + GLM", "#a55718"),
}
COMPARISONS = (
    ("public-mix", "original-10k", "Public mix − original 10k"),
    ("public-plus-glm", "public-mix", "Public + GLM − public mix"),
)
SOURCES = {
    "aci_bench": ("ACI-BENCH", 200),
    "synthetic_challenge": ("Synthetic challenges", 100),
    "primock57": ("PriMock57", 50),
    "nhs_silver": ("NHS Silver", 50),
    "simsum": ("SimSUM", 35),
    "mts_dialog": ("MTS-Dialog", 50),
    "meddeid": ("MedDeID", 50),
    "synthetic_hospital": ("Synthetic Hospital", 50),
}
SPLIT_LABELS = {"all": "All cases", "common": "Original test", "additional": "New public tests"}
PLOT_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "svg.fonttype": "none",
    "svg.hashsalt": "clinical-handover-expanded-public-mix",
    "text.color": "#193545",
    "axes.labelcolor": "#193545",
}
TEACHER_FIELD = re.compile(r"(?m)^[ \t]*teacher_model_name[ \t]*:[ \t]*([^\r\n#]+)")
JUDGE_FIELD = re.compile(r"(?m)^[ \t]*llm_as_a_judge_model_name[ \t]*:[ \t]*([^\r\n#]+)")
BATCH_FIELDS = ("per_device_train_batch_size", "gradient_accumulation_steps")
BATCH_LINE = re.compile(
    rb"(?m)^(?P<prefix>  (?P<key>per_device_train_batch_size|gradient_accumulation_steps): )"
    rb"(?P<value>[1-9][0-9]*)(?=\r?$)"
)
DATASET_CONFIG_SHA = "04ec79cae55f01859e882c9971352a4e518eda91623f5888c238fd59cd660bdb"
# The archived Qwen3.5-4B 7k and 10k SLM exports reordered YAML, added the RLVR judge
# default, and serialized mutator weights as probabilities. Both emitted these same bytes.
DISTIL_SERIALIZED_4X4_SHA = "ebcaa8238c4ac219045da90b74255b5636d45fb3d386ab37d0cbe9ab7203969c"
METADATA_FILES = ("config.yaml", "job_description.json")
COMMON_TEST_SHA = "f82bcbb31e130eb61b757f714be66f0340eefe910b7fc0372b601ad4a7e7aec9"
COMMON_MANIFEST_SHA = "33e9cee9aef7b1dd5b792eb4a74c72312b72404c791504be1fbe47df162e113a"
COMBINED_TEST_SHA = "0f1481ea74ae07181a96e323dd353e552e659b6e9d1e78721cdb75487135a507"
COMBINED_MANIFEST_SHA = "b6d8dafc8be82ee3491529da8fed0a3bcd6f5142500ad7b05b5367f987f98e59"
BASELINE_TRAIN_SHA = "06ce0bc636e96885cae3a873f7cf1c79d588b3cfbf07eecd4086d5619bf583dd"
RUN_ROOT = Path(__file__).resolve().parents[3] / ".trial-tools/study-run/expanded-public-mix"


def fingerprint(path):
    raw = path.read_bytes()
    return content_fingerprint(raw, len(raw.splitlines()))


def artifact_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def metadata_digests(directory):
    return {name: artifact_sha(directory / name) for name in METADATA_FILES}


def batch_schedule(config):
    matches = list(BATCH_LINE.finditer(config))
    values = {match["key"].decode("ascii"): int(match["value"]) for match in matches}
    if len(matches) != len(BATCH_FIELDS) or any(key not in values for key in BATCH_FIELDS):
        raise ValueError("expected one explicit value for each training batch parameter")
    values["effective_batch_size_per_device"] = math.prod(values[key] for key in BATCH_FIELDS)
    restored = BATCH_LINE.sub(rb"\g<prefix>4", config)
    return values, sha256(restored).hexdigest()


def read_training_configuration(assembly, student_config):
    baseline = assembly / "baseline"
    metadata = metadata_digests(baseline)
    ledger = read_document(assembly / "assembly-summary.json")
    if (metadata["config.yaml"] != DATASET_CONFIG_SHA or ledger["config_sha256"] != DATASET_CONFIG_SHA
            or metadata["job_description.json"] != ledger["task_sha256"]):
        raise ValueError("baseline metadata differs from the frozen dataset configuration or task")
    for label, (arm, _, _) in ARMS.items():
        if metadata_digests(assembly / arm) != metadata:
            raise ValueError(f"{label}: dataset metadata differs from the frozen baseline")

    original = baseline / "config.yaml"
    dataset_tuning, _ = batch_schedule(original.read_bytes())
    requested = (student_config or original).read_bytes()
    requested_tuning, restored_digest = batch_schedule(requested)
    if restored_digest != metadata["config.yaml"]:
        raise ValueError("student config may change only the two frozen training batch parameters")
    if tuple(requested_tuning[key] for key in BATCH_FIELDS) not in ((4, 4), (1, 16)):
        raise ValueError("expected the original 4 × 4 schedule or the approved 1 × 16 schedule")
    return {
        "dataset": {"config_sha256": metadata["config.yaml"], "tuning": dataset_tuning},
        "requested_student": {"config_sha256": sha256(requested).hexdigest(), "tuning": requested_tuning},
        "job_description_sha256": metadata["job_description.json"],
    }


def read_evaluation(assembly, manifest):
    combined = assembly / "evaluation/combined"
    common = assembly / "evaluation/common"
    combined_test = combined / "test.jsonl"
    common_test = common / "test.jsonl"
    common_manifest = common / "manifest.jsonl"
    if artifact_sha(common_test) != COMMON_TEST_SHA or artifact_sha(common_manifest) != COMMON_MANIFEST_SHA:
        raise ValueError("the original 400-case test or metadata differs from the frozen study")
    if not combined_test.read_bytes().startswith(common_test.read_bytes()):
        raise ValueError("the full test must preserve the original 400 test rows byte-for-byte")
    if not manifest.read_bytes().startswith(common_manifest.read_bytes()):
        raise ValueError("the full manifest must preserve the original 400 case metadata bytes")
    cases = load_cases(combined_test, manifest, accepted_sources=SOURCES)
    anchor = load_cases(common_test, common_manifest, accepted_sources=SOURCES)
    if len(anchor) != 400 or Counter(case.source_type for case in cases.values()) != {
        source: denominator for source, (_, denominator) in SOURCES.items()
    }:
        raise ValueError("unexpected sample sizes in the expanded benchmark")
    if list(cases)[:len(anchor)] != list(anchor) or any(cases[key] != case for key, case in anchor.items()):
        raise ValueError("combined cases do not match the original evaluation cases")
    if len({(case.source_type, case.source_group) for case in cases.values()}) != len(cases):
        raise ValueError("the expanded test shares a source family between cases")
    artifacts = {
        "combined_test": fingerprint(combined_test),
        "combined_manifest": fingerprint(manifest),
        "common_test": fingerprint(common_test),
        "common_manifest": fingerprint(common_manifest),
    }
    if (artifacts["combined_test"]["sha256"] != COMBINED_TEST_SHA
            or artifacts["combined_manifest"]["sha256"] != COMBINED_MANIFEST_SHA):
        raise ValueError("the full test or manifest differs from the frozen 585-note benchmark")
    return cases, anchor, artifacts


def read_assembly(assembly, manifest):
    cases, anchor, artifacts = read_evaluation(assembly, manifest)
    manifest_meta = read_document(assembly / "assembly-summary.json")["arms"]
    combined_fp = artifacts["combined_test"]
    arm_metadata = {}
    previous_train = b""
    for label, (directory, _, _) in ARMS.items():
        arm = assembly / directory
        after = (arm / "train.jsonl").read_bytes()
        train_fp = content_fingerprint(after, len(after.splitlines()))
        if train_fp != manifest_meta[directory]["train"]:
            raise ValueError(f"{label}: training set does not match the assembly manifest")
        if fingerprint(arm / "test.jsonl") != combined_fp or manifest_meta[directory]["test"] != combined_fp:
            raise ValueError(f"{label}: expected the exact shared benchmark")
        if previous_train and (not after.startswith(previous_train) or after == previous_train):
            raise ValueError(f"{label}: training data must extend the preceding arm")
        previous_train = after
        arm_metadata[label] = train_fp
    if (
        arm_metadata["original-10k"]["rows"] != 10000
        or arm_metadata["original-10k"]["sha256"] != BASELINE_TRAIN_SHA
    ):
        raise ValueError("original-10k must contain the unchanged original 10,000 training rows")
    return cases, anchor, arm_metadata, artifacts


def native_score(metrics, kind, label):
    metric_group = "teacher_performance" if kind == "teacher" else f"{kind}_model_performance"
    score = metrics[metric_group][METRIC]
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"{label}: invalid native {kind} judge score")
    return score


def supplementary_metrics(group):
    return {key: group[key] for key in ("rouge", "binary", "llm-as-a-judge-reference-free")
            if type(group.get(key)) in (int, float) and math.isfinite(group[key])}


def count_schema(predictions, cases):
    counts = Counter(predictions[key][1] for key in cases)
    n = len(cases)
    return {
        "expected": n,
        "valid": counts["valid"],
        "malformed": counts["malformed"],
        "empty": counts["empty"],
        "valid_rate": counts["valid"] / n,
    }


def verified_export(directory, cases, native, label):
    summary, per_case = export_summary(directory, cases)
    if summary["rows"] != len(cases) or set(per_case) != set(cases):
        raise ValueError(f"{label}: the export is missing scored cases")
    if abs(native - summary["reference_based"]["mean"]) > 1e-6:
        raise ValueError(f"{label}: native score does not reconcile with exported cases")
    return per_case, validated_predictions(directory / "predictions.jsonl", cases)


def scored_slices(scores, cases_by_slice, predictions):
    return {
        name: {**subset_scores(scores, selected), "schema": count_schema(predictions, selected)}
        for name, selected in cases_by_slice.items()
    }


def checkpoints(runs, cases, arms, subsets, by_source, training_configuration):
    values, scores = {}, {}
    requested = training_configuration["requested_student"]
    for label in ARMS:
        directory = runs / label
        config = directory / "config.yaml"
        job = directory / "job_description.json"
        metrics_path = directory / "metrics.json"
        predictions_path = directory / "predictions.jsonl"
        config_bytes = config.read_bytes()
        native_digest = sha256(config_bytes).hexdigest()
        native_tuning, restored_digest = batch_schedule(config_bytes)
        if native_tuning != requested["tuning"]:
            raise ValueError(f"{label}: native training batch schedule differs from the requested configuration")
        if native_digest == requested["config_sha256"]:
            serialization = "Exact requested YAML"
        elif restored_digest == DISTIL_SERIALIZED_4X4_SHA:
            serialization = "Verified Distil SLM serialization"
        else:
            raise ValueError(f"{label}: native training configuration differs from the verified configuration")
        job_digest = artifact_sha(job)
        if job_digest != training_configuration["job_description_sha256"]:
            raise ValueError(f"{label}: native task or judge rubric differs from the frozen dataset")

        metrics = read_document(metrics_path)
        base, tuned = (native_score(metrics, kind, label) for kind in ("base", "tuned"))
        per_case, predictions = verified_export(directory, cases, tuned, label)
        scores[label] = per_case
        values[label] = {
            "training": arms[label],
            "native_base": base,
            "native_tuned": tuned,
            "supplementary_native_metrics": {
                kind: supplementary_metrics(metrics[f"{kind}_model_performance"]) for kind in ("base", "tuned")
            },
            "native_test_rows": len(cases),
            "base_to_tuned_pp": 100 * (tuned - base),
            "matched": scored_slices(per_case, subsets, predictions),
            "by_source": scored_slices(per_case, by_source, predictions),
            "native_training_configuration": {"tuning": native_tuning, "serialization": serialization},
            "export_sha256": {
                "metrics": artifact_sha(metrics_path),
                "predictions": artifact_sha(predictions_path),
                "effective_config": native_digest,
                "job_description": job_digest,
            },
        }
    return values, scores


def teacher_results(runs, cases, subsets, by_source, *, expected_metadata=None):
    repeats, predictions_by_repeat = {}, []
    for label in TEACHER_REPEATS:
        directory = runs / label
        if expected_metadata is not None and metadata_digests(directory) != expected_metadata:
            raise ValueError(f"{label}: teacher configuration, task or judge rubric differs from the frozen dataset")
        metrics_path = directory / "metrics.json"
        predictions_path = directory / "predictions.jsonl"
        metrics = read_document(metrics_path)
        native = native_score(metrics, "teacher", label)
        per_case, predictions = verified_export(directory, cases, native, label)
        predictions_by_repeat.append(per_case)
        repeats[label] = {
            "native_score": native,
            "supplementary_native_metrics": supplementary_metrics(metrics["teacher_performance"]),
            "native_test_rows": len(cases),
            "matched": scored_slices(per_case, subsets, predictions),
            "by_source": scored_slices(per_case, by_source, predictions),
            "export_sha256": {
                "metrics": artifact_sha(metrics_path),
                "predictions": artifact_sha(predictions_path),
            },
        }
    teacher_per_case = {
        case_id: mean(scores[case_id] for scores in predictions_by_repeat)
        for case_id in cases
    }
    return {
        "model": JUDGE,
        "repeats": repeats,
        "native_mean": mean(run["native_score"] for run in repeats.values()),
        "matched": {name: subset_scores(teacher_per_case, selected) for name, selected in subsets.items()},
        "by_source": {name: subset_scores(teacher_per_case, selected) for name, selected in by_source.items()},
    }, predictions_by_repeat


def evaluation_slices(cases, anchor):
    subsets = {
        "all": cases,
        "common": anchor,
        "additional": {key: case for key, case in cases.items() if key not in anchor},
    }
    by_source = {
        source: {key: case for key, case in cases.items() if case.source_type == source}
        for source in SOURCES if any(case.source_type == source for case in cases.values())
    }
    return subsets, by_source


def summarize(runs, cases, anchor, arms, artifacts, training_configuration, *, teacher_repeats=False):
    subsets, by_source = evaluation_slices(cases, anchor)
    checkpoints_by_arm, scores = checkpoints(runs, cases, arms, subsets, by_source, training_configuration)
    comparisons = []
    for new, baseline, label in COMPARISONS:
        diffs = {}
        for key, selected in {**subsets, **by_source}.items():
            a = subset_scores(scores[new], selected)["mean"]
            b = subset_scores(scores[baseline], selected)["mean"]
            diffs[key] = {"change_pp": 100 * (a - b), **paired_interval(scores[new], [scores[baseline]], selected)}
        comparisons.append({"variant": new, "baseline": baseline, "label": label, "matched": diffs})
    results = {
        "model": MODEL,
        "metric": METRIC,
        "judge_model": JUDGE,
        "native_base_reporting": "Aggregate score for the complete test only",
        "bootstrap": "10,000 paired bootstrap resamples stratified by source",
        "evaluation_artifacts": artifacts,
        "evaluation_counts": {key: len(selected) for key, selected in {**subsets, **by_source}.items()},
        "training_configuration": training_configuration,
        "arms": checkpoints_by_arm,
        "comparisons": comparisons,
    }
    if teacher_repeats:
        dataset_metadata = {
            "config.yaml": training_configuration["dataset"]["config_sha256"],
            "job_description.json": training_configuration["job_description_sha256"],
        }
        teacher, teacher_scores = teacher_results(runs, cases, subsets, by_source, expected_metadata=dataset_metadata)
        teacher["metadata_sha256"] = dataset_metadata
        results["teacher"] = teacher
        for label, arm in checkpoints_by_arm.items():
            arm["full_test_teacher_gap"] = {
                "student_minus_teacher_pp": 100 * (arm["matched"]["all"]["mean"] - teacher["matched"]["all"]["mean"]),
                **paired_interval(scores[label], teacher_scores, cases),
            }
    if set(by_source) == set(SOURCES):
        results["secondary_measure"] = "Descriptive mean of eight source scores with equal weight per source"
        scored_runs = list(checkpoints_by_arm.values())
        if teacher_repeats:
            scored_runs.extend([teacher, *teacher["repeats"].values()])
        for run in scored_runs:
            run["equal_weight_eight_source_mean"] = mean(values["mean"] for values in run["by_source"].values())
    return results


def repeat_means(first, second):
    return {
        "run_1": round(first, 10),
        "run_2": round(second, 10),
        "repeat_mean": round(mean((first, second)), 10),
        "run_2_minus_run_1_pp": round(100 * (second - first), 8),
    }


def checked_job_id(runs, label, result, supplied_id=None):
    receipt = read_document(runs.parent / "collected" / f"{label}.json")
    job_id = str(UUID(receipt["job_id"]))
    kind = "teacher-evaluation" if label in TEACHER_REPEATS else "slm"
    if (receipt["name"] != label or receipt["kind"] != kind or receipt["status"] != "JOB_SUCCESS"
            or receipt["rows"] != result["native_test_rows"]
            or receipt["sha256"] != result["export_sha256"]["predictions"]
            or (supplied_id is not None and supplied_id != job_id)):
        raise ValueError(f"{label}: the terminal job receipt does not match its prediction export")
    return job_id


def summarize_teacher_repeats(assembly, manifest, runs, supplied_jobs):
    if any(label not in TEACHER_REPEATS for label in supplied_jobs):
        raise ValueError("teacher-only output accepts job IDs for GLM repeats")
    cases, anchor, artifacts = read_evaluation(assembly, manifest)

    baseline = assembly / "baseline"
    effective_hashes = metadata_digests(baseline)
    if effective_hashes["config.yaml"] != DATASET_CONFIG_SHA:
        raise ValueError("expected the frozen dataset configuration for the teacher")
    config = (baseline / "config.yaml").read_text(encoding="utf-8-sig")
    for field in (TEACHER_FIELD, JUDGE_FIELD):
        if [match.strip().strip("\"'") for match in field.findall(config)] != [JUDGE]:
            raise ValueError(f"expected {JUDGE} as both teacher and reference judge")
    description = read_document(baseline / "job_description.json")
    for key in ("task_description", "llm_as_a_judge_instructions"):
        if not isinstance(description[key], str) or not description[key].strip():
            raise ValueError(f"missing frozen {key}")

    subsets, by_source = evaluation_slices(cases, anchor)
    teacher, _ = teacher_results(runs, cases, subsets, by_source, expected_metadata=effective_hashes)
    repeats = {}
    seen = set()
    for label, run in teacher["repeats"].items():
        job_id = checked_job_id(runs, label, run, supplied_jobs.get(label))
        if job_id in seen:
            raise ValueError(f"{label}: the same teacher job was assigned to two repeats")
        seen.add(job_id)
        repeats[label] = {
            "distil_job_id": job_id,
            "native_score": run["native_score"],
            "seven_array_schema": run["matched"]["all"]["schema"],
            "export_sha256": run["export_sha256"],
        }

    results = {
        "scope": "Interim teacher reference evaluation",
        "model": JUDGE,
        "judge_model": JUDGE,
        "metric": METRIC,
        "units": "Scores are fractions from 0 to 1. Changes are percentage points.",
        "evaluation_artifacts": artifacts,
        "effective_metadata_sha256": effective_hashes,
        "repeats": repeats,
    }
    groups = {
        "matched": {"all": "Full benchmark", "common": "Original test", "additional": "Additional notes"},
        "by_source": {key: name for key, (name, _) in SOURCES.items()},
    }
    for group, names in groups.items():
        results[group] = {
            key: {
                "label": name,
                "n": teacher[group][key]["expected"],
                **repeat_means(*(run[group][key]["mean"] for run in teacher["repeats"].values())),
            }
            for key, name in names.items()
        }
    results["equal_weight_eight_source_mean"] = repeat_means(*(
        mean(row[field] for row in results["by_source"].values()) for field in ("run_1", "run_2")
    ))
    results["interpretation"] = [
        "Both runs used the same notes, stored references, GLM 5.3 teacher and GLM 5.3 judge.",
        "Scores measure agreement with study references. The benchmark includes simulated notes, and clinician-validated accuracy remains unmeasured.",
        "Differences describe these two observed runs. Variation across future runs is unknown.",
    ]
    return results


def draw_teacher_repeats(results, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = [results["matched"]["all"], *results["by_source"].values()]
    rows_y = list(range(len(rows)))
    styles = (("Run 1", "run_1", -0.14, "o", "#176087"), ("Run 2", "run_2", 0.14, "s", "#a44719"))
    title = "GLM 5.3 reference evaluation repeats"
    with plt.rc_context(PLOT_RC):
        fig, (ax, table) = plt.subplots(1, 2, figsize=(9.2, 5.9), width_ratios=(2.1, 1), sharey=True)
        fig.subplots_adjust(left=0.265, right=0.957, top=0.74, bottom=0.215, wspace=0.09)
        fig.text(0.045, 0.930, title, fontsize=19, fontweight="bold", va="top")
        fig.text(0.045, 0.866, "Frozen clinical handover benchmark across eight sources", fontsize=10, va="top")

        for axis in (ax, table):
            axis.axhspan(-0.47, 0.47, color="#eef3f6", lw=0, zorder=0)
            axis.axhline(0.53, color="#d6e0e6", lw=0.8, zorder=0)
        offsets = [style[2] for style in styles]
        for index, row in enumerate(rows):
            ax.plot((100 * row["run_1"], 100 * row["run_2"]), [index + offset for offset in offsets],
                    color="#8498a4", lw=1.1, zorder=2)
        legend = []
        for name, field, offset, marker, color in styles:
            ax.scatter([100 * row[field] for row in rows], [index + offset for index in rows_y],
                       color=color, marker=marker, s=35, edgecolor="white", linewidth=0.55, zorder=3)
            legend.append(Line2D([], [], marker=marker, markersize=6, linestyle="none", color=color, label=name))
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.258, 0.811), ncol=2, frameon=False)
        ax.set_yticks(rows_y, [f"{row['label']} (n={row['n']})" for row in rows])
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set(xlabel="Reference-based judge score (%)", xlim=(0, 100), xticks=range(0, 101, 20),
               ylim=(len(rows) - 0.45, -0.55))
        ax.grid(axis="x", color="#e4ebef", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9aaaae")

        table.set(xlim=(0, 1))
        table.axis("off")
        columns = (0.22, 0.50, 0.98)
        for x, label in zip(columns, ("Run 1", "Run 2", "Change (pp)"), strict=True):
            table.text(x, 1.032, label, fontsize=9, fontweight="bold", ha="right", transform=table.transAxes)
        for index, row in enumerate(rows):
            values = (
                (f"{100 * row['run_1']:.2f}", styles[0][4]),
                (f"{100 * row['run_2']:.2f}", styles[1][4]),
                (f"{row['run_2_minus_run_1_pp']:+.2f}".replace("-", "−"), "#193545"),
            )
            for x, (value, color) in zip(columns, values, strict=True):
                table.text(x, index, value, color=color, fontsize=9.5, ha="right", va="center",
                           fontweight="bold" if index == 0 else "normal")

        fig.text(0.045, 0.087, "Both runs used the same notes and references. GLM 5.3 also served as the judge.",
                 fontsize=9, color="#516571")
        fig.text(0.045, 0.049, "Change is run 2 minus run 1. The full-benchmark mean weights each note equally.",
                 fontsize=9, color="#516571")
        save_svg(fig, path, Title=title, Description="Two reference-based scores by source with matched note counts.")
        plt.close(fig)


def draw_full_scores(results, path):
    import matplotlib.pyplot as plt

    arms = results["arms"]
    teacher = results.get("teacher", {})
    chart = {
        "students": {label: {"base": arm["native_base"], "tuned": arm["native_tuned"],
                             "gain_pp": arm["base_to_tuned_pp"]} for label, arm in arms.items()},
        "teacher": {label: {"score": run["native_score"]} for label, run in teacher.get("repeats", {}).items()},
        "teacher_mean": teacher.get("native_mean"),
        "test_rows": results["evaluation_counts"]["all"],
    }
    row_labels = {label: f"{display} ({arms[label]['training']['rows']:,})"
                  for label, (_, display, _) in ARMS.items()}
    with plt.rc_context(PLOT_RC):
        score_chart(chart, path, row_labels=row_labels)


def draw_source_scores(results, path):
    import matplotlib.pyplot as plt

    keys = [source for source in SOURCES if source in results["evaluation_counts"]]
    centers = list(range(len(keys)))
    teacher = results.get("teacher")
    offsets, bar_height = ((-0.32, -0.11, 0.10), 0.18) if teacher else ((-0.25, 0, 0.25), 0.23)
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(9, 6.2), layout="constrained")
        for offset, (label, (_, display, color)) in zip(offsets, ARMS.items(), strict=True):
            scores = results["arms"][label]["by_source"]
            bars = ax.barh(
                [point + offset for point in centers], [100 * scores[key]["mean"] for key in keys],
                height=bar_height, label=display, color=color,
            )
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        if teacher:
            points = [100 * teacher["by_source"][key]["mean"] for key in keys]
            positions = [point + 0.31 for point in centers]
            ax.scatter(points, positions, marker="D", s=25, color="#443456", zorder=3,
                       label="GLM 5.3 mean (two repeats)")
            for value, position in zip(points, positions, strict=True):
                ax.annotate(f"{value:.1f}", (value, position), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=8)
        ax.set_yticks(centers, [f"{SOURCES[key][0]} (n={results['evaluation_counts'][key]})" for key in keys])
        ax.set(
            title="Qwen3.5-4B and GLM 5.3 judge scores by source" if teacher else "Qwen3.5-4B judge scores by source",
            xlabel="Reference-based judge score (%)",
            xlim=(0, 108),
            xticks=(0, 20, 40, 60, 80, 100),
        )
        ax.invert_yaxis()
        ax.grid(axis="x", color="#e8eef2")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4 if teacher else 3, frameon=False)
        save_svg(fig, path, Title="Reference-based scores by evaluation source")
        plt.close(fig)


def draw_differences(results, path):
    import matplotlib.pyplot as plt

    counts = results["evaluation_counts"]
    names = {**SPLIT_LABELS, **{key: label for key, (label, _) in SOURCES.items()}}
    keys = [key for key in names if key in counts]
    centers = list(range(len(keys)))
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(9.5, 6.85), layout="constrained")
        styles = ((-0.14, "#007d74", "o"), (0.14, "#a55718", "s"))
        for (offset, color, marker), pair in zip(styles, results["comparisons"], strict=True):
            intervals = [pair["matched"][key]["confidence_interval_95_pp"] for key in keys]
            changes = [pair["matched"][key]["change_pp"] for key in keys]
            positions = [value + offset for value in centers]
            ax.hlines(positions, [low for low, _ in intervals], [high for _, high in intervals],
                      color=color, lw=1.65)
            ax.scatter(changes, positions, color=color, marker=marker, s=29, label=pair["label"], zorder=3)
        ax.set_yticks(centers, [f"{names[key]} (n={counts[key]})" for key in keys])
        ax.set(title="Paired change in handover judge scores", xlabel="Difference (percentage points)")
        ax.axvline(0, color="#748590", lw=1, linestyle="--", zorder=0)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#e8eef2")
        ax.set_axisbelow(True)
        ax.margins(x=0.10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
        save_svg(fig, path, Title="Matched differences with paired 95% bootstrap intervals")
        plt.close(fig)


def loss_data(logs, job_ids):
    traces = {}
    for label in ARMS:
        identifier = job_ids.get(label)
        path = logs / f"{label}.log"
        if not path.is_file() and identifier:
            path = logs / f"{identifier}.log"
        traces[label] = extract(path, identifier, include_timing=True)
    if len({trace["raw_log_sha256"] for trace in traces.values()}) != len(traces):
        raise ValueError("a worker log was assigned to more than one arm")
    return traces


def write_loss_points(path, losses, arms):
    write_json(path, {
        "source": "Distil Labs SLM worker logs",
        "model": MODEL,
        "point_fields": ["logged_epoch", "training_loss"],
        "runs": {
            label: {"training_rows": arms[label]["rows"], **trace}
            for label, trace in losses.items()
        },
    })


def draw_loss(losses, arms, path):
    import matplotlib.pyplot as plt

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        for (label, trace), (color, linestyle) in zip(losses.items(), STYLES[:len(losses)], strict=True):
            epochs, loss = zip(*trace["points"], strict=True)
            display = f"{ARMS[label][1]} ({arms[label]['rows']:,} rows)"
            ax.plot(epochs, loss, label=display, color=color, linestyle=linestyle, lw=1.8)
        ax.set(
            title="Qwen3.5-4B supervised fine-tuning loss",
            xlabel="Logged training epoch",
            ylabel="Training loss",
        )
        ax.grid(axis="y", color="#e8eef2")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", frameon=False)
        save_svg(fig, path, Title="Distil worker logged numeric training loss")
        plt.close(fig)


def published_loss_data(study, artifact):
    runs, summaries = artifact["runs"], study["training_loss"]
    if (study["training_loss_points_artifact"] != "expanded-training-loss.json"
            or artifact["source"] != "Distil Labs SLM worker logs" or artifact["model"] != MODEL
            or artifact["point_fields"] != ["logged_epoch", "training_loss"]
            or set(runs) != set(ARMS) or set(summaries) != set(ARMS)):
        raise ValueError("published loss data must cover all three final training arms")

    job_ids, trace_hashes = set(), set()
    for label in ARMS:
        trace, arm = runs[label], study["arms"][label]
        job_id, trace_hash = trace["run_id"], trace["raw_log_sha256"]
        metadata = {key: value for key, value in trace.items() if key not in {"points", "training_rows"}}
        if (job_id != arm["distil_job_id"] or str(UUID(job_id)) != job_id or job_id in job_ids
                or re.fullmatch(r"[0-9a-f]{64}", trace_hash) is None or trace_hash in trace_hashes
                or trace["training_rows"] != arm["training"]["rows"] or metadata != summaries[label]):
            raise ValueError(f"{label} published loss trace, job ID, or training count differs from the study aggregate")
        job_ids.add(job_id)
        trace_hashes.add(trace_hash)
        points = trace["points"]
        if (not isinstance(points, list) or not points or type(trace["unique_points"]) is not int
                or len(points) != trace["unique_points"]
                or any(not isinstance(point, list) or len(point) != 2 or not all(map(numeric, point))
                       or point[0] <= 0 or point[1] < 0 for point in points)
                or any(left[0] >= right[0] for left, right in zip(points, points[1:]))
                or points[0][0] != trace["first_logged_epoch"] or points[-1][0] != trace["last_logged_epoch"]
                or not numeric(trace["completed_epoch"]) or points[-1][0] > trace["completed_epoch"]):
            raise ValueError(f"{label} published loss points do not match the reported count and epoch span")
    return {label: runs[label] for label in ARMS}


def plot_published(directory, out):
    from expanded_audit import ARMS as AUDIT_ARMS, CHALLENGE_LABELS, JUDGE as AUDIT_JUDGE, draw_audit
    from expanded_cloud import training_figure

    study_path = directory / "expanded-study.json"
    loss_path = directory / "expanded-training-loss.json"
    composition_path = directory / "expanded-data.json"
    audit_path = directory / "expanded-independent-audit.json"
    inputs = (study_path, loss_path, composition_path, audit_path)
    missing = [path.name for path in inputs if not path.is_file()]
    if missing:
        raise ValueError(f"missing final aggregate files in {directory} ({', '.join(missing)})")
    study, loss, composition, audit = (read_document(path) for path in inputs)

    counts = {"all": 585, "common": 400, "additional": 185, **{key: n for key, (_, n) in SOURCES.items()}}
    teacher = study["teacher"]
    if (study["model"] != MODEL or study["metric"] != METRIC or study["evaluation_counts"] != counts
            or set(study["arms"]) != set(ARMS) or teacher["model"] != JUDGE
            or set(teacher["repeats"]) != set(TEACHER_REPEATS)
            or [(row["variant"], row["baseline"]) for row in study["comparisons"]] != [(a, b) for a, b, _ in COMPARISONS]):
        raise ValueError("expanded-study.json does not describe the final three-arm study and teacher repeats")
    training = {label: study["arms"][label]["training"] for label in ARMS}
    shared_test = study["evaluation_artifacts"]["combined_test"]
    for label, (name, _, _) in ARMS.items():
        assembly = composition["assembled"]["arms"][name]
        cloud = composition["verified_cloud_datasets"][name]
        if (training[label] != assembly["train"] or assembly["train"] != cloud["train"]
                or shared_test != assembly["test"] or assembly["test"] != cloud["test"]
                or study["arms"][label]["distil_job_id"] != cloud["slm_id"]):
            raise ValueError(f"{label} does not bind the same training, test and model across the published aggregates")

    if (audit["judge"] != AUDIT_JUDGE or audit["cases_per_arm"] != 60 or set(audit["arms"]) != set(AUDIT_ARMS)
            or set(audit["challenge_slices"]) != set(CHALLENGE_LABELS)
            or audit["source_manifest_sha256"] != study["evaluation_artifacts"]["combined_manifest"]["sha256"]
            or audit["teacher_prediction_export_sha256"] != teacher["repeats"][TEACHER_REPEATS[0]]["export_sha256"]["predictions"]):
        raise ValueError("expanded-independent-audit.json does not match the study's held-out cases and teacher export")
    audit_rates = [(row[key], 60) for row in audit["arms"].values()
                   for key in ("source_grounded_passes", "critical_error_cases")]
    audit_rates += [(row["critical_error_cases"][label], 4) for row in audit["challenge_slices"].values() for label in AUDIT_ARMS]
    if any(metric["denominator"] != n or type(metric["numerator"]) is not int or not 0 <= metric["numerator"] <= n
           for metric, n in audit_rates):
        raise ValueError("expanded-independent-audit.json contains invalid audit numerators or denominators")
    losses = published_loss_data(study, loss)

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".plot-published-", dir=out.resolve()) as temporary:
        stage = Path(temporary)
        draw_full_scores(study, stage / "expanded-study-base-to-tuned.svg")
        draw_source_scores(study, stage / "expanded-study-sources.svg")
        draw_differences(study, stage / "expanded-study-paired.svg")
        draw_loss(losses, training, stage / "expanded-training-loss.svg")
        training_figure(argparse.Namespace(evidence=composition_path, out=stage / "expanded-training-data.svg"))
        draw_audit(audit, stage / "expanded-independent-audit.svg")
        for figure in stage.glob("*.svg"):
            figure.replace(out / figure.name)


def read_job_ids(entries):
    jobs = {}
    for entry in entries:
        key, _, identifier = entry.partition("=")
        if (key not in ARMS and key not in TEACHER_REPEATS) or key in jobs:
            raise ValueError(f"unexpected or repeated job label {key!r}")
        jobs[key] = str(UUID(identifier))
    if len(set(jobs.values())) != len(jobs):
        raise ValueError("a Distil job ID was assigned to more than one arm")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly", type=Path, default=RUN_ROOT / "assembly/final")
    parser.add_argument("--manifest", type=Path, default=RUN_ROOT / "assembly/locked/evaluation-manifest.jsonl")
    parser.add_argument("--runs", type=Path, default=RUN_ROOT / "results")
    parser.add_argument("--student-config", type=Path,
                        help="frozen SLM override YAML for every arm (defaults to the dataset config)")
    teacher_mode = parser.add_mutually_exclusive_group()
    teacher_mode.add_argument("--teacher-repeats", action="store_true",
                              help="verify and compare glm-reference-1 and glm-reference-2 beneath --runs")
    teacher_mode.add_argument("--teacher-only", action="store_true",
                              help="render the interim GLM report using --runs and its sibling collected receipts")
    teacher_mode.add_argument("--plot-published", type=Path, metavar="RESULTS_DIRECTORY",
                              help="redraw the six final figures from published aggregate JSON")
    parser.add_argument("--logs", type=Path, help="directory containing each <variant>.log worker log")
    parser.add_argument("--job-id", action="append", default=[], help="VARIANT=UUID")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.plot_published is not None:
            if args.logs or args.student_config or args.job_id:
                raise ValueError("--logs, --student-config and --job-id apply to native training exports")
            try:
                plot_published(args.plot_published, args.out)
            except (TypeError, AttributeError) as error:
                raise ValueError("published aggregate has an invalid structure") from error
            return
        jobs = read_job_ids(args.job_id)
        if args.teacher_only:
            if args.logs or args.student_config:
                raise ValueError("--logs and --student-config apply to student training outputs")
            results = summarize_teacher_repeats(args.assembly, args.manifest, args.runs, jobs)
            write_json(args.out / "expanded-glm-reference-interim.json", results)
            draw_teacher_repeats(results, args.out / "expanded-glm-reference-interim.svg")
            return
        if not args.teacher_repeats and any(label in TEACHER_REPEATS for label in jobs):
            raise ValueError("GLM repeat job IDs require --teacher-repeats")
        cases, anchor, arms, artifacts = read_assembly(args.assembly, args.manifest)
        training_configuration = read_training_configuration(args.assembly, args.student_config)
        results = summarize(args.runs, cases, anchor, arms, artifacts, training_configuration,
                            teacher_repeats=args.teacher_repeats)
        run_results = {**results["arms"], **results.get("teacher", {}).get("repeats", {})}
        for label, job_id in jobs.items():
            run_results[label]["distil_job_id"] = checked_job_id(args.runs, label, run_results[label], job_id)
        losses = loss_data(args.logs, jobs) if args.logs else None
        if losses:
            results["training_loss"] = {
                label: {key: value for key, value in trace.items() if key != "points"}
                for label, trace in losses.items()
            }
            results["training_loss_points_artifact"] = "expanded-training-loss.json"
        write_json(args.out / "expanded-study.json", results)
        draw_full_scores(results, args.out / "expanded-study-base-to-tuned.svg")
        draw_source_scores(results, args.out / "expanded-study-sources.svg")
        draw_differences(results, args.out / "expanded-study-paired.svg")
        if losses:
            write_loss_points(args.out / "expanded-training-loss.json", losses, arms)
            draw_loss(losses, arms, args.out / "expanded-training-loss.svg")
    except (OSError, ValueError, SyntaxError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
