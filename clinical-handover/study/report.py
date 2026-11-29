"""Verify Distil exports and render the study's quantitative figures."""

import argparse
from collections import Counter, defaultdict
from io import StringIO
import json
from pathlib import Path
import statistics

from audit.study_audit import load_cases, message_contents, normalized_note, validated_predictions
from prepare import MODELS, read_rows, write_json


METRIC = "llm-as-a-judge"
TEACHERS = ("teacher-1", "teacher-2")
DISPLAY = {"teacher-1": "GLM 5.3", "GLM": "GLM 5.3", "LFM2.5-1.2B-Instruct": "LFM2.5-1.2B"}
DISTINCTIONS = {
    "Negation": ("negation_flip", "omitted_explicit_denial"),
    "Family attribution": ("family_history_attributed_to_patient", "patient_history_attributed_to_family", "omitted_family_attribution"),
    "Medication status": ("noncurrent_medication_made_current", "current_medication_made_noncurrent", "other_medication_status_error", "omitted_medication_status"),
    "Uncertainty": ("unconfirmed_diagnosis_made_confirmed", "unconfirmed_allergy_made_confirmed", "omitted_diagnostic_uncertainty", "omitted_allergy_uncertainty"),
    "Observations": ("missing_or_pending_observation_given_value", "recorded_observation_made_missing", "wrong_observation_value", "omitted_missing_or_pending_observation", "omitted_recorded_observation"),
    "Other": ("other_critical_assertion", "other_critical_omission"),
}


def export_summary(folder, cases):
    path = folder / "predictions.jsonl"
    predictions = validated_predictions(path, cases)
    by_note = {case.note: case for case in cases.values()}
    by_source = defaultdict(list)
    all_scores = []
    paired = {}
    for row in read_rows(path):
        note = normalized_note(message_contents(row["prompt"], "user"))
        score = row.get(METRIC)
        if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= 1:
            case = by_note[note]
            by_source[case.source_type].append(score)
            all_scores.append(score)
            paired[case.case_id] = score
    statuses = Counter(schema for _, schema in predictions.values())
    return {
        "rows": len(predictions),
        "json": {**statuses, "missing": len(cases) - len(predictions)},
        "reference_based": {"mean": statistics.mean(all_scores) if all_scores else None, "n": len(all_scores)},
        "by_source": {source: {"mean": statistics.mean(scores), "n": len(scores)} for source, scores in by_source.items()},
    }, paired


def paired_interval(student, teachers, cases):
    import numpy as np

    diffs = defaultdict(list)
    for case in cases.values():
        if case.case_id in student and all(case.case_id in teacher for teacher in teachers):
            mean_teacher = statistics.mean(teacher[case.case_id] for teacher in teachers)
            diffs[case.source_type].append(100 * (student[case.case_id] - mean_teacher))
    n = sum(map(len, diffs.values()))
    if n != len(cases):
        return {"n": n, "confidence_interval_95_pp": None}
    random = np.random.default_rng(919)
    sums = np.zeros(10000)
    for differences in diffs.values():
        values = np.asarray(differences)
        samples = random.integers(0, len(values), size=(len(sums), len(values)))
        sums += values[samples].sum(axis=1)
    return {
        "n": n,
        "confidence_interval_95_pp": (np.quantile(sums / n, [0.025, 0.975])).tolist(),
    }


def study_metrics(runs, cases):
    results = {"teacher": {}, "students": {}, "test_rows": len(cases)}
    scores = {}
    for name, folder in runs.items():
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8-sig"))
        export, scores[name] = export_summary(folder, cases)
        if name in TEACHERS:
            results["teacher"][name] = {"score": metrics["teacher_performance"][METRIC], "export": export}
        else:
            base = metrics["base_model_performance"][METRIC]
            tuned = metrics["tuned_model_performance"][METRIC]
            results["students"][name] = {"base": base, "tuned": tuned, "gain_pp": 100 * (tuned - base), "export": export}
    if results["teacher"]:
        mean = statistics.mean(run["score"] for run in results["teacher"].values())
        results["teacher_mean"] = mean
        for name, result in results["students"].items():
            result["tuned_minus_teacher_pp"] = 100 * (result["tuned"] - mean)
            if all(teacher in scores for teacher in TEACHERS):
                result["paired_teacher_gap"] = paired_interval(scores[name], [scores[teacher] for teacher in TEACHERS], cases)
    return results


def save_svg(figure, path, **metadata):
    output = StringIO()
    figure.savefig(output, format="svg", metadata={"Date": None, **metadata})
    markup = "\n".join(line.rstrip() for line in output.getvalue().splitlines())
    Path(path).write_text(markup + "\n", encoding="utf-8", newline="\n")


def score_chart(results, path, *, row_labels=None):
    import matplotlib.pyplot as plt

    if row_labels is None:
        row_labels = {name: DISPLAY.get(name, name) for name in MODELS}
    students = [(name, results["students"][name]) for name in row_labels if name in results["students"]]
    if not students:
        return
    fig, ax = plt.subplots(figsize=(9.2, 4.3), layout="constrained")
    if results["teacher"]:
        teacher = [100 * run["score"] for run in results["teacher"].values()]
        if max(teacher) != min(teacher):
            ax.axvspan(min(teacher), max(teacher), color="#dcdbdf", alpha=0.65)
        ax.axvline(100 * results["teacher_mean"], color="#575168", ls="--", lw=1.3, label="GLM 5.3 mean")
    for row, (name, result) in enumerate(students):
        base, tuned = 100 * result["base"], 100 * result["tuned"]
        ax.plot((base, tuned), (row, row), color="#aab7bf", zorder=2, lw=2)
        ax.scatter(base, row, color="#ffffff", edgecolor="#495963", zorder=3, s=44, label="Base" if row == 0 else None)
        ax.scatter(tuned, row, color="#156975", zorder=3, s=48, label="Fine-tuned" if row == 0 else None)
        ax.text(104, row, f"{result['gain_pp']:+.1f} pp", color="#224551", ha="left", va="center", fontsize=10)
    ax.set_yticks(range(len(students)), [row_labels[name] for name, _ in students])
    ax.set(xlim=(0, 114), xticks=range(0, 101, 20), xlabel="Distil reference-based judge score (%)")
    ax.invert_yaxis()
    ax.set_title(f"Fine-tuning gains on {results['test_rows']} held-out handover notes", loc="left", fontweight="bold")
    ax.grid(axis="x", color="#e9edf0")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.19), ncol=3, frameon=False)
    save_svg(fig, path)
    plt.close(fig)


def source_chart(results, path):
    import matplotlib.pyplot as plt

    sources = ("aci_bench", "synthetic_challenge")
    exports = [(name, [results["students"][name]["export"]]) for name in MODELS if name in results["students"]]
    if results["teacher"]:
        exports.insert(0, ("GLM 5.3 mean", [run["export"] for run in results["teacher"].values()]))
    if not exports or any(source not in run["by_source"] for _, group in exports for run in group for source in sources):
        return

    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    width = 0.78 / len(exports)
    centers = range(len(sources))
    colors = ("#575168", "#156975", "#a64e26", "#68638a", "#556c38", "#516471")
    for index, ((name, group), color) in enumerate(zip(exports, colors)):
        offset = (index - (len(exports) - 1) / 2) * width
        values = [100 * statistics.mean(run["by_source"][source]["mean"] for run in group) for source in sources]
        bars = ax.bar([center + offset for center in centers], values, width * 0.9, color=color, label=name)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in values], padding=3, fontsize=8)
    counts = [exports[0][1][0]["by_source"][source]["n"] for source in sources]
    ax.set_xticks(centers, [f"ACI-BENCH ({counts[0]} notes)", f"Synthetic challenges ({counts[1]} notes)"])
    ax.set(ylim=(0, 100), ylabel="Reference-based judge score (%)")
    ax.set_title("5,000-row students by evaluation source", loc="left", fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e9edf0")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    save_svg(fig, path)
    plt.close(fig)


def error_chart(audit, path):
    import matplotlib.pyplot as plt
    from matplotlib import colors

    models = [name for name in (audit["teacher"], *MODELS) if name in audit["models"]]
    denominators = []
    cells = []
    for name in models:
        grades = [row["grade"] for row in audit["models"][name]["cases"] if row["grade"] is not None]
        denominators.append(len(grades))
        cells.append([sum(bool(set(grade["critical_errors_by_type"]) & set(types)) for grade in grades) for types in DISTINCTIONS.values()])
    maximum = max(1, max(map(max, cells)))
    palette = colors.LinearSegmentedColormap.from_list("counts", ("#f4f8f8", "#0b5d69"))
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.imshow(cells, cmap=palette, vmin=0, vmax=maximum, aspect="auto")
    ax.set_xticks(range(len(DISTINCTIONS)), list(DISTINCTIONS), fontsize=9)
    ax.set_yticks(range(len(models)), [f"{DISPLAY.get(name, name)} (n={n})" for name, n in zip(models, denominators)])
    for row, counts in enumerate(cells):
        for col, count in enumerate(counts):
            ax.text(col, row, str(count), va="center", ha="center", color="white" if count > 0.58 * maximum else "#152f37")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Audited notes with a critical error in each category", loc="left", fontweight="bold", pad=15)
    save_svg(fig, path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="MODEL=directory with metrics.json and predictions.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    runs = {}
    for entry in args.run:
        name, folder = entry.split("=", 1)
        if name not in (*TEACHERS, *MODELS) or name in runs:
            parser.error(f"unexpected or repeated model name: {name}")
        runs[name] = Path(folder)
    results = study_metrics(runs, load_cases(args.test, args.manifest))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "results.json", results)
    score_chart(results, args.output / "base-to-tuned.svg")
    source_chart(results, args.output / "source-slices.svg")
    if args.audit:
        audit = json.loads(args.audit.read_text(encoding="utf-8-sig"))
        error_chart(audit, args.output / "critical-errors.svg")


if __name__ == "__main__":
    main()
