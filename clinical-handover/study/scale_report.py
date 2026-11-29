"""Compare Qwen training sizes on matched handover cases."""

import argparse
import json
from pathlib import Path
from statistics import mean

from audit.study_audit import QUOTAS, load_cases
from prepare import QWEN_MODELS, write_json
from report import METRIC, export_summary, paired_interval, save_svg


SIZES = (5000, 7000, 10000)
SCALE_SOURCES = (*QUOTAS, "primock57", "nhs_silver", "simsum")


def read_run(entry):
    label, path = entry.split("=", 1)
    model, size = label.rsplit("@", 1)
    if model not in QWEN_MODELS or int(size) not in SIZES:
        raise ValueError(f"unexpected model or training size: {label}")
    return model, int(size), Path(path)


def subset_scores(scores, cases):
    matched = {case_id: scores[case_id] for case_id in cases if case_id in scores}
    return {"mean": mean(matched.values()) if matched else None, "scored": len(matched), "expected": len(cases)}


def compare_runs(runs, anchor, scale, teacher_mean):
    if any(case_id not in scale or scale[case_id] != case for case_id, case in anchor.items()):
        raise ValueError("the scaling evaluation must contain the unchanged frozen benchmark")
    fresh = {case_id: case for case_id, case in scale.items() if case_id not in anchor}
    splits = {"anchor": anchor, **({"fresh": fresh} if fresh else {})}
    output = {"teacher_mean_on_anchor": teacher_mean, "students": {}}
    paired = {}
    for model, size, folder in runs:
        student = output["students"].setdefault(model, {})
        if size in student:
            raise ValueError(f"duplicate export for {model} at {size}")
        cases = anchor if size == 5000 else scale
        summary, scores = export_summary(folder, cases)
        if summary["rows"] != len(cases) or len(scores) != len(cases):
            raise ValueError(f"missing scored rows for {model} at {size}")
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8-sig"))
        tuned = metrics["tuned_model_performance"][METRIC]
        if abs(tuned - mean(scores.values())) > 1e-6:
            raise ValueError(f"aggregate and exported scores differ for {model} at {size}")
        subsets = {
            split: subset_scores(scores, members)
            for split, members in splits.items()
            if split == "anchor" or size != 5000
        }
        student[size] = {
            "native_base": metrics["base_model_performance"][METRIC],
            "native_tuned": tuned,
            "native_test_rows": len(cases),
            "json": summary["json"],
            "by_source": summary["by_source"],
            **subsets,
        }
        paired[(model, size)] = scores

    for model, student in output["students"].items():
        for low, high in ((5000, 7000), (5000, 10000), (7000, 10000)):
            if low not in student or high not in student:
                continue
            for split, cases in splits.items():
                if split not in student[low] or split not in student[high]:
                    continue
                a, b = student[low][split], student[high][split]
                student[high][f"change_from_{low}_{split}"] = {
                    "gain_pp": 100 * (b["mean"] - a["mean"]),
                    **paired_interval(paired[(model, high)], [paired[(model, low)]], cases),
                }
    return output


def draw(results, output):
    import matplotlib.pyplot as plt
    from cycler import cycler

    students = results["students"]
    specs = [("anchor", "Frozen benchmark (300 notes)")]
    if any("fresh" in run for student in students.values() for run in student.values()):
        specs.append(("fresh", "Fresh public holdout (100 notes)"))
    fig, axes = plt.subplots(1, len(specs), figsize=(4.7 * len(specs) + 0.7, 4), layout="constrained", squeeze=False)
    for ax, (split, title) in zip(axes[0], specs):
        ax.set_prop_cycle(cycler(color=["#156975", "#984621", "#594487", "#405561"], marker=["o", "s", "^", "D"]))
        for model, student in students.items():
            sizes = [size for size in SIZES if size in student and split in student[size]]
            if sizes:
                ax.plot(sizes, [100 * student[size][split]["mean"] for size in sizes], lw=2, label=model)
        teacher = results["teacher_mean_on_anchor"]
        if split == "anchor" and teacher is not None:
            ax.axhline(100 * teacher, color="#575168", ls="--", lw=1.1, label="GLM 5.3 mean")
        ticks = SIZES if split == "anchor" else SIZES[1:]
        ax.set_xticks(ticks, [f"{size:,}" for size in ticks])
        ax.set(title=title, ylim=(0, 100), xlabel="Training rows", ylabel="Reference-based judge score (%)")
        ax.grid(axis="y", color="#e9edf0")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    save_svg(fig, output)
    plt.close(fig)


def draw_source_scores(results, output):
    import matplotlib.pyplot as plt

    source_labels = {"aci_bench": "ACI-BENCH", "synthetic_challenge": "Challenges", "primock57": "PriMock57", "nhs_silver": "NHS Silver"}
    students = {name: student for name, student in results["students"].items() if 7000 in student and 10000 in student}
    sources = {
        source: label for source, label in source_labels.items()
        if all(source in student[size]["by_source"] for student in students.values() for size in (7000, 10000))
    }
    if not students or not sources:
        return
    fig, panels = plt.subplots(1, len(students), figsize=(4.7 * len(students) + 0.7, 4), sharey=True,
                              layout="constrained", squeeze=False)
    centers = range(len(sources))
    for ax, (name, student) in zip(panels[0], students.items()):
        for size, offset, color in ((7000, -0.18, "#156975"), (10000, 0.18, "#a64e26")):
            metrics = student[size]["by_source"]
            bars = ax.bar([center + offset for center in centers], [100 * metrics[source]["mean"] for source in sources],
                          width=0.34, label=f"{size:,} training rows", color=color)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
        labels = [f"{label}\n(n={student[7000]['by_source'][source]['n']})" for source, label in sources.items()]
        ax.set_xticks(centers, labels, fontsize=8)
        ax.set(ylim=(0, 100), title=name)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e9edf0")
        ax.spines[["top", "right"]].set_visible(False)
    panels[0][0].set_ylabel("Reference-based judge score (%)")
    handles, labels = panels[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=9, frameon=False)
    save_svg(fig, output)
    plt.close(fig)


def main():
    from matplotlib import rc_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-test", type=Path, required=True)
    parser.add_argument("--anchor-manifest", type=Path, required=True)
    parser.add_argument("--scale-test", type=Path, required=True)
    parser.add_argument("--scale-manifest", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="MODEL@ROWS=directory containing predictions and metrics")
    parser.add_argument("--teacher-mean", type=float, help="reference-based teacher mean on the original split, as a fraction")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    anchor = load_cases(args.anchor_test, args.anchor_manifest)
    scale = load_cases(args.scale_test, args.scale_manifest, accepted_sources=SCALE_SOURCES)
    results = compare_runs([read_run(entry) for entry in args.run], anchor, scale, args.teacher_mean)
    write_json(args.out / "qwen-scaling.json", results)
    with rc_context({"svg.hashsalt": "clinical-handover-qwen-scaling"}):
        draw(results, args.out / "qwen-scaling.svg")
        draw_source_scores(results, args.out / "qwen-scaling-sources.svg")


if __name__ == "__main__":
    main()
