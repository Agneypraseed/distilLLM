"""Reproduce the Qwen SFT loss figures from archived Distil worker logs."""

import argparse
from ast import literal_eval
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from uuid import UUID

import matplotlib

from report import save_svg

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUNS = {
    "Qwen3.5-4B": "d4141cfb-d437-412a-a279-ce0db22e0f10",
    "Qwen3.5-2B": "c5029352-94d8-4bd6-bbc4-5840a0c48469",
    "Qwen3.5-0.8B": "c549453c-ad97-463f-bf6d-931899729876",
    "Qwen3-0.6B": "7cbe2884-40fa-4b07-9813-82c0a0391174",
}
STYLES = (
    ("#184969", "-"),
    ("#007d74", (0, (6, 2.5))),
    ("#a55718", (0, (5, 2, 1.4, 2))),
    ("#7c4087", (0, (2, 1.7))),
)
RECORD = re.compile(r"""\{(?=['"](?:loss|train_runtime)['"]\s*:)[^{}\r\n]+\}""")


def numeric(value):
    return type(value) in (float, int) and isfinite(value)


def extract(path, job_id, *, include_timing=False, source_bytes=None, allow_incomplete=False):
    raw = path.read_bytes() if source_bytes is None else source_bytes
    points = {}
    summaries = set()
    timings = set()
    timing_fields = ("train_runtime", "train_samples_per_second", "train_steps_per_second")
    numeric_records = 0
    for match in RECORD.finditer(raw.decode("utf-8")):
        entry = literal_eval(match.group())
        epoch = entry.get("epoch")
        if not numeric(epoch):
            continue  # The progress display also prints rounded strings.
        if "loss" in entry and {"grad_norm", "learning_rate"} <= entry.keys():
            loss = entry["loss"]
            if not numeric(loss) or loss < 0:
                raise ValueError(f"{path}: invalid training loss at epoch {epoch}")
            if epoch in points and points[epoch] != loss:
                raise ValueError(f"{path}: conflicting training losses at epoch {epoch}")
            points[epoch] = loss
            numeric_records += 1
        elif numeric(entry.get("train_loss")):
            summaries.add((epoch, entry["train_loss"]))
            if include_timing and all(numeric(entry.get(key)) and entry[key] > 0 for key in timing_fields):
                timings.add(tuple(entry[key] for key in timing_fields))
    if len(summaries) > 1 or (not allow_incomplete and (not points or not summaries)) or (summaries and not points):
        raise ValueError(f"{path}: expected logged training points and one consistent run summary")
    end_epoch, mean_loss = summaries.pop() if summaries else (None, None)
    first, last = (min(points), max(points)) if points else (None, None)
    if points and (first <= 0 or (end_epoch is not None and last > end_epoch)):
        raise ValueError(f"{path}: logged points exceed the recorded training span")
    result = {
        "run_id": job_id,
        "raw_log_sha256": sha256(raw).hexdigest(),
        "unique_points": len(points),
        "replayed_numeric_records": numeric_records - len(points),
        "first_logged_epoch": first,
        "last_logged_epoch": last,
        "completed_epoch": end_epoch,
        "whole_run_train_loss": mean_loss,
        "points": sorted(points.items()),
    }
    if len(timings) > 1:
        raise ValueError(f"{path}: conflicting numeric trainer timing summaries")
    if timings:
        result["cloud_trainer"] = dict(zip(timing_fields, timings.pop(), strict=True))
    return result


def render(data, path, *, title, subtitle):
    salt = "clinical-handover-5k-training-loss" if path.stem == "training-loss" else "clinical-handover-qwen-scaling-loss"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": "#172d3b",
        "axes.labelcolor": "#243d4a",
        "xtick.color": "#42545e",
        "ytick.color": "#42545e",
        "svg.fonttype": "none",
        "svg.hashsalt": salt,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), facecolor="white")
    fig.subplots_adjust(left=0.10, right=0.97, top=0.73, bottom=0.21, wspace=0.27)
    fig.text(0.10, 0.943, title, fontsize=17, weight="bold")
    fig.text(0.10, 0.895, subtitle, fontsize=10, color="#42545e")

    zoom_start = 0.25
    all_losses, zoom_losses = [], []
    handles = []
    for (model, run), (color, linestyle) in zip(data["models"].items(), STYLES, strict=True):
        epochs, losses = zip(*run["points"], strict=True)
        all_losses.extend(losses)
        zoom_losses.extend(loss for epoch, loss in run["points"] if epoch >= zoom_start)
        for ax in axes:
            line, = ax.plot(
                epochs, losses, label=model, color=color, linestyle=linestyle,
                linewidth=1.8, solid_capstyle="round", dash_capstyle="round",
            )
            if ax is axes[0]:
                handles.append(line)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.097, 0.852),
               ncol=4, frameon=False, borderaxespad=0, handlelength=2.9, columnspacing=2.4)

    for ax, heading in zip(axes, ("Full training trace", "Detail from epoch 0.25"), strict=True):
        ax.set_title(heading, loc="left", fontsize=10.5, weight="bold", pad=11)
        ax.set_xlabel("Logged training epoch", labelpad=8)
        ax.grid(axis="y", color="#e1e8eb", linewidth=0.7)
        ax.axvline(1, color="#c3cfd4", linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        ax.tick_params(axis="both", length=0, pad=6)
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color("#b5c3ca")
        ax.set_axisbelow(True)

    axes[0].set_ylabel("SFT training loss", labelpad=10)
    axes[0].set(xlim=(0, 2), ylim=(0, max(all_losses) * 1.07), xticks=(0, 0.5, 1, 1.5, 2))
    axes[1].set(xlim=(zoom_start, 2), ylim=(min(zoom_losses) * 0.79, max(zoom_losses) * 1.05),
                xticks=(0.25, 0.5, 1, 1.5, 2), xticklabels=("0.25", "0.5", "1", "1.5", "2"))
    coverages = {
        (run["unique_points"], run["first_logged_epoch"], run["last_logged_epoch"])
        for run in data["models"].values()
    }
    footer = "Lines connect the sampled loss values emitted by the training worker."
    if len(coverages) == 1:
        count, first, last = coverages.pop()
        footer = f"Each model has {count} sampled training loss values from epoch {first:g} to {last:g}."
    fig.text(0.10, 0.072, footer, fontsize=9, color="#42545e")
    save_svg(fig, path, Title=title, Description=footer)
    plt.close(fig)


def load_scaling_runs(path):
    runs = {}
    for row in json.loads(path.read_text(encoding="utf-8-sig"))["runs"]:
        model, size = row["model"], row["training_rows"]
        if model not in ("Qwen3.5-4B", "Qwen3.5-2B") or size not in (7000, 10000):
            raise ValueError(f"unexpected scaling variant {model} at {size} rows")
        label = f"{model} · {size:,}"
        if label in runs:
            raise ValueError(f"duplicate scaling variant {label}")
        runs[label] = (str(UUID(row["job_id"])), size)
    if len(runs) != len(STYLES):
        raise ValueError(f"expected {len(STYLES)} scaling variants")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, required=True, help="worker logs named <run-id>.log")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scaling-manifest", type=Path, help="cloud-runs.json for the four Qwen scaling variants")
    args = parser.parse_args()
    try:
        if args.scaling_manifest:
            runs = load_scaling_runs(args.scaling_manifest)
            stem = "qwen-scaling-loss"
            title = "Training loss by Qwen model and dataset size"
            subtitle = "7,000 and 10,000 training examples · two supervised fine-tuning epochs"
        else:
            runs = {model: (job_id, 5000) for model, job_id in RUNS.items()}
            stem = "training-loss"
            title = "Training loss across four Qwen students"
            subtitle = "5,000 training examples per model · two supervised fine-tuning epochs"

        data = {
            "source": "Distil Labs SLM worker logs",
            "fetch_command": "distil slm logs <run-id>",
            **({} if args.scaling_manifest else {"training_rows": 5000}),
            "point_fields": ["logged_epoch", "training_loss"],
            "models": {
                label: {
                    **extract(args.logs_dir / f"{job_id}.log", job_id),
                    **({"training_rows": size} if args.scaling_manifest else {}),
                }
                for label, (job_id, size) in runs.items()
            },
        }
        args.out_dir.mkdir(parents=True, exist_ok=True)
        render(data, args.out_dir / f"{stem}.svg", title=title, subtitle=subtitle)
        (args.out_dir / f"{stem}.json").write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
        )
    except (OSError, ValueError, SyntaxError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
