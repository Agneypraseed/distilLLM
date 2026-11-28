"""Reproduce the 5,000-row Qwen SFT loss figure from archived Distil worker logs."""

import argparse
from ast import literal_eval
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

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


def extract(path, job_id):
    raw = path.read_bytes()
    points = {}
    summaries = set()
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
    if not points or len(summaries) != 1:
        raise ValueError(f"{path}: expected logged training points and one consistent run summary")
    end_epoch, mean_loss = summaries.pop()
    if not 0 < min(points) <= max(points) <= end_epoch:
        raise ValueError(f"{path}: logged points exceed the recorded training span")
    return {
        "run_id": job_id,
        "raw_log_sha256": sha256(raw).hexdigest(),
        "unique_points": len(points),
        "replayed_numeric_records": numeric_records - len(points),
        "first_logged_epoch": min(points),
        "last_logged_epoch": max(points),
        "completed_epoch": end_epoch,
        "whole_run_train_loss": mean_loss,
        "points": sorted(points.items()),
    }


def render(data, path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": "#172d3b",
        "axes.labelcolor": "#243d4a",
        "xtick.color": "#42545e",
        "ytick.color": "#42545e",
        "svg.fonttype": "none",
        "svg.hashsalt": "clinical-handover-5k-training-loss",
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), facecolor="white")
    fig.subplots_adjust(left=0.10, right=0.97, top=0.73, bottom=0.21, wspace=0.27)
    title = "Training loss across four Qwen students"
    subtitle = "5,000 training examples per model · two supervised fine-tuning epochs"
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, required=True, help="worker logs named <run-id>.log")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = {
            "source": "Distil Labs SLM worker logs",
            "fetch_command": "distil slm logs <run-id>",
            "training_rows": 5000,
            "point_fields": ["logged_epoch", "training_loss"],
            "models": {
                model: extract(args.logs_dir / f"{job_id}.log", job_id)
                for model, job_id in RUNS.items()
            },
        }
        args.out_dir.mkdir(parents=True, exist_ok=True)
        render(data, args.out_dir / "training-loss.svg")
        (args.out_dir / "training-loss.json").write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
        )
    except (OSError, ValueError, SyntaxError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
