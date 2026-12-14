"""Benchmark a local handover model, summarize a run or explore the results."""

import argparse
import json
from pathlib import Path
import sys
import time

from benchmark import DEFAULT_THRESHOLD, POLICIES, ROOT, SPLITS, check_prediction, digest, report, trials
from verifier import app, configure_model, local_model, model_args, predict, provenance


REFERENCE = ROOT / "recorded.json"
FORMAT = "handover-review-v1"


def selected(split):
    return [r for r in trials() if split == "all" or r["split"] == split]


def validate_saved(result):
    check_prediction(result)
    if "error" not in result and "scores" not in result:
        raise ValueError("A saved prediction must include all five label scores.")


def load_run(path):
    data = app.decode_json(path.read_bytes())
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("split") not in (*SPLITS, "all"):
        raise ValueError("Expected a complete handover review run.")
    rows = selected(data["split"])
    if data.get("trials_sha256") != digest(rows):
        raise ValueError("This run used different cases or labels.")
    results = data.get("predictions")
    if not isinstance(results, dict) or set(results) != {r["id"] for r in rows}:
        raise ValueError("Predictions must cover every selected trial exactly once.")
    if not isinstance(data.get("model"), dict) or not isinstance(data["model"].get("alias"), str):
        raise ValueError("Missing model identifier.")
    for row in rows:
        result = results[row["id"]]
        validate_saved(result)
        row["prediction"] = result
    return {"model": data["model"], "rows": rows, "split": data["split"]}


def measure(args):
    if not args.model:
        raise ValueError("Specify --artifact or a local --model with --runtime and --chat-template.")
    rows = selected(args.split)
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError("Choose a new --out file. Existing results are never overwritten.")
    meta = {"format": FORMAT, "model": provenance(args), "split": args.split, "trials_sha256": digest(rows)}
    # Keep an append-only progress file for long CPU runs. Only closed, complete runs can be replayed.
    progress = path.with_suffix(path.suffix + ".progress")
    results = {}
    if args.resume:
        with progress.open(encoding="utf-8") as stream:
            if app.decode_json(stream.readline()) != meta:
                raise ValueError("Model, prompt or cases differ from the interrupted run.")
            for line in stream:
                item = app.decode_json(line)
                if (not isinstance(item, dict) or set(item) != {"id", "prediction"}
                        or len(results) >= len(rows) or item["id"] != rows[len(results)]["id"]):
                    raise ValueError("Unexpected trial ID in progress file.")
                validate_saved(item["prediction"])
                results[item["id"]] = item["prediction"]
    elif progress.exists():
        raise ValueError("An interrupted run exists. Use --resume or choose another output.")
    started = time.monotonic()
    with local_model(args) as backend, progress.open("a" if args.resume else "x", encoding="utf-8") as log:
        if not args.resume:
            print(json.dumps(meta), file=log, flush=True)
        for i, row in enumerate(rows, 1):
            if row["id"] in results:
                continue
            result = predict(backend, row, batch=True)
            results[row["id"]] = result
            print(json.dumps({"id": row["id"], "prediction": result}), file=log, flush=True)
            if i == 1 or i % 10 == 0 or i == len(rows):
                unresolved = sum("error" in val for val in results.values())
                print(f"{i}/{len(rows)} · {unresolved} unresolved · {time.monotonic()-started:.1f} s", flush=True)
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump({**meta, "predictions": results}, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    load_run(path)
    progress.unlink()
    if all("error" in x for x in results.values()):
        raise RuntimeError("No usable predictions. Inspect the local server and model settings.")


def percentage(value):
    result = int(value)
    if not 0 <= result <= 100:
        raise argparse.ArgumentTypeError("Use a percentage from 0 to 100.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    dataset = sub.add_parser("cases", help="Write labeled JSONL to standard output")
    score = sub.add_parser("benchmark", help="Measure the selected trials on a local GGUF")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--resume", action="store_true")
    summary = sub.add_parser("report", help="Write JSON metrics and a threshold sweep to standard output")
    summary.add_argument("--policy", choices=POLICIES, default="label",
                         help="Use the top label or group all errors for exploratory analysis")
    serve = sub.add_parser("serve", help="Launch the loopback review desk")
    serve.add_argument("--port", type=int, default=8321)
    serve.add_argument("--open", action="store_true", help="Open the loopback address in the default browser")
    for command in (serve, score):
        model_args(command)
    for command in (dataset, score, summary):
        command.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    for command in (serve, summary):
        command.add_argument("--run", type=Path, default=REFERENCE)
        command.add_argument("--threshold", type=percentage, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    if args.action in ("serve", "benchmark"):
        configure_model(args)
    if args.action == "cases":
        for row in selected(args.split):
            print(json.dumps(row, sort_keys=True))
    elif args.action == "benchmark":
        measure(args)
    elif args.action == "report":
        run = load_run(args.run)
        rows = [r for r in run["rows"] if args.split in (r["split"], "all")]
        if not rows:
            raise ValueError("No rows for that split.")
        print(json.dumps({"model": run["model"], "split": args.split if args.split != "all" else run["split"],
                          **report(rows, args.threshold, args.policy)}, indent=2, allow_nan=False))
    else:
        from server import serve_local
        serve_local(args, load_run(args.run))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, app.AppError) as error:
        sys.exit(str(error))
