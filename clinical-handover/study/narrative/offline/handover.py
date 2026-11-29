"""Generate a cited handover from a UTF-8 note using the verified local model."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import unicodedata

from benchmark import CHAT, as_json, running_server
from export import checked_artifact, checksum, load, require, verify_runtime, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "offline"))
from narrative import NeedsRevision, format_response, request_for_note, revision_request


NOTE_LIMIT = 128 * 1024
BATCH_LIMIT = 8 * 1024**2
TERMINAL_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def validate_note(note):
    require(isinstance(note, str) and note.strip(), "The note must contain source text")
    require(len(note.encode("utf-8")) <= NOTE_LIMIT, "The note exceeds the supported UTF-8 size")
    require(not TERMINAL_CONTROLS.search(note), "The note contains unsupported control characters")


def read_note(name):
    if name == "-":
        data = sys.stdin.buffer.read(NOTE_LIMIT + 1)
    else:
        with Path(name).open("rb") as stream:
            data = stream.read(NOTE_LIMIT + 1)
    require(len(data) <= NOTE_LIMIT, "The note exceeds the supported UTF-8 size")
    note = data.decode("utf-8-sig")
    validate_note(note)
    return note


def read_batch(path, expected_sha=None):
    with path.open("rb") as stream:
        data = stream.read(BATCH_LIMIT + 1)
    require(len(data) <= BATCH_LIMIT, "The local JSONL batch exceeds the supported size")
    batch_sha = sha256(data).hexdigest()
    require(expected_sha is None or batch_sha == expected_sha, "The local JSONL batch differs from its frozen checksum")
    rows = []
    seen = set()
    for line in data.splitlines():
        row = json.loads(line)
        require(isinstance(row, dict), "Each JSONL line must be a case object")
        case_id, source = row.get("case_id"), row.get("source_type")
        require(isinstance(case_id, str) and case_id.strip() and case_id not in seen,
                "Each JSONL case must have a unique case_id")
        require(source is None or (isinstance(source, str) and source.strip()), "Invalid source_type")
        validate_note(row.get("note"))
        digest = sha256(row["note"].encode("utf-8")).hexdigest()
        require(row.get("note_sha256", digest) == digest, "A JSONL note differs from its checksum")
        seen.add(case_id)
        rows.append({"case_id": case_id, "source_type": source, "note_sha256": digest, "note": row["note"]})
    require(rows, "The JSONL batch is empty")
    return rows, batch_sha


def generate(server, alias, system, note, context, timeout, *, normalize_nfc):
    result = {"report": None, "attempts": [], "error": None, "normalized_for_inference": False}
    try:
        payload, evidence = request_for_note(note)
        payload["model"] = alias
        payload["messages"][0]["content"] = system
        source = payload["messages"][1]
        if normalize_nfc:
            normalized = unicodedata.normalize("NFC", source["content"])
            result["normalized_for_inference"] = normalized != source["content"]
            source["content"] = normalized
        for attempt_index in range(2):
            attempt = {"input_tokens": None, "http_status": None, "finish_reason": None, "content": None,
                       "generation_wall_seconds": None}
            for message in payload["messages"]:
                role = message["role"]
                attempt[f"{role}_content_sha256"] = sha256(message["content"].encode("utf-8")).hexdigest()
            result["attempts"].append(attempt)
            status, budget = server.json(CHAT + "/input_tokens", 30, payload)
            tokens = budget.get("input_tokens") if isinstance(budget, dict) else None
            require(status == 200 and type(tokens) is int and tokens > 0, "The local model could not count input tokens")
            attempt["input_tokens"] = tokens
            require(tokens + payload["max_tokens"] < context, "The note exceeds the model context. Shorten the note.")
            started = perf_counter()
            try:
                status, response = server.json(CHAT, timeout, payload, max_bytes=1024**2)
            finally:
                attempt["generation_wall_seconds"] = perf_counter() - started
            attempt["http_status"] = status
            require(status == 200, f"The local model returned HTTP {status}")
            choices = response.get("choices") if isinstance(response, dict) else None
            require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
                    "The local model returned an invalid completion")
            choice = choices[0]
            attempt["finish_reason"] = choice.get("finish_reason")
            message = choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                attempt["content"] = message["content"]
            require(attempt["finish_reason"] != "length", "The local model reached its output limit before finishing")
            require(attempt["finish_reason"] == "stop", "The local model did not finish the handover")
            require(isinstance(message, dict) and attempt["content"] and not message.get("reasoning_content"),
                    "The local model returned no usable handover content")
            try:
                result["report"] = format_response(response, evidence, review_relationships=attempt_index == 1)
                break
            except NeedsRevision as error:
                if attempt_index == 1:
                    raise ValueError(f"The revised handover could not be displayed. {error}") from None
                original_source = source.copy()
                payload = revision_request(payload, str(error))
                require(payload["messages"][1:] == [original_source], "The retry changed its source excerpts")
    except (HTTPException, OSError, ValueError) as error:
        result["error"] = str(error)
    return result


def printable(report):
    blocks = []
    for paragraph in report["paragraphs"]:
        lines = [paragraph["text"], "", "Source excerpts"]
        lines.extend(f"- {excerpt}" for excerpt in paragraph["evidence"])
        if paragraph.get("review"):
            lines.extend(["", "App review note", paragraph["review"]])
        blocks.append("\n".join(lines))
    return TERMINAL_CONTROLS.sub("", "\n\n".join(blocks))


def run_batch(output, manifest, batch_sha, rows, generate_case):
    counts = Counter()
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    with output.open("xb") as stream:
        for row in rows:
            result = generate_case(row["note"])
            status = "displayable" if result["report"] is not None else "failed"
            values = {key: value for key, value in row.items() if key != "note"}
            stream.write(as_json({**values, "status": status, **result}) + b"\n")
            stream.flush()
            counts[status] += 1
    write_json(summary_path, {
        "study_scope": "external local inference, separate from the locked study outcomes",
        "distil_job_id": manifest["distil_job_id"], "model_sha256": manifest["model"]["sha256"],
        "job_description_sha256": manifest["job_description_sha256"],
        "input_sha256": batch_sha, "output_sha256": checksum(output),
        "rows": len(rows), "displayable": counts["displayable"], "failed": counts["failed"],
    })
    print(f"{counts['displayable']}/{len(rows)} displayable handovers. See {summary_path}.", file=sys.stderr)
    return 1 if counts["failed"] else 0


def run(args):
    require(os.name == "nt", "The pinned Windows CPU runtime requires Windows")
    require(2048 <= args.context <= 32768 and 0 < args.timeout <= 1800, "Invalid local context or timeout")
    if args.batch is None:
        require(args.batch_out is None and args.batch_sha256 is None, "Batch controls require --batch")
        note = read_note(args.note or "-")
    else:
        require(args.batch_out is not None and not args.batch_out.is_relative_to(Path(__file__).resolve().parents[4]),
                "Select a private --batch-out outside the checkout")
        require(not args.batch_out.exists() and not args.batch_out.with_suffix(args.batch_out.suffix + ".summary.json").exists(),
                "Select a new --batch-out path")
        rows, batch_sha = read_batch(args.batch, args.batch_sha256)
        args.batch_out.parent.mkdir(parents=True, exist_ok=True)
    manifest, model, descriptor, template = checked_artifact(args.artifact)
    runtime = verify_runtime(args.runtime_dir, benchmark_only=True)
    require(runtime["files"]["llama-server.exe"] == manifest["runtime"]["files"]["llama-server.exe"],
            "The CPU server differs from the verified export runtime")
    task = load(descriptor)["task_description"]
    proof = manifest["tokenizer_final"]
    normalize = proof["trained_normalizer"] == {"type": "NFC"} and not proof["probes"]["decomposed_unicode"]["match"]
    with running_server(args.runtime_dir, model, template, args.context) as (server, process, started, alias):
        server.ready(process, started, args.timeout, alias)
        generate_case = partial(generate, server, alias, task, context=args.context, timeout=args.timeout,
                                normalize_nfc=normalize)
        if args.batch is not None:
            return run_batch(args.batch_out, manifest, batch_sha, rows, generate_case)
        result = generate_case(note)
    require(result["report"] is not None, result["error"] or "The local model returned no handover")
    if result["normalized_for_inference"]:
        print("The runtime received NFC Unicode. Source excerpts retain the input text.", file=sys.stderr)
    print(printable(result["report"]))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    resolved = lambda text: Path(text).resolve()
    parser.add_argument("--artifact", type=resolved, required=True)
    parser.add_argument("--runtime-dir", type=resolved, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--note", help="UTF-8 note file or - for stdin (default)")
    inputs.add_argument("--batch", type=resolved, help="Local JSONL with one unnumbered note per case")
    parser.add_argument("--batch-out", type=resolved, help="Write the separate research batch to a private JSONL path")
    parser.add_argument("--batch-sha256", help="Require the exact frozen batch file digest")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(run(parser.parse_args()))
    except (HTTPException, OSError, ValueError) as error:
        parser.exit(1, f"Handover failed. {error}\n")
