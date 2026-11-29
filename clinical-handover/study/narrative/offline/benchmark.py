"""Benchmark the selected narrative GGUF on Windows CPU using loopback only."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep

from export import checksum, load, require, verify_runtime, write_json
from tokenizer_check import probe_rows
from windows_memory import MemorySampler, hardware

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluate import structural


HOST = "127.0.0.1"
CHAT = "/v1/chat/completions"
THREADS = 6
STREAM_LIMIT = 16 * 1024**2


def as_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def numbered_spans(note):
    pieces = []
    for expected, line in enumerate(note.split("\n"), 1):
        match = re.fullmatch(r"\[(\d+)\] (.+)", line)
        require(match and int(match[1]) == expected, "A frozen note does not contain consecutive numbered evidence")
        pieces.append(match[2])
    return pieces


def checked_artifact(artifact):
    manifest = load(artifact / "export-manifest.json")
    model = artifact / manifest["model"]["filename"]
    descriptor = artifact / "job_description.json"
    template = artifact / "adapter" / "chat_template.jinja"
    require(model.name == "narrative-Q4_K_M.gguf" and model.parent == artifact, "Expected the verified narrative export")
    require(checksum(model) == manifest["model"]["sha256"] and model.stat().st_size == manifest["model"]["bytes"],
            "The narrative GGUF differs from the export")
    require(checksum(descriptor) == manifest["job_description_sha256"], "The native task descriptor changed")
    proof = manifest["tokenizer_final"]
    require(checksum(template) == proof["template_sha256"], "The archived chat template changed")
    return manifest, model, descriptor, template


def checked_inputs(artifact, cases_path, selection_path):
    manifest, model, descriptor, template = checked_artifact(artifact)
    proof = manifest["tokenizer_final"]
    selection = load(selection_path)
    cases_sha = checksum(cases_path)
    require(cases_sha == selection["selected_jsonl_sha256"] == proof["probe_cases_sha256"],
            "The CPU panel differs from the frozen, tokenizer-verified cases")
    system = load(descriptor)["task_description"]
    study_descriptor = Path(__file__).resolve().parents[1] / "job_description.json"
    study_descriptor_sha = selection.get("study_job_description_sha256", selection.get("study_task_sha256"))
    require(checksum(study_descriptor) == study_descriptor_sha and load(study_descriptor)["task_description"] == system,
            "The native generation prompt differs from the frozen study prompt")
    cases = []
    for (case_id, messages), row in zip(probe_rows(cases_path, system), selection["selected_cases"], strict=True):
        note = messages[1]["content"]
        require(case_id == row["case_id"] and sha256(note.encode("utf-8")).hexdigest() == row["numbered_note_sha256"],
                "An offline case differs from the preselected note")
        token_proof = proof["probes"]["prompt:" + case_id]
        require(token_proof["match"], "A full CPU prompt did not match the archived tokenizer")
        cases.append((case_id, row["source_type"], messages, numbered_spans(note), token_proof["tokens"]))
    require(len(cases) == len({row[1] for row in cases}) == 4, "Expected four independent source slices")
    return manifest, selection, model, template, cases


def available_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


class LocalServer:
    def __init__(self, port, token):
        self.port = port
        self.auth = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}

    def json(self, path, timeout, data=None, *, max_bytes=64 * 1024):
        connection = HTTPConnection(HOST, self.port, timeout=timeout)
        try:
            connection.request("GET" if data is None else "POST", path,
                               body=None if data is None else as_json(data), headers=self.auth)
            with connection.getresponse() as response:
                raw = response.read(max_bytes + 1)
                require(len(raw) <= max_bytes, "The local JSON response exceeded the size limit")
                return response.status, json.loads(raw)
        finally:
            connection.close()

    def ready(self, process, started, startup_limit, alias):
        while perf_counter() - started < startup_limit:
            require(process.poll() is None, f"llama-server exited during startup (code {process.returncode})")
            try:
                status, data = self.json("/health", 1)
            except (OSError, HTTPException, ValueError):
                sleep(0.1)
                continue
            if status == 200 and data.get("status") == "ok":
                seconds = perf_counter() - started
                status, data = self.json("/v1/models", 5)
                require(status == 200 and [entry["id"] for entry in data["data"]] == [alias], "Unexpected loopback model")
                return seconds
            sleep(0.1)
        raise TimeoutError("The pinned llama-server did not reach readiness")

    def completion(self, payload, raw, cap):
        pieces = []
        usage = timings = first_text = finish = status = None
        done = False
        started = perf_counter()
        size = 0
        connection = HTTPConnection(HOST, self.port, timeout=cap)
        error = None
        try:
            connection.request("POST", CHAT, body=as_json(payload), headers=self.auth)
            with connection.getresponse() as response, raw.open("xb") as capture:
                status = response.status
                if status != 200 or not response.getheader("Content-Type", "").startswith("text/event-stream"):
                    capture.write(response.read(64 * 1024))
                    raise RuntimeError(f"Unexpected completion status or content type ({status})")
                while line := response.readline(STREAM_LIMIT + 1):
                    elapsed = perf_counter() - started
                    size += len(line)
                    require(size <= STREAM_LIMIT and elapsed <= cap, "SSE response exceeded its size or time limit")
                    capture.write(line)
                    if not line.startswith(b"data:"):
                        continue
                    body = line[5:].strip()
                    if body == b"[DONE]":
                        done = True
                        break
                    event = json.loads(body)
                    require(isinstance(event, dict) and not event.get("error"), "llama-server sent an SSE error")
                    usage = event.get("usage") or usage
                    timings = event.get("timings") or timings
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        require(not delta.get("tool_calls") and not delta.get("reasoning_content"),
                                "Unexpected tool call or separate reasoning stream")
                        content = delta.get("content")
                        if content:
                            if first_text is None:
                                first_text = elapsed
                            pieces.append(content)
                        finish = choice.get("finish_reason") or finish
            require(done and isinstance(finish, str), "Stream closed without a finish event and DONE")
        except (OSError, ValueError, HTTPException, RuntimeError) as exc:
            error = str(exc)
        finally:
            connection.close()
        summary = {"http_status": status, "stream_complete": done, "finish_reason": finish, "error": error,
                   "wall_seconds": perf_counter() - started, "ttft_visible_seconds": first_text,
                   "native_usage": usage, "native_timings": timings}
        return "".join(pieces), summary


@contextmanager
def running_server(runtime_dir, model, template, context):
    port, alias, token = available_port(), "narrative-" + secrets.token_hex(12), secrets.token_urlsafe(32)
    server = LocalServer(port, token)
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = token
    command = [str(runtime_dir / "llama-server.exe"), "--model", str(model), "--alias", alias,
               "--host", HOST, "--port", str(port), "--offline", "--no-webui", "--log-disable",
               "--device", "none", "--n-gpu-layers", "0", "--no-kv-offload",
               "--ctx-size", str(context), "--threads", str(THREADS), "--threads-batch", str(THREADS),
               "--parallel", "1", "--no-cache-prompt", "--cache-ram", "0", "--no-context-shift",
               "--jinja", "--chat-template-file", str(template), "--reasoning", "off"]
    started = perf_counter()
    process = subprocess.Popen(command, cwd=runtime_dir, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        yield server, process, started, alias
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def rating(summary, report, spans, expected_count):
    usage = summary["native_usage"] or {}
    timings = summary["native_timings"] or {}
    cache_counts = {"usage": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "timings": timings.get("cache_n")}
    summary["cached_tokens"] = cache_counts
    if summary["error"] is None and (
        usage.get("prompt_tokens") != expected_count or timings.get("prompt_n") != expected_count
        or any(count not in (None, 0) for count in cache_counts.values())
    ):
        summary["error"] = "Native counters differed from the full uncached prompt"
    summary["structure"] = structural(report, spans, summary["finish_reason"])


def profile(samples):
    usable = [row for row in samples if row["error"] is None]
    natural = [row for row in usable if row["finish_reason"] == "stop"]
    output = {"requests": len(samples), "uncached_complete_streams": len(usable),
              "finish_reasons": dict(Counter(row["finish_reason"] or "none" for row in usable)),
              "schema_and_citations_valid_natural_stops": sum(
                  all(row["structure"][name] for name in ("paragraph_schema", "citations_in_range", "unique_citations_per_paragraph"))
                  for row in natural)}
    scalars = {
        "wall_seconds": lambda row: row["wall_seconds"],
        "ttft_visible_seconds": lambda row: row["ttft_visible_seconds"],
        "prefill_tokens_per_second": lambda row: (row["native_timings"] or {}).get("prompt_per_second"),
        "generation_tokens_per_second": lambda row: (row["native_timings"] or {}).get("predicted_per_second"),
        "sampled_peak_working_set_gib": lambda row: row["memory"]["sampled_peak_working_set_gib"],
    }
    for field, extract in scalars.items():
        values = [value for value in map(extract, usable) if type(value) in (int, float) and math.isfinite(value)]
        output[field] = {"n": len(values)}
        if values:
            output[field].update(min=min(values), median=median(values), max=max(values))
    return output


def benchmark(args):
    require(os.name == "nt", "Windows is required for these process memory counters")
    require(args.repeats in range(1, 11) and 0 < args.max_tokens < args.context, "Invalid context, generation cap or repeats")
    export, selection, model, template, cases = checked_inputs(args.artifact, args.cases, args.selection)
    if args.case_id:
        cases = [case for case in cases if case[0] == args.case_id]
        require(cases, "The requested case ID is absent from the verified timing panel")
    runtime = verify_runtime(args.runtime_dir, benchmark_only=True)
    require(runtime["files"]["llama-server.exe"] == export["runtime"]["files"]["llama-server.exe"],
            "The benchmark server differs from the export verification runtime")
    require(not args.out.is_relative_to(Path(__file__).resolve().parents[4]),
            "Keep raw model responses outside the Git checkout")
    args.out.mkdir(parents=True)
    settings = {"stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False,
                "temperature": 0.0, "seed": 42, "max_tokens": args.max_tokens,
                "tools": [], "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False}, "timings_per_token": True}
    samples = []
    result = {"schema_version": 1, "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "distil_job_id": export["distil_job_id"], "base_repo": export["base_repo"],
              "base_revision": export["base_revision"], "model": export["model"],
              "checkpoint_archive_sha256": export["checkpoint_archive_sha256"],
              "selection_sha256": checksum(args.selection), "cases_sha256": selection["selected_jsonl_sha256"],
              "job_description_sha256": export["job_description_sha256"], "hardware": hardware(), "runtime": runtime,
              "controls": {"local_host": HOST, "context": args.context, "generation_threads": THREADS,
                           "prompt_threads": THREADS, "gpu_layers": 0, "slots": 1, "repeats": args.repeats,
                           "single_case_id": args.case_id,
                           "runtime_empty_startup_warmup": True, "memory_sample_period_milliseconds": 50,
                           "sampling": settings},
              "measurements": samples, "startup_health_seconds": None, "error": None}
    try:
        with running_server(args.runtime_dir, model, template, args.context) as (server, process, started, alias):
            memory = MemorySampler(process.pid, 0.05)
            try:
                result["startup_health_seconds"] = server.ready(process, started, args.startup_timeout, alias)
                for repeat in range(args.repeats):
                    for index, (case_id, source, messages, spans, proven_tokens) in enumerate(cases):
                        offset = 1 + repeat * len(cases) + index
                        payload = {"model": alias, "messages": messages, **settings}
                        status, counted = server.json(CHAT + "/input_tokens", 30, payload)
                        count = counted.get("input_tokens")
                        require(status == 200 and count == proven_tokens, "Live Jinja input tokens differ from the verified prompt")
                        require(count + args.max_tokens <= args.context, "A frozen request exceeds the configured context")
                        transcript = args.out / f"{offset:02}-response.sse"
                        raw_model = args.out / f"{offset:02}-model.txt"
                        with memory.window() as window:
                            report, measured = server.completion(payload, transcript, args.request_timeout)
                        raw_model.write_bytes(report.encode("utf-8"))
                        rating(measured, report, spans, count)
                        row = {**measured, "ordinal": offset, "pass": repeat + 1,
                               "regime": "first request after readiness" if offset == 1 else "warm model",
                               "case_id": case_id, "source_type": source, "input_tokens": count, "memory": window,
                               "raw_sse": transcript.name, "raw_model": raw_model.name}
                        samples.append(row)
                        with (args.out / "measurements.jsonl").open("ab") as stream:
                            stream.write(as_json(row) + b"\n")
                        print(f"{offset}/{args.repeats * len(cases)} {source}: {row['wall_seconds']:.2f} s, {row['finish_reason']}",
                              flush=True)
            finally:
                result["process_memory"] = memory.close()
    except (ValueError, OSError, HTTPException, RuntimeError) as error:
        result["error"] = str(error)
    result["first_request"] = profile(samples[:1])
    result["warm_requests"] = profile(samples[1:])
    write_json(args.out / "run.json", result)
    require(result["error"] is None, f"Benchmark stopped. See {args.out / 'run.json'}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("artifact", "runtime-dir", "cases", "selection", "out"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--case-id", help="Generate only for this verified panel case")
    try:
        benchmark(parser.parse_args())
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Benchmark failed. {error}\n")
