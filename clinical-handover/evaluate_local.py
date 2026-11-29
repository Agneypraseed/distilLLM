"""Score a labeled seven-section handover dataset against a local llama.cpp server."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

FIELDS = {
    "symptoms": {"finding", "status"},
    "history": {"finding", "subject", "status"},
    "observations": {"name", "value"},
    "medications": {"name", "status", "details"},
    "allergies": {"allergen", "status"},
    "uncertainty": None,
    "missing_information": None,
}
STATUSES = {
    "symptoms": {"present", "absent", "uncertain"},
    "history": {"reported", "denied"},
    "medications": {"current", "historical", "held", "stopped", "unknown"},
    "allergies": {"documented", "possible", "denied"},
}


def report_facts(report):
    if not isinstance(report, dict) or report.keys() != FIELDS.keys():
        raise ValueError("expected exactly the seven handover arrays")

    facts = Counter()
    for section, fields in FIELDS.items():
        entries = report[section]
        if not isinstance(entries, list):
            raise ValueError(f"{section} must be an array")
        for entry in entries:
            if fields is None:
                if not isinstance(entry, str) or not entry.strip():
                    raise ValueError(f"{section} must contain nonempty strings")
                normalized = " ".join(entry.casefold().split())
            else:
                if not isinstance(entry, dict) or entry.keys() != fields:
                    raise ValueError(f"incorrect fields in {section}")
                if not all(isinstance(value, str) for value in entry.values()):
                    raise ValueError(f"{section} fields must contain strings")
                if section in STATUSES and entry["status"] not in STATUSES[section]:
                    raise ValueError(f"invalid status in {section}")
                normalized = tuple(
                    (name, " ".join(value.casefold().split()))
                    for name, value in sorted(entry.items())
                )
            facts[(section, normalized)] += 1
    return facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="directory containing job_description.json and a labeled test.jsonl")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--row", type=int, help="evaluate only this 1-based test row")
    args = parser.parse_args()
    dataset = args.dataset
    system = json.loads((dataset / "job_description.json").read_text(encoding="utf-8"))[
        "task_description"
    ]
    rows = (dataset / "test.jsonl").read_text(encoding="utf-8").splitlines()
    if args.row is not None and not 1 <= args.row <= len(rows):
        parser.error(f"--row must be between 1 and {len(rows)}")
    opener = build_opener(ProxyHandler({}))
    records = []
    for number, row in enumerate(rows, 1):
        if args.row is not None and number != args.row:
            continue
        user, assistant = json.loads(row)["messages"]
        expected = json.loads(assistant["content"])
        reference_facts = report_facts(expected)
        payload = {
            "model": "local",
            "temperature": 0,
            "max_tokens": 512,
            "messages": [{"role": "system", "content": system}, user],
        }
        request = Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = perf_counter()
        with opener.open(request, timeout=90) as response:
            output = json.load(response)["choices"][0]["message"]["content"]
        elapsed = perf_counter() - start
        try:
            prediction = report_facts(json.loads(output))
            error = None
        except (TypeError, ValueError) as exc:
            prediction = Counter()
            error = str(exc)
        records.append({
            "row": number,
            "input": user["content"],
            "expected": expected,
            "output": output,
            "schema_error": error,
            "matched_facts": sum((prediction & reference_facts).values()),
            "reference_facts": sum(reference_facts.values()),
            "predicted_facts": sum(prediction.values()),
            "seconds": round(elapsed, 3),
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    valid = sum(record["schema_error"] is None for record in records)
    matches = sum(record["matched_facts"] for record in records)
    references = sum(record["reference_facts"] for record in records)
    latency = median(record["seconds"] for record in records)
    print(f"Valid handovers: {valid}/{len(records)}")
    print(f"Strict matching facts: {matches}/{references}")
    print(f"Median local latency: {latency:.2f} seconds")


if __name__ == "__main__":
    main()
