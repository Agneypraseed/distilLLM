"""Freeze a short laptop timing panel from the four locked test sources."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


def digest(value):
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def jsonl_bytes(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                    for row in rows)


def select(dataset_manifest, out):
    manifest = json.loads(dataset_manifest.read_bytes())
    test = manifest["splits"]["test"]
    case_files = {}
    for name in ("inputs.jsonl", "manifest.jsonl"):
        data = (dataset_manifest.parent / "test" / name).read_bytes()
        if digest(data) != test["sha256"][name]:
            raise ValueError(f"Locked test digest differs for {name}")
        case_files[name] = [json.loads(line) for line in data.splitlines()]
    cases = []
    for row, metadata in zip(case_files["inputs.jsonl"], case_files["manifest.jsonl"], strict=True):
        user, = row["messages"]
        if (user["role"] != "user" or digest(user["content"]) != metadata["numbered_note_sha256"]
                or metadata["split"] != "test"
                or metadata["previous_exposure"] != "no_prior_case_or_family_match"):
            raise ValueError("The locked note and case metadata do not agree")
        key = {"case_id": metadata["case_id"], "source_type": metadata["source_type"], "messages": [user]}
        cases.append((len(user["content"].encode("utf-8")), metadata["case_id"], key))
    if len(cases) != test["rows"] or len({case_id for _, case_id, _ in cases}) != len(cases):
        raise ValueError("Test count or case IDs do not match the study lock")
    sources = set(test["sources"])
    if len(sources) != 4 or {row["source_type"] for _, _, row in cases} != sources:
        raise ValueError("Expected the four sources in the new narrative test")
    ordered = sorted(cases, key=lambda value: value[:2])
    shortest = ordered[0]
    longest_remaining = next(row for row in reversed(ordered) if row[2]["source_type"] != shortest[2]["source_type"])
    remaining = sorted(sources - {shortest[2]["source_type"], longest_remaining[2]["source_type"]})
    chosen = [(shortest, "shortest across all 200 cases"), (longest_remaining, "longest from any other source")]
    for quantile, source in zip((1, 2), remaining, strict=True):
        pool = [row for row in ordered if row[2]["source_type"] == source]
        row = pool[((len(pool) - 1) * quantile) // 3]
        chosen.append((row, f"within-source UTF-8 length quantile {quantile}/3"))
    chosen.sort(key=lambda item: item[0][:2])
    subset = jsonl_bytes([case[2] for case, _ in chosen])
    lock = {
        "select_version": "narrative-windows-cpu-v1",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "study_dataset_manifest_sha256": digest(dataset_manifest.read_bytes()),
        "study_job_description_sha256": manifest["prompt_sha256"],
        "test_source_file_sha256": test["sha256"],
        "test_size": len(cases),
        "test_source_counts": test["sources"],
        "method": ("Only locked user-note UTF-8 byte lengths and source labels. Ascending length, then case ID. "
                   "Take the global shortest and the longest from a different source, "
                   "then floor-ranked 1/3 and 2/3 length quantiles from the two remaining source names in alphabetical order. "
                   "Run in increasing input length. No reference or model output enters selection."),
        "selected_jsonl_sha256": digest(subset),
        "selected_cases": [{"case_id": c[1], "source_type": c[2]["source_type"], "numbered_note_bytes": c[0],
                            "numbered_note_sha256": digest(c[2]["messages"][0]["content"]), "rule": rule}
                           for c, rule in chosen],
    }
    out.mkdir(parents=True)
    (out / "cases.jsonl").write_bytes(subset)
    (out / "selection.json").write_bytes((json.dumps(lock, indent=2) + "\n").encode("utf-8"))
    print(f"Locked {len(chosen)} benchmark cases. JSONL SHA-256 {digest(subset)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    select(args.dataset_manifest, args.out)
