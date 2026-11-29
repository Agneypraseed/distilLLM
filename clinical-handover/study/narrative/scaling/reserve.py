"""Carry approved narrative labels forward and stage the untouched training reserve."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cloud_inputs import STUDENTS, build
from cohort import approved_rows, pair
from data_build import encoded, message, read_rows, sha, write_locked
from evaluation.evaluate import load_cases, messages, user_message


def document(path):
    return json.loads(path.read_bytes())


def write_summary(path, value):
    write_locked(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def source_inputs(records):
    for row in records:
        user = message(row["note"])
        if sha(user["content"]) != row["numbered_note_sha256"]:
            raise ValueError(f"Source numbering changed for {row['case_id']}")
        yield {"messages": [user]}


def batch(out, name, records):
    if not records:
        raise ValueError("A native batch needs at least one case")
    folder = out / "partitions" / name
    inputs = folder / "inputs.jsonl"
    manifest = folder / "manifest.jsonl"
    write_locked(inputs, encoded(source_inputs(records)))
    write_locked(manifest, encoded(records))
    bundle = out / "bundles" / name
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=bundle.parent) as temp:
        expected = Path(temp) / name
        fingerprints = build(SimpleNamespace(output=expected, student=STUDENTS[-1], split="train",
                                             traces=None, teacher_inputs=inputs, train=None, test=None))
        if bundle.exists():
            actual = {path.name: sha(path.read_bytes()) for path in bundle.iterdir()}
            if actual != fingerprints:
                raise ValueError(f"{name}: existing native inputs differ")
        else:
            expected.rename(bundle)
    sizes = [len(row["note"].encode("utf-8")) for row in records]
    return {"name": name, "rows": len(records), "sources": dict(sorted(Counter(row["source_type"] for row in records).items())),
            "note_bytes": [min(sizes), median(sizes), max(sizes)],
            "input_sha256": sha(inputs.read_bytes()), "manifest_sha256": sha(manifest.read_bytes()), "bundle": fingerprints}


def frozen(study):
    inputs = study / "inputs"
    lock = document(inputs / "dataset-manifest.json")
    tracked = HERE.parent / "job_description.json"
    if lock["prompt_sha256"] != sha(tracked.read_bytes()):
        raise ValueError("The frozen training task descriptor changed")
    manifests = {}
    for split in ("train", "development", "test", "train_reserve"):
        manifest = inputs / split / "manifest.jsonl"
        if sha(manifest.read_bytes()) != lock["splits"][split]["sha256"]["manifest.jsonl"]:
            raise ValueError(f"Frozen {split} manifest changed")
        rows = read_rows(manifest)
        if len(rows) != lock["splits"][split]["rows"] or any(row["split"] != split for row in rows):
            raise ValueError(f"Unexpected counts or split tags for {split}")
        manifests[split] = rows
    records = [row for split in manifests.values() for row in split]
    for key in ("case_id", "source_group", "numbered_note_sha256"):
        if len({row[key] for row in records}) != len(records):
            raise ValueError(f"Cross-fold frozen overlap in {key}")
    return lock, manifests


def baseline(study, manifests):
    canonical = study / "cohort" / "train.jsonl"
    summary = document(canonical.with_name("summary.json"))
    digest = sha(canonical.read_bytes())
    training = read_rows(canonical)
    if len(training) != 3000 or digest != summary["dataset_sha256"]["train.jsonl"]:
        raise ValueError("The published 3,000-row training input changed")
    known = {row["numbered_note_sha256"]: row for split in ("train", "train_reserve") for row in manifests[split]}
    cases = {}
    for record in training:
        numbered, label = user_message(messages(record, "messages"))
        source = known.get(sha(numbered))
        if source is None or not label or numbered in cases or message(source["note"])["content"] != numbered:
            raise ValueError("A base training row does not match its exact frozen source")
        cases[numbered] = source
    return digest, cases


def reserve(study, out, batch_size, ready_batches):
    lock, splits = frozen(study)
    base_sha, original = baseline(study, splits)
    reserve_path = study / "inputs" / "train_reserve" / "manifest.jsonl"
    cases = load_cases(reserve_path, "train_reserve")
    reserve_rows = splits["train_reserve"]
    stages = study / "reserve-activation" / "partitions"
    gates = [study / "checked" / f"gate-reserve-{index:02d}" for index in (1, 2)]
    approvals, origin, receipts = approved_rows(cases, gates)
    if len(approvals) != 231:
        raise ValueError("Expected the 231 earlier independently approved reserve labels")
    primed = []
    for index in range(1, 6):
        name = f"reserve-{index:02d}"
        start = (index - 1) * 128
        expected = [dict(row, split="train") for row in reserve_rows[start:start + 128]]
        group = read_rows(stages / name / "manifest.jsonl")
        raw_inputs = (stages / name / "inputs.jsonl").read_bytes()
        if group != expected or read_rows(stages / name / "inputs.jsonl") != list(source_inputs(group)):
            raise ValueError(f"Reserved original label partition differs for {name}")
        primed.append({"name": name, "rows": len(group), "input_sha256": sha(raw_inputs),
                       "manifest_sha256": sha((stages / name / "manifest.jsonl").read_bytes())})
    by_id = {row["case_id"]: row for row in reserve_rows}
    carry = [case for case in cases[:256] if case.numbered in approvals and case.numbered not in original]
    if len(carry) != 53 or any(case.numbered in approvals for case in cases[256:]):
        raise ValueError("The carried 53 labels do not match the two earlier reserve jobs")
    carry_manifest = [dict(by_id[case.case_id], split="train", scale_label_state="approved_carried",
                           scale_label_batch=origin[case.numbered]) for case in carry]
    carry_rows = [pair(case.numbered, approvals[case.numbered]) for case in carry]
    if {row["case_id"] for row in carry_manifest} & {row["case_id"] for row in original.values()}:
        raise ValueError("Carried targets overlap the 3,000-row training prefix")
    write_locked(out / "approved-carry" / "manifest.jsonl", encoded(carry_manifest))
    write_locked(out / "approved-carry" / "train.jsonl", encoded(carry_rows))
    pending = [dict(row, split="train", scale_label_state="existing_reserve_job",
                    scale_label_batch=f"reserve-{index // 128 + 1:02d}")
               for index, row in enumerate(reserve_rows[256:640], 256)]
    suffix = []
    new_batches = []
    for offset in range(0, len(reserve_rows) - 640, batch_size):
        name = f"scale-label-reserve-{offset // batch_size + 1:02d}"
        scope = reserve_rows[640 + offset:640 + offset + batch_size]
        group = [dict(row, split="train", scale_label_state="new_reserve_job", scale_label_batch=name)
                 for row in scope]
        suffix.extend(group)
        if offset // batch_size < ready_batches:
            new_batches.append(batch(out, name, group))
    bank = carry_manifest + pending + suffix
    write_locked(out / "reserve-order.jsonl", encoded(bank))
    result = {"3k_train_sha256": base_sha, "reserve_source_sha256": lock["splits"]["train_reserve"]["sha256"]["manifest.jsonl"],
              "carried_approved": len(carry), "carried_train_sha256": sha((out / "approved-carry" / "train.jsonl").read_bytes()),
              "carried_manifest_sha256": sha((out / "approved-carry" / "manifest.jsonl").read_bytes()),
              "earlier_quality_exports": receipts, "existing_reserved_jobs": primed[2:], "existing_reserved_notes": len(pending),
              "remaining_unsubmitted_notes": len(suffix), "order_sha256": sha((out / "reserve-order.jsonl").read_bytes()),
              "sources": dict(sorted(Counter(row["source_type"] for row in bank).items())),
              "new_native_preparations": new_batches}
    write_summary(out / "reserve-summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, choices=range(1, 129), default=128, metavar="1-128")
    parser.add_argument("--ready-batches", type=int, default=100, help="Prepare at most this many native reserve batches")
    args = parser.parse_args()
    try:
        result = reserve(args.study, args.out, args.batch_size, args.ready_batches)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Reserve stage failed. {error}\n")
    print(json.dumps(result, ensure_ascii=False))
