"""Assemble exact nested training splits from the frozen clinical handover study."""

import argparse
from codecs import BOM_UTF8
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from prepare import NoteIndex, note_key, unique_keys, unpack


SIZES = (5000, 7000, 10000)
ANCHOR_COUNT = 300
FRESH_COUNT = 100
METADATA_FILES = ("config.yaml", "job_description.json")


@dataclass(frozen=True)
class Row:
    number: int
    value: dict
    raw: bytes


@dataclass(frozen=True)
class Jsonl:
    path: Path
    raw: bytes
    rows: list[Row]


def digest(data):
    return sha256(data).hexdigest()


def jsonl(path):
    raw = path.read_bytes()
    rows = []
    for number, line in enumerate(raw.removeprefix(BOM_UTF8).split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line.decode("utf-8"), object_pairs_hook=unique_keys)
            if not isinstance(value, dict):
                raise ValueError("expected a JSON object")
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        rows.append(Row(number, value, line + b"\n"))
    return Jsonl(path, raw, rows)


def json_object(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def check_count(split, expected):
    if len(split.rows) != expected:
        raise ValueError(f"{split.path}: expected {expected} rows, found {len(split.rows)}")


def note_at(split, row, *, allow_note_only=False):
    try:
        if allow_note_only and "note" in row.value and "messages" not in row.value:
            note = row.value["note"]
        else:
            note, _ = unpack(row.value)
        if not isinstance(note, str) or not note_key(note):
            raise ValueError("missing note text")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{split.path}:{row.number}: invalid handover row ({error})") from error
    return note


def check_note(index, split, row, note):
    duplicate = index.add(note)
    if duplicate:
        raise ValueError(f"{split.path}:{row.number}: {duplicate}")


def require_field(value, key, location):
    field = value.get(key)
    if not isinstance(field, str) or not field.strip():
        raise ValueError(f"{location}: missing or invalid {key}")
    return field


def add_heldout(split, manifest, expected, index, groups, case_ids, training_groups, *, public=False):
    check_count(split, expected)
    check_count(manifest, expected)
    for row, meta in zip(split.rows, manifest.rows, strict=True):
        label = f"{manifest.path}:{meta.number}"
        case_id = require_field(meta.value, "case_id", label)
        group = require_field(meta.value, "source_group", label)
        source = require_field(meta.value, "source_type", label)
        if case_id in case_ids:
            raise ValueError(f"{label}: duplicate held-out case ID {case_id!r}")
        if group in groups or group in training_groups:
            raise ValueError(f"{label}: overlapping case group {group!r}")
        if public:
            if source == "synthetic_challenge":
                raise ValueError(f"{label}: expected a public case source")
            for key in ("source_url", "source_revision", "license"):
                require_field(meta.value, key, label)
        note = note_at(split, row)
        if digest(note.encode("utf-8")) != meta.value.get("note_sha256"):
            raise ValueError(f"{label}: note hash differs from {split.path}:{row.number}")
        check_note(index, split, row, note)
        case_ids.add(case_id)
        groups.add(group)


def add_training(split, index, groups, training_groups):
    for row in split.rows:
        if "source_group" in row.value:
            group = require_field(row.value, "source_group", f"{split.path}:{row.number}")
            if group in groups:
                raise ValueError(f"{split.path}:{row.number}: overlapping case group {group!r}")
            training_groups.add(group)
        check_note(index, split, row, note_at(split, row))


def load_lock(args, train, test, manifest, metadata):
    hashes = json_object(args.base_hashes)
    for name, split in (("train", train), ("test", test)):
        entry = hashes.get(name)
        if not isinstance(entry, dict) or entry.get("rows") != len(split.rows) or entry.get("sha256") != digest(split.raw):
            raise ValueError(f"{split.path}: frozen {name} differs from the recorded count or SHA-256")
    for filename, content in metadata.items():
        if hashes.get(filename) != digest(content):
            raise ValueError(f"{filename}: frozen file differs from its recorded SHA-256")
    lock = json_object(args.audit_lock)
    checksum = lock.pop("lock_sha256", None)
    encoded = json.dumps(lock, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if digest(encoded) != checksum:
        raise ValueError(f"{args.audit_lock}: invalid audit lock checksum")
    if lock.get("test_sha256") != digest(test.raw) or lock.get("manifest_sha256") != digest(manifest.raw):
        raise ValueError(f"{args.audit_lock}: frozen test or manifest differs from the audit lock")
    return checksum


def append_jsonl(prefix, additional):
    separator = b"" if prefix.endswith(b"\n") else b"\n"
    return prefix + separator + additional.removeprefix(BOM_UTF8)


def fingerprint(data, rows):
    return {"rows": rows, "sha256": digest(data), "bytes": len(data)}


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_bytes(data)
    temp.replace(path)


def assemble(args):
    if bool(args.fresh_test) != bool(args.fresh_manifest):
        raise ValueError("supply --fresh-test and --fresh-manifest together")
    if args.test_scope == "combined" and args.fresh_test is None:
        raise ValueError("--test-scope combined requires the fresh holdout")

    train = jsonl(args.base / "train.jsonl")
    test = jsonl(args.base / "test.jsonl")
    manifest = jsonl(args.manifest)
    metadata = {filename: (args.base / filename).read_bytes() for filename in METADATA_FILES}
    check_count(train, SIZES[0])
    checksum = load_lock(args, train, test, manifest, metadata)

    index = NoteIndex()
    heldout_groups, case_ids, training_groups = set(), set(), set()
    add_heldout(test, manifest, ANCHOR_COUNT, index, heldout_groups, case_ids, training_groups)
    avoid_pool = []
    for path in args.avoid:
        split = jsonl(path)
        for row in split.rows:
            if "source_group" in row.value:
                group = require_field(row.value, "source_group", f"{path}:{row.number}")
                if group in heldout_groups:
                    raise ValueError(f"{path}:{row.number}: overlapping case group {group!r}")
                heldout_groups.add(group)
            check_note(index, split, row, note_at(split, row, allow_note_only=True))
        avoid_pool.append({"file": path.name, **fingerprint(split.raw, len(split.rows))})
    add_training(train, index, heldout_groups, training_groups)

    evaluation = {"anchor": (test.raw, manifest.raw, ANCHOR_COUNT)}
    if args.fresh_test is not None:
        fresh = jsonl(args.fresh_test)
        fresh_manifest = jsonl(args.fresh_manifest)
        add_heldout(fresh, fresh_manifest, FRESH_COUNT, index, heldout_groups, case_ids, training_groups, public=True)
        evaluation["fresh"] = (fresh.raw, fresh_manifest.raw, FRESH_COUNT)
        evaluation["combined"] = (
            append_jsonl(test.raw, fresh.raw),
            append_jsonl(manifest.raw, fresh_manifest.raw),
            ANCHOR_COUNT + FRESH_COUNT,
        )

    supplements = [jsonl(path) for path in args.append]
    rows_to_add = sum(len(split.rows) for split in supplements)
    if rows_to_add != args.through - SIZES[0]:
        raise ValueError(f"expected {args.through - SIZES[0]} ordered additions, found {rows_to_add}")
    for split in supplements:
        add_training(split, index, heldout_groups, training_groups)
    additions = [row.raw for split in supplements for row in split.rows]

    artifacts = {}
    ledger = {
        "audit_lock_sha256": checksum,
        "dataset_test_scope": args.test_scope,
        "metadata_sha256": {filename: digest(content) for filename, content in metadata.items()},
        "deduplication": {"normalized_exact": True, "word_trigram_jaccard_threshold": 0.8},
        "avoided_pools": avoid_pool,
        "ordered_append_sources": [
            {"file": split.path.name, **fingerprint(split.raw, len(split.rows))} for split in supplements
        ],
        "evaluation": {},
        "training": {},
    }
    for name, (rows, manifests, count) in evaluation.items():
        folder = Path("evaluation") / name
        artifacts[folder / "test.jsonl"] = rows
        artifacts[folder / "manifest.jsonl"] = manifests
        ledger["evaluation"][name] = {"test": fingerprint(rows, count), "manifest": fingerprint(manifests, count)}

    dataset_test = evaluation[args.test_scope][0]
    for size in SIZES:
        if size > args.through:
            break
        folder = Path(str(size))
        training = train.raw
        if size > SIZES[0]:
            training = append_jsonl(train.raw, b"".join(additions[:size - SIZES[0]]))
        for filename, content in {**metadata, "test.jsonl": dataset_test, "train.jsonl": training}.items():
            artifacts[folder / filename] = content
        ledger["training"][str(size)] = fingerprint(training, size)

    for suffix, content in artifacts.items():
        output = args.out / suffix
        if output.exists() and output.read_bytes() != content:
            raise ValueError(f"{output}: existing artifact differs from this assembly")
    for suffix, content in artifacts.items():
        output = args.out / suffix
        if not output.exists():
            write_bytes(output, content)
    write_bytes(args.out / "scale-hashes.json", (json.dumps(ledger, indent=2) + "\n").encode("utf-8"))
    print(f"Validated {len(train.rows)} frozen training rows and {len(test.rows)} frozen test rows.")
    print(f"Wrote sizes {', '.join(ledger['training'])} with {args.test_scope} evaluation to {args.out}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="frozen upload directory")
    parser.add_argument("--manifest", type=Path, required=True, help="frozen test manifest")
    parser.add_argument("--base-hashes", type=Path, required=True, help="original prepare.py freeze fingerprints")
    parser.add_argument("--audit-lock", type=Path, required=True, help="original 60-note audit lock")
    parser.add_argument("--append", type=Path, action="append", default=[], help="accepted JSONL in extension order")
    parser.add_argument("--avoid", type=Path, action="append", default=[], help="extra held-out notes, such as dev")
    parser.add_argument("--fresh-test", type=Path, help="100 labeled public notes in Distil JSONL format")
    parser.add_argument("--fresh-manifest", type=Path, help="ordered metadata for the 100 fresh notes")
    parser.add_argument("--test-scope", choices=("anchor", "combined"), default="anchor")
    parser.add_argument("--through", type=int, choices=SIZES, default=SIZES[-1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        assemble(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
