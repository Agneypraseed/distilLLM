"""Prepare and validate local inputs for the Distil Labs handover study."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
import unicodedata


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate_local import FIELDS, report_facts

# Keep the original cohort available when reading historical reports.
MODELS = ("Qwen3.5-4B", "Qwen3.5-2B", "LFM2.5-1.2B-Instruct", "Qwen3.5-0.8B", "Qwen3-0.6B")
QWEN_MODELS = tuple(model for model in MODELS if model.startswith("Qwen"))
CHALLENGES = {
    "negation": "explicit denial of one named symptom and presence of a similar symptom, or a single symptom whose status changes over recorded time",
    "family_attribution": "clinical conditions attributed to different family members, with an explicit contrast to the patient's separate status or history",
    "medication_status": "at least two medications with contrasting use statuses such as historical, stopped, held, proposed, unknown, and current",
    "uncertainty": "a charted provisional diagnosis, unconfirmed allergy, or contradictory assertions alongside a clearly documented confirmed finding",
    "observations": "an actual recorded exam, vital or completed test alongside a different explicitly unrecorded or pending observation or result",
}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").split("\n") if line.strip()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def upload_files(output):
    output.mkdir(parents=True, exist_ok=True)
    for name in ("config.yaml", "job_description.json"):
        shutil.copyfile(HERE / name, output / name)


def write_config(path, *, model="Qwen3.5-2B", target=None, split="test", focus=None, relabel=None):
    config = (HERE / "config.yaml").read_text(encoding="utf-8")
    config = config.replace("student_model_name: Qwen3.5-2B", f"student_model_name: {model}")
    if target is not None:
        config = config.replace("  test_generation_target: 128", f"  {split}_generation_target: {target}")
    if focus is not None:
        mutators, validator = config.index("  mutators:"), config.index("  validation_instructions:")
        criterion = CHALLENGES[focus]
        config = config[:mutators] + (
            f"  mutators:\n    - name: semantic_focus\n      values: [{json.dumps(criterion)}]\n"
            "      target_distribution: [1]\n"
        ) + config[validator:] + f"    Reject if this condition is missing: {criterion}.\n"
    if relabel is not None:
        config += (
            "trace_processing:\n"
            "  observation_format: openai_messages\n"
            "  teacher_model_name: zai.glm-5.3-low-thinking\n"
            "  relevance_filtering: false\n"
            f"  num_test_relabelled: {relabel}\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config, encoding="utf-8", newline="\n")


def public_traces(source, output, smoke=False, retry=False):
    rows = read_rows(source)
    count = len(rows)
    if len({row["source_group"] for row in rows}) != count or (not retry and count != 200) or count == 0:
        raise ValueError("expected distinct public case families")
    if smoke:
        rows = sorted(rows, key=lambda row: len(row["note"]))[::24] + [max(rows, key=lambda row: len(row["note"]))]
    upload_files(output)
    write_config(output / "config.yaml", relabel=len(rows))
    job_file = output / "job_description.json"
    job = json.loads(job_file.read_text(encoding="utf-8"))
    job["trace_processing_instructions"] = (
        "Keep the full source note byte-for-byte as the user message. Write a concise handover complying with all seven fields. "
        "The source is a simulated encounter note. Preserve material symptoms, medications, assessments and exam/results. "
        "Exclude proposed treatments from current medications and exclude planned studies from observed results. "
        "Keep units only when the source gives them and retain whether a measurement was reported or observed. "
        "A definitive impression with explicit supporting findings is a documented assessment. Use uncertainty only "
        "for qualified assessments and source contradictions. A conditional care plan alone is outside the report. "
        "Use only the documented evidence and preserve negation, qualifications and attribution."
    )
    write_json(job_file, job)
    write_rows(output / "traces.jsonl", (
        {"messages": [{"role": "user", "content": row["note"]}]} for row in rows
    ))


def example(note, report):
    return {"messages": [
        {"role": "user", "content": note},
        {"role": "assistant", "content": json.dumps(report, ensure_ascii=False, separators=(",", ":"))},
    ]}


def seed(group, output):
    upload_files(output)
    rows = json.loads((HERE / "seed-notes.json").read_text(encoding="utf-8"))[group]
    train = []
    for row in rows:
        report = {section: row["handover"].get(section, []) for section in FIELDS}
        report_facts(report)
        train.append(example(row["note"], report))
    write_rows(output / "train.jsonl", train)
    if group == "extended_training":
        job_file = output / "job_description.json"
        job = json.loads(job_file.read_text(encoding="utf-8"))
        job["synthetic_data_generation_instructions"] = job["synthetic_data_generation_instructions"].replace(
            "Aim for 35 to 150 words.",
            "Aim for 100 to 250 words. Include varied short prose and chronological mixed-format records with more than one source of observations. "
            "Some notes should compare older and newer events or juxtapose a patient, caregiver, exam, or referral statement. "
            "Use fragmented or coherent records and vary the order of sections."
        )
        write_json(job_file, job)


def note_key(note):
    normalized = unicodedata.normalize("NFKC", note).casefold()
    return " ".join(re.findall(r"\w+", normalized))


def note_hash(note):
    return sha256(note_key(note).encode()).hexdigest()


class NoteIndex:
    """Find exact matches and near duplicates with word-trigram Jaccard >= 0.8."""

    def __init__(self):
        self.exact = set()
        self.postings = defaultdict(list)
        self.sizes = []

    def add(self, note):
        words = note_key(note).split()
        key = " ".join(words)
        if key in self.exact:
            return "exact_duplicate"
        trigrams = set(zip(words, words[1:], words[2:]))
        overlap = Counter(index for term in trigrams for index in self.postings[term])
        for index, shared in overlap.items():
            if 9 * shared >= 4 * (self.sizes[index] + len(trigrams)):
                return "near_duplicate"
        index = len(self.sizes)
        self.sizes.append(len(trigrams))
        self.exact.add(key)
        for term in trigrams:
            self.postings[term].append(index)
        return None


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("repeated JSON key")
    return result


def unpack(row):
    messages = row["messages"]
    if len(messages) == 3 and messages[0]["role"] == "system":
        messages = messages[1:]
    user, assistant = messages
    if user["role"] != "user" or assistant["role"] != "assistant":
        raise ValueError("expected a user note and one assistant handover")
    note = user["content"]
    if not isinstance(note, str) or not note.strip():
        raise ValueError("missing note text")
    report = json.loads(assistant["content"], object_pairs_hook=unique_keys)
    facts = report_facts(report)
    if not facts or any(count > 1 for count in facts.values()):
        raise ValueError("empty or repeated facts")
    for section, fields in FIELDS.items():
        if fields and any(not entry[key].strip() for entry in report[section] for key in fields if key != "details"):
            raise ValueError(f"empty field in {section}")
    return note, report


def index_notes(paths):
    previous = NoteIndex()
    for path in paths:
        for row in read_rows(path):
            note = row.get("note")
            if note is None:
                note = next(message["content"] for message in row["messages"] if message["role"] == "user")
            previous.add(note)
    return previous


def labels_by_note(paths):
    labels = {}
    skipped = Counter()
    for path in paths:
        for row in read_rows(path):
            try:
                note, report = unpack(row)
            except (KeyError, ValueError, TypeError) as exc:
                skipped[f"invalid: {exc}"] += 1
                continue
            labels.setdefault(note.strip(), report)
    return labels, skipped


def public_labels(source, labels, output, manifest):
    rows = read_rows(source)
    references, rejected = labels_by_note(labels)
    missing = [row for row in rows if row["note"].strip() not in references]
    write_rows(manifest.with_name("public-missing.jsonl"), missing)
    print(json.dumps({"matched": len(rows) - len(missing), "missing": len(missing), "rejected": rejected}, indent=2))
    if missing:
        raise SystemExit("Some ACI-BENCH notes lack a valid verbatim reference. See public-missing.jsonl.")
    write_rows(output, (example(row["note"], references[row["note"].strip()]) for row in rows))
    write_rows(manifest, (
        {**{key: value for key, value in row.items() if key != "note"},
         "note_sha256": sha256(row["note"].encode()).hexdigest(),
         "slice": row["upstream_split"]} for row in rows
    ))


def select(candidates, output, take, avoid):
    selected, counts = select_candidates(candidates, index_notes(avoid), None)
    counts["requested"] = take
    print(json.dumps(counts, indent=2))
    if len(selected) < take:
        raise SystemExit("not enough valid and distinct notes")
    selected.sort(key=lambda row: note_hash(row["messages"][0]["content"]))
    write_rows(output, selected[:take])


def meets_focus(report, focus):
    if focus == "negation":
        return {"present", "absent"} <= {item["status"] for item in report["symptoms"]}
    if focus == "family_attribution":
        subjects = {item["subject"].casefold() for item in report["history"]}
        return len(subjects) > 1 and subjects != {"patient"}
    if focus == "medication_status":
        return len({item["status"] for item in report["medications"]}) > 1
    if focus == "uncertainty":
        return bool(report["uncertainty"] or any(item["status"] == "possible" for item in report["allergies"]))
    return bool(report["observations"] and report["missing_information"])


def select_candidates(candidates, previous, focus):
    selected = []
    counts = Counter()
    for row in read_rows(candidates):
        try:
            note, report = unpack(row)
        except (KeyError, ValueError, TypeError) as exc:
            counts[f"invalid: {exc}"] += 1
            continue
        if re.search(r"\b(?:return|convert|generate|output|produce)\b[^\n.!?]{0,40}\b(?:handover|json)\b", note, re.I):
            counts["instruction_in_note"] += 1
            continue
        if any(re.match(r"^(?:pending\b|not (?:recorded|done|measured|taken)\b|missing_information\b|unavailable\b)",
                        item["value"].strip(), re.I) for item in report["observations"]):
            counts["missing_value_in_observations"] += 1
            continue
        if any(re.match(r"^(?:possible|suspected|provisional|rule out)\b", item["finding"].strip(), re.I)
               for item in report["history"]):
            counts["provisional_finding_in_history"] += 1
            continue
        if any(item["status"] == "held" and re.search(r"\bran out\b|\brefill gap\b", item["details"], re.I)
               and not re.search(r"order|directed|advised|documented hold", item["details"], re.I)
               for item in report["medications"]):
            counts["refill_gap_marked_held"] += 1
            continue
        if focus and not meets_focus(report, focus):
            counts["focus_missing"] += 1
            continue
        duplicate = previous.add(note)
        if duplicate:
            counts[duplicate] += 1
            continue
        selected.append(example(note, report))
        for key in CHALLENGES:
            counts[f"has_{key}"] += meets_focus(report, key)
    counts["eligible"] = len(selected)
    return selected, counts


def challenge_labels(parts, output, manifest, avoid):
    previous = index_notes(avoid)
    selected = []
    metadata = []
    counts = {}
    for part in parts:
        focus, job_id, path = part.split("=", 2)
        if focus not in CHALLENGES or focus in counts:
            raise ValueError(f"unrecognized or repeated challenge slice: {focus}")
        rows, counts[focus] = select_candidates(Path(path), previous, focus)
        for row in rows[:20]:
            note, _ = unpack(row)
            case_id = f"challenge-{focus}-{note_hash(note)[:12]}"
            selected.append(row)
            metadata.append({
                "case_id": case_id, "source_group": case_id, "source_type": "synthetic_challenge",
                "slice": focus, "generation_id": job_id, "note_sha256": sha256(note.encode()).hexdigest(),
            })
    print(json.dumps(counts, indent=2))
    if len(selected) != 100:
        raise SystemExit("expected 20 valid and distinct notes per challenge slice")
    write_rows(output, selected)
    write_rows(manifest, metadata)


def freeze(output, test, manifest, train, development, prompt):
    upload_files(output)
    if prompt:
        shutil.copyfile(prompt, output / "job_description.json")
    metadata = [row for path in manifest for row in read_rows(path)]
    if (len({row["source_group"] for row in metadata}) != 300
            or Counter(row["source_type"] for row in metadata) != {"aci_bench": 200, "synthetic_challenge": 100}):
        raise ValueError("expected 300 independent test case families")
    index = index_notes(development)
    reports = {}
    for split, paths, expected in (("test", test, 300), ("train", train, 5000)):
        if not paths:
            continue
        rows = [row for path in paths for row in read_rows(path)]
        if len(rows) != expected:
            raise ValueError(f"wrong {split} row count: {len(rows)} instead of {expected}")
        counts = Counter()
        for position, row in enumerate(rows):
            note, report = unpack(row)
            if split == "test" and sha256(note.encode()).hexdigest() != metadata[position]["note_sha256"]:
                raise ValueError(f"test note and manifest disagree at row {position + 1}")
            if index.add(note):
                raise ValueError(f"duplicate or near duplicate in {split} at row {position + 1}")
            for section in FIELDS:
                counts[f"with_{section}"] += bool(report[section])
            for focus in CHALLENGES:
                counts[f"with_focus_{focus}"] += meets_focus(report, focus)
        split_file = output / f"{split}.jsonl"
        write_rows(split_file, rows)
        reports[split] = {"rows": len(rows), "sha256": sha256(split_file.read_bytes()).hexdigest(), "coverage": counts}
    write_rows(output.parent / f"{output.name}-manifest.jsonl", metadata)
    for file in ("job_description.json", "config.yaml"):
        reports[file] = sha256((output / file).read_bytes()).hexdigest()
    write_json(output.parent / f"{output.name}-hashes.json", reports)
    print(json.dumps(reports, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    seeds = commands.add_parser("seed")
    seeds.add_argument("group", choices=("development", "challenge", "training", "extended_training"))
    seeds.add_argument("output", type=Path)
    picks = commands.add_parser("select")
    picks.add_argument("candidates", type=Path)
    picks.add_argument("output", type=Path)
    picks.add_argument("--take", type=int, required=True)
    picks.add_argument("--avoid", type=Path, action="append", default=[])
    traces = commands.add_parser("public-traces")
    traces.add_argument("source", type=Path)
    traces.add_argument("output", type=Path)
    traces.add_argument("--smoke", action="store_true")
    traces.add_argument("--retry", action="store_true")
    config = commands.add_parser("config")
    config.add_argument("path", type=Path)
    config.add_argument("--model", choices=QWEN_MODELS, default="Qwen3.5-2B")
    config.add_argument("--target", type=int)
    config.add_argument("--split", choices=("test", "train"), default="test")
    config.add_argument("--focus", choices=CHALLENGES)
    config.add_argument("--relabel", type=int)
    public = commands.add_parser("public-labels")
    public.add_argument("source", type=Path)
    public.add_argument("output", type=Path)
    public.add_argument("manifest", type=Path)
    public.add_argument("--labels", action="append", type=Path, required=True)
    challenge = commands.add_parser("challenge-labels")
    challenge.add_argument("output", type=Path)
    challenge.add_argument("manifest", type=Path)
    challenge.add_argument("--part", action="append", required=True)
    challenge.add_argument("--avoid", action="append", type=Path, default=[])
    final = commands.add_parser("freeze")
    final.add_argument("output", type=Path)
    final.add_argument("--test", action="append", required=True, type=Path)
    final.add_argument("--manifest", action="append", required=True, type=Path)
    final.add_argument("--train", action="append", default=[], type=Path)
    final.add_argument("--development", action="append", default=[], type=Path)
    final.add_argument("--prompt", type=Path)
    args = parser.parse_args()
    if args.command == "seed":
        seed(args.group, args.output)
    elif args.command == "select":
        select(args.candidates, args.output, args.take, args.avoid)
    elif args.command == "public-traces":
        public_traces(args.source, args.output, args.smoke, args.retry)
    elif args.command == "config":
        write_config(args.path, model=args.model, target=args.target, split=args.split, focus=args.focus, relabel=args.relabel)
    elif args.command == "public-labels":
        public_labels(args.source, args.labels, args.output, args.manifest)
    elif args.command == "challenge-labels":
        challenge_labels(args.part, args.output, args.manifest, args.avoid)
    elif args.command == "freeze":
        freeze(args.output, args.test, args.manifest, args.train, args.development, args.prompt)


if __name__ == "__main__":
    main()
