"""Freeze and measure grounded-narrative handovers without making model calls."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path[:0] = [str(STUDY), str(STUDY.parent / "offline")]
from narrative import NUMBER, SYSTEM_PROMPT, format_response, request_for_note, source_spans  # noqa: E402
from prepare import note_key, read_rows, unique_keys, write_json, write_rows  # noqa: E402

VERSION = "grounded-narrative-v1"
AUDIT_SALT = "clinical-handover-grounded-narrative-selection-v1"
NOVEL_EXPOSURE = "no_prior_case_or_family_match"
DISTIL_METRICS = ("llm-as-a-judge", "llm-as-a-judge-reference-free")
RANKED_STUDENTS = ("Qwen3-0.6B", "Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B")
SELECTION_RULE = {
    "eligible_arms_ascending_size": list(RANKED_STUDENTS),
    "primary": "fewest cases with a confirmed critical error or missing/unusable report, per locked notes",
    "secondary": "most demonstrated source-grounded passes per locked notes",
    "tie_break": "smaller model size",
    "hold_ranking_until": "all four tuned arms have resolved outcomes for all locked notes",
    "context_only": "provider judge scores, matched base comparison where available, and teacher reference",
}
FIELDS = ("case_id", "source_type", "source_group", "split")
LIST_STYLE = re.compile(
    r"^\s*(?:\d+[.)]\s|[•–—]\s|"
    r"(?:symptoms|history|observations|medications|allergies|uncertainty|missing information)\s*:)",
    re.I,
)


def digest(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return sha256(data).hexdigest()


def file_sha(path):
    return digest(path.read_bytes())


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def strict_object(text):
    def reject_constant(value):
        raise ValueError("non-finite JSON value")
    value = json.loads(text, object_pairs_hook=unique_keys, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected one JSON object")
    return value


def config_fields(path, section, names):
    text = path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("{"):
        values = strict_object(text)[section]
        return {name: values[name] for name in names}
    blocks = re.findall(rf"(?m)^{re.escape(section)}:[ \t]*\n((?:[ \t]+[^\n]*\n?)*)", text)
    if len(blocks) != 1:
        raise ValueError(f"{path}: expected a single {section} config section")
    values = {}
    for name in names:
        matches = re.findall(rf"(?m)^  {re.escape(name)}:[ \t]*([^\r\n#]+)", blocks[0])
        if len(matches) != 1:
            raise ValueError(f"{path}: expected one {section}.{name} value")
        literal = matches[0].strip()
        try:
            values[name] = json.loads(literal)
        except json.JSONDecodeError:
            values[name] = literal.strip("\"'")
    return values


@dataclass(frozen=True)
class Case:
    case_id: str
    source_type: str
    source_group: str
    split: str
    note: str
    numbered: str
    spans: tuple
    previous_exposure: object

    def metadata(self):
        return {
            "case_id": self.case_id,
            "source_type": self.source_type,
            "source_group": self.source_group,
            "note_sha256": digest(self.note),
            "numbered_note_sha256": digest(self.numbered),
            "previous_exposure": self.previous_exposure,
        }


def load_cases(path, split):
    result = []
    seen = set()
    for index, row in enumerate(read_rows(path), 1):
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in FIELDS):
            raise ValueError(f"{path}:{index}: expected case_id, source_type, source_group and split")
        case_id = row["case_id"]
        if case_id in seen or row["split"] != split:
            raise ValueError(f"{path}:{index}: duplicate ID or unexpected split ({case_id})")
        note = row.get("note")
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"{case_id}: expected the exact unnumbered source note")
        request, spans = request_for_note(note)
        numbered = request["messages"][1]["content"]
        if (row.get("note_sha256"), row.get("numbered_note_sha256"), row.get("excerpt_count")) != (
            digest(note), digest(numbered), len(spans)
        ):
            raise ValueError(f"{case_id}: source or numbering fingerprint mismatch")
        seen.add(case_id)
        result.append(Case(case_id, row["source_type"], row["source_group"], split,
                           note, numbered, tuple(spans), row.get("previous_exposure")))
    if not result:
        raise ValueError(f"{path}: no {split} cases")
    return result


def verify_splits(cases):
    known_ids = set()
    family_owner = {}
    exact = defaultdict(dict)
    postings = defaultdict(list)
    indexed = []
    for case in cases:
        if case.case_id in known_ids:
            raise ValueError(f"{case.case_id}: case ID occurs in multiple splits")
        known_ids.add(case.case_id)
        previous = family_owner.setdefault(case.source_group, case.split)
        if previous != case.split:
            raise ValueError(f"{case.case_id}: source family crosses {previous} and {case.split}")
        key = note_key(case.note)
        for previous_split, earlier in exact[key].items():
            if previous_split != case.split:
                raise ValueError(f"{case.case_id}: normalized exact duplicate of {earlier}")
        exact[key][case.split] = case.case_id
        words = key.split()
        terms = set(zip(words, words[1:], words[2:]))
        overlap = Counter(i for term in terms for i in postings[term] if indexed[i][0] != case.split)
        for i, shared in overlap.items():
            _, other_id, other_size = indexed[i]
            if 9 * shared >= 4 * (len(terms) + other_size):
                raise ValueError(f"{case.case_id}: cross-split word-trigram near duplicate of {other_id}")
        index = len(indexed)
        indexed.append((case.split, case.case_id, len(terms)))
        for term in terms:
            postings[term].append(index)


def messages(row, field):
    entries = row.get(field)
    if not isinstance(entries, list) or not all(
        isinstance(item, dict) and isinstance(item.get("role"), str) and isinstance(item.get("content"), str)
        for item in entries
    ):
        raise ValueError("expected role/content messages")
    return [(entry["role"], entry["content"]) for entry in entries]


def user_message(entries, *, system_required=False):
    if entries and entries[0][0] == "system":
        if entries[0][1] != SYSTEM_PROMPT:
            raise ValueError("system prompt differs from the offline narrative task")
        entries = entries[1:]
    elif system_required:
        raise ValueError("native prediction omitted its system prompt")
    roles = [item[0] for item in entries]
    if roles not in (["user"], ["user", "assistant"]):
        raise ValueError("unexpected user/assistant message order")
    return entries[0][1], entries[1][1] if len(entries) == 2 else None


def verify_inputs(cases, path, *, reference_required=False):
    rows = read_rows(path)
    if len(rows) != len(cases):
        raise ValueError(f"{path}: input rows and case manifest differ in length")
    refs = {}
    for case, row in zip(cases, rows, strict=True):
        numbered, reference = user_message(messages(row, "messages"))
        if numbered != case.numbered or numbered in refs:
            raise ValueError(f"{case.case_id}: input numbering/order differs or duplicate frozen input")
        if reference_required and not reference:
            raise ValueError(f"{case.case_id}: a final reference is required")
        refs[numbered] = (case, reference)
    return refs


def rank(case):
    return digest(compact([AUDIT_SALT, case.source_type, case.source_group, digest(case.note), case.case_id]))


def select_cases(cases, count, quotas):
    ordered = sorted(cases, key=lambda case: (rank(case), case.case_id))
    families = set()
    by_source = defaultdict(deque)
    for case in ordered:
        if case.source_group not in families:
            families.add(case.source_group)
            by_source[case.source_type].append(case)
    if count < 1 or count > len(families):
        raise ValueError("audit size exceeds the number of distinct available test families")
    if quotas:
        if sum(quotas.values()) != count:
            raise ValueError("source quotas must add up to the locked audit size")
        for source, size in quotas.items():
            if size < 1 or size > len(by_source[source]):
                raise ValueError(f"{source}: invalid source quota ({size})")
        chosen = [case for source, size in quotas.items() for case in list(by_source[source])[:size]]
    else:
        active = deque(queue for _, queue in sorted(by_source.items()))
        chosen = []
        while len(chosen) < count:
            queue = active.popleft()
            chosen.append(queue.popleft())
            if queue:
                active.append(queue)
    return sorted(chosen, key=lambda case: (rank(case), case.case_id))


def parse_assignments(values):
    result = {}
    for item in values:
        name, sep, value = item.partition("=")
        if not sep or not name or not value or name in result:
            raise ValueError(f"expected a unique NAME=VALUE argument: {item}")
        result[name] = value
    return result


def new_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"use a new output directory for this immutable artifact: {path}")


def freeze(args):
    manifests = {key: getattr(args, key) for key in ("train", "development", "test")}
    splits = {key: load_cases(path, key) for key, path in manifests.items()}
    verify_splits(case for cases in splits.values() for case in cases)
    verify_inputs(splits["test"], args.inputs)
    quotas = {name: int(value) for name, value in parse_assignments(args.quota).items()}
    eligible = [case for case in splits["test"] if case.previous_exposure == NOVEL_EXPOSURE]
    chosen = select_cases(eligible, args.audit_count, quotas)
    new_directory(args.out)
    packet = args.out / "source-review.jsonl"
    write_rows(packet, ({**case.metadata(), "numbered_note": case.numbered} for case in chosen))
    lock = {
        "protocol": VERSION,
        "source_review_sha256": file_sha(packet),
        "manifest_sha256": {key: file_sha(path) for key, path in manifests.items()},
        "inputs_sha256": file_sha(args.inputs),
        "system_prompt_sha256": digest(SYSTEM_PROMPT),
        "offline_contract_sha256": file_sha(STUDY.parent / "offline" / "narrative.py"),
        "split_counts": {key: len(value) for key, value in splits.items()},
        "test_source_counts": dict(Counter(case.source_type for case in splits["test"])),
        "student_selection": SELECTION_RULE,
        "selection": {
            "salt": AUDIT_SALT,
            "required_previous_exposure": NOVEL_EXPOSURE,
            "method": "explicit source quotas" if quotas else "round-robin by source type",
            "quotas": dict(Counter(case.source_type for case in chosen)),
            "rows": [case.metadata() for case in chosen],
        },
    }
    write_json(args.out / "lock.json", lock)
    print(f"Locked {len(splits['test'])} test cases and {len(chosen)} source-only audit cases.")


def open_lock(lock_path, manifest, inputs):
    lock = read_json(lock_path)
    if (lock["protocol"], lock["manifest_sha256"]["test"], lock["inputs_sha256"], lock["system_prompt_sha256"],
        lock["offline_contract_sha256"]) != (
        VERSION, file_sha(manifest), file_sha(inputs), digest(SYSTEM_PROMPT),
        file_sha(STUDY.parent / "offline" / "narrative.py")
    ):
        raise ValueError("frozen test manifest, inputs, prompt or app contract changed")
    cases = load_cases(manifest, "test")
    by_id = {case.case_id: case for case in cases}
    chosen = [by_id[row["case_id"]] for row in lock["selection"]["rows"]]
    if len(cases) != lock["split_counts"]["test"] or [c.metadata() for c in chosen] != lock["selection"]["rows"]:
        raise ValueError("frozen selection differs from the test sources")
    if lock["student_selection"] != SELECTION_RULE:
        raise ValueError("frozen model-selection rule changed")
    if (len(chosen) != len({case.source_group for case in chosen}) or
        any(case.previous_exposure != NOVEL_EXPOSURE for case in chosen)):
        raise ValueError("locked audit contains an ineligible or repeated source family")
    verify_inputs(cases, inputs)
    return cases, chosen, lock


def structural(content, spans, finish_reason="stop"):
    result = {
        "returned": isinstance(content, str) and bool(content.strip()),
        "json_object": False,
        "paragraph_schema": False,
        "plain_prose": False,
        "citations_in_range": False,
        "unique_citations_per_paragraph": False,
        "numeric_literals_in_citations": False,
        "app_renderable_one_pass": False,
        "app_renderable_with_relationship_review": False,
        "app_review_paragraphs": 0,
        "paragraphs": 0,
        "citations": 0,
        "sentences": 0,
        "words": 0,
        "issue": "missing",
    }
    if not result["returned"]:
        return result
    try:
        payload = strict_object(content)
    except (RecursionError, ValueError):
        result["issue"] = "invalid JSON object"
        return result
    result["json_object"] = True
    paragraphs = payload.get("paragraphs")
    if (set(payload) != {"paragraphs"} or not isinstance(paragraphs, list) or not 1 <= len(paragraphs) <= 3
        or any(not isinstance(p, dict) or set(p) != {"text", "sources"}
               or not isinstance(p["text"], str) or not p["text"].strip()
               or not isinstance(p["sources"], list) or not p["sources"]
               or any(type(i) is not int for i in p["sources"]) for p in paragraphs)):
        result["issue"] = "invalid paragraph schema"
        return result
    result["paragraph_schema"] = True
    texts = [p["text"] for p in paragraphs]
    result["paragraphs"] = len(texts)
    result["sentences"] = sum(len(source_spans(text)) for text in texts)
    result["words"] = sum(len(note_key(text).split()) for text in texts)
    result["plain_prose"] = not any(
        text.lstrip().startswith(("{", "[", "- ", "* ", "#", chr(96) * 3))
        or LIST_STYLE.search(text) or any(ord(c) < 32 for c in text)
        for text in texts
    )
    refs = [p["sources"] for p in paragraphs]
    result["citations"] = sum(map(len, refs))
    result["unique_citations_per_paragraph"] = all(len(set(item)) == len(item) for item in refs)
    result["citations_in_range"] = all(1 <= index <= len(spans) for item in refs for index in item)
    if result["citations_in_range"]:
        result["numeric_literals_in_citations"] = all(
            set(NUMBER.findall(text)) <= set(NUMBER.findall(" ".join(spans[i - 1] for i in indices)))
            for text, indices in zip(texts, refs, strict=True)
        )
    response = {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}
    try:
        rendered = format_response(response, spans, review_relationships=True)
    except (RecursionError, ValueError) as error:
        result["issue"] = str(error)
        return result
    result["app_renderable_with_relationship_review"] = True
    result["app_review_paragraphs"] = sum("review" in p for p in rendered["paragraphs"])
    result["app_renderable_one_pass"] = result["app_review_paragraphs"] == 0
    result["issue"] = None
    return result


def admissible(metrics):
    return all(metrics[key] for key in (
        "plain_prose", "app_renderable_with_relationship_review", "unique_citations_per_paragraph",
    ))


def validate_rows(args):
    cases = load_cases(args.manifest, args.split)
    matched = verify_inputs(cases, args.rows, reference_required=args.require_references)
    failures = []
    labeled = 0
    for case, ref in matched.values():
        if ref is not None:
            labeled += 1
            metrics = structural(ref, case.spans)
            if not admissible(metrics):
                failures.append({"case_id": case.case_id, "metrics": metrics})
    summary = {"cases": len(cases), "labeled": labeled, "rejected": len(failures),
               "rows_sha256": file_sha(args.rows), "manifest_sha256": file_sha(args.manifest), "failures": failures}
    if args.out:
        write_json(args.out, summary)
    print(compact({key: value for key, value in summary.items() if key != "failures"}))
    return 1 if failures else 0


def collect_labels(args):
    cases = load_cases(args.manifest, args.split)
    by_prompt = {case.numbered: case for case in cases}
    if len(by_prompt) != len(cases):
        raise ValueError("source manifest contains duplicate numbered inputs")
    groups = defaultdict(list)
    unjoined = 0
    for row in read_rows(args.rows):
        try:
            numbered, reference = user_message(messages(row, "messages"))
        except (TypeError, ValueError):
            unjoined += 1
            continue
        if numbered in by_prompt:
            groups[numbered].append((row, reference))
        else:
            unjoined += 1
    accepted, failures = [], []
    for case in cases:
        labels = groups.get(case.numbered, [])
        if len(labels) != 1:
            failures.append({"case_id": case.case_id, "issue": "duplicate export" if labels else "missing export"})
            continue
        row, reference = labels[0]
        metrics = structural(reference, case.spans)
        if admissible(metrics):
            accepted.append(row)
        else:
            failures.append({"case_id": case.case_id, "issue": "rejected by mechanical quality screen", "metrics": metrics})
    new_directory(args.out)
    write_rows(args.out / "accepted.jsonl", accepted)
    write_rows(args.out / "rejected.jsonl", failures)
    summary = {
        "manifest_sha256": file_sha(args.manifest), "export_sha256": file_sha(args.rows), "cases": len(cases),
        "accepted": len(accepted), "rejected": len(failures), "unjoined_export_rows": unjoined,
        "acceptance_scope": "paragraph structure, reference indices, citation uniqueness, numeric occurrence and non-list rendering",
    }
    write_json(args.out / "acceptance.json", summary)
    print(compact(summary))


def predictions(path, matched, metric=DISTIL_METRICS[0]):
    result = {}
    for row in read_rows(path):
        numbered, extra = user_message(messages(row, "prompt"), system_required=True)
        if extra is not None or numbered not in matched:
            raise ValueError(f"{path}: unknown or invalid exported user prompt")
        case, reference = matched[numbered]
        if case.case_id in result:
            raise ValueError(f"{path}: duplicate prediction for {case.case_id}")
        completion = row.get("completion")
        if not isinstance(completion, dict) or completion.get("role") != "assistant" or completion.get("content") != reference:
            raise ValueError(f"{path}: reference differs from final frozen test for {case.case_id}")
        prediction = row.get("prediction")
        content = prediction.get("content") if isinstance(prediction, dict) and prediction.get("role") == "assistant" else None
        finish = row.get("finish_reason", "stop")
        result[case.case_id] = (content, finish, row.get(metric))
    return result


def measure(args):
    cases, _, lock = open_lock(args.lock, args.manifest, args.inputs)
    matched = verify_inputs(cases, args.references, reference_required=True)
    new_directory(args.out)
    summary = {"protocol": VERSION, "test_notes": len(cases), "lock_sha256": file_sha(args.lock),
               "references_sha256": file_sha(args.references), "test_source_counts": lock["test_source_counts"],
               "distil_metric": args.metric, "arms": {}}
    details = []
    rows_by_arm = {}
    exports = parse_assignments(args.arm)
    if not exports:
        raise ValueError("provide at least one native prediction artifact")
    for name, value in exports.items():
        path = Path(value)
        exported = predictions(path, matched, args.metric)
        rows = []
        for case in cases:
            content, finish, score = exported.get(case.case_id, (None, None, None))
            valid_score = type(score) in (int, float) and isfinite(score) and 0 <= score <= 1
            rows.append({**case.metadata(), "arm": name, "has_export_row": case.case_id in exported,
                         "prediction_content_sha256": digest(content) if isinstance(content, str) and content.strip() else None,
                         "distil_score": score if valid_score else None,
                         **structural(content, case.spans, finish_reason=finish)})
        scores = [row["distil_score"] for row in rows if row["distil_score"] is not None]
        counts = {key: sum(row[key] for row in rows) for key in (
            "has_export_row", "returned", "json_object", "paragraph_schema", "plain_prose", "citations_in_range",
            "unique_citations_per_paragraph", "numeric_literals_in_citations", "app_renderable_one_pass",
            "app_renderable_with_relationship_review", "app_review_paragraphs",
        )}
        counts["admissible"] = sum(admissible(row) for row in rows)
        rows_by_arm[name] = {row["case_id"]: row for row in rows}
        summary["arms"][name] = {"prediction_export_sha256": file_sha(path), "test_notes": len(rows), "counts": counts,
                                "distil_score_rows": len(scores),
                                "distil_mean": sum(scores) / len(cases) if len(scores) == len(cases) else None,
                                "mean_of_available_scores": sum(scores) / len(scores) if scores else None}
        details.extend(rows)
    summary["paired"] = []
    for comparison in args.compare:
        left, sep, right = comparison.partition("=")
        if not sep or left not in rows_by_arm or right not in rows_by_arm or left == right:
            raise ValueError("paired argument must identify two distinct measured arms as LEFT=RIGHT")
        left_results, right_results = rows_by_arm[left], rows_by_arm[right]
        pairs = [(item, right_results[key]) for key, item in left_results.items()]
        differences = [b["distil_score"] - a["distil_score"] for a, b in pairs
                       if a["distil_score"] is not None and b["distil_score"] is not None]
        both_returned = [(a["prediction_content_sha256"], b["prediction_content_sha256"]) for a, b in pairs
                         if a["prediction_content_sha256"] and b["prediction_content_sha256"]]
        summary["paired"].append({
            "left": left, "right": right, "locked_case_count": len(cases), "matched_score_count": len(differences),
            "dropped_from_pairing": len(cases) - len(differences),
            "matched_returned_outputs": len(both_returned), "identical_output_bytes": sum(a == b for a, b in both_returned),
            "right_minus_left": sum(differences) / len(differences) if differences else None,
            "right_higher": sum(delta > 0 for delta in differences),
            "left_higher": sum(delta < 0 for delta in differences),
            "tied": sum(delta == 0 for delta in differences),
        })
    write_rows(args.out / "measure-details.jsonl", details)
    write_json(args.out / "measure-summary.json", summary)


def lock_arguments(parser):
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("freeze")
    for key in ("train", "development", "test", "inputs", "out"):
        command.add_argument("--" + key, type=Path, required=True)
    command.add_argument("--audit-count", type=int, required=True)
    command.add_argument("--quota", action="append", default=[], metavar="SOURCE=N")
    command.set_defaults(handler=freeze)
    command = commands.add_parser("validate-rows")
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--rows", type=Path, required=True)
    command.add_argument("--split", choices=("train", "development", "test"), required=True)
    command.add_argument("--require-references", action="store_true")
    command.add_argument("--out", type=Path)
    command.set_defaults(handler=validate_rows)
    command = commands.add_parser("collect-labels")
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--rows", type=Path, required=True)
    command.add_argument("--split", choices=("train", "development", "test"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(handler=collect_labels)
    command = commands.add_parser("measure")
    lock_arguments(command)
    command.add_argument("--references", type=Path, required=True)
    command.add_argument("--arm", action="append", required=True, metavar="LABEL=EXPORT")
    command.add_argument("--metric", choices=DISTIL_METRICS, default=DISTIL_METRICS[0])
    command.add_argument("--compare", action="append", default=[], metavar="LEFT=RIGHT")
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(handler=measure)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
