"""Build and audit the expanded public clinical handover experiment from frozen inputs."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import re

import expanded_qc as qc
from prepare import example, note_key, unique_keys, unpack
from scale_study import append_jsonl, digest, fingerprint, jsonl, write_bytes


STUDY = Path(__file__).resolve().parent
RUN = STUDY.parents[2] / ".trial-tools/study-run"
SCALING = RUN / "qwen-scaling"
PRIOR = SCALING / "public-mix-source"
ASSEMBLY = RUN / "expanded-public-mix/assembly"
EXPANDED = ASSEMBLY.parent
LOCKED = ASSEMBLY / "locked"
REVIEWED_SEEDS = EXPANDED / "inputs/glm-reviewed-preview"
PRODUCTION_GENERATION = EXPANDED / "receipts/glm-reviewed-full-5000-job.json"
PROSPECTIVE_REVIEW_SHA = "c31015ace5f9cc8227e8e7cb130304b3f6460982c803d616a9cd426785089157"
BASE = SCALING / "datasets/10000"
COMMON = SCALING / "datasets/evaluation/combined"
LOCKS = {
    "prior_builder": "76250e44241b33653e848775241e94ebe86c60339e39cdf452223605653ceb5c",
    "prior_candidates": "c774270c73d602565b1bd345422105e846ebc8737b927a9f9661b6d461fc90d4",
    "diagnostic_cases": "40f181937df08d11def959a4078774e66650cc87675dacd8f3a2a207a686d93a",
    "mts_validation": "227206520c4534381c0d7fba6d3f09319a9af5a6d9603a93c0341af1198e3958",
    "base_train": "06ce0bc636e96885cae3a873f7cf1c79d588b3cfbf07eecd4086d5619bf583dd",
    "common_test": "f82bcbb31e130eb61b757f714be66f0340eefe910b7fc0372b601ad4a7e7aec9",
    "common_manifest": "33e9cee9aef7b1dd5b792eb4a74c72312b72404c791504be1fbe47df162e113a",
    "development": "ac415319431827f9ad740d137f214787cbfbbb09999f1ce2624f928f4abfba3e",
}
PROFILE_LIMIT = 20
SCREEN_VERSION = 2
SCREEN_CHANGES = (
    "Version 2 quarantines current medication supported only by a single encounter administration, "
    "pending/unavailable values embedded in observations, and test-result status inferred from a "
    "procedure or plan. New generated pairs are screened for identifiers and substantial copying of seeds."
)
DEFAULT_TRAINS = (
    ASSEMBLY / "public-candidates.jsonl", EXPANDED / "meddeid/train-candidates.jsonl",
    EXPANDED / "synthetic-hospital/train.jsonl",
)
DEFAULT_HOLDOUTS = (
    PRIOR / "test-cases.jsonl", EXPANDED / "meddeid/evaluation-cases.jsonl",
    EXPANDED / "synthetic-hospital/public-holdout-50.jsonl",
)
DIAGNOSTIC_COUNTS = {"simsum": 35, "mts_dialog": 50, "meddeid": 50, "synthetic_hospital": 50}
METADATA = ("config.yaml", "job_description.json")
LOCKED_ARTIFACTS = {
    "train-candidates.jsonl": "a6ca14223e0ef56180d03164002c4bf663844757cd7c987659c5f2a1e1853605",
    "new-test-cases.jsonl": "5db788452486da5bb49866c35444fb1da619dc8b7d9bcb428956e3ab03690ab8",
    "evaluation-manifest.jsonl": "b6d8dafc8be82ee3491529da8fed0a3bcd6f5142500ad7b05b5367f987f98e59",
}


def verify(path, lock):
    if digest(path.read_bytes()) != LOCKS[lock]:
        raise ValueError(f"{path}: differs from the pinned {lock} artifact")


def encoded(rows):
    return b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in rows)


def write_json(path, value):
    write_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def prior_builder():
    path = PRIOR / "build_public_mix.py"
    if path.exists():
        verify(path, "prior_builder")
    import build_public_mix as builder
    return builder


class NoteIndex:
    """Exact token-normalized matches and word-trigram-set Jaccard >= 4/5.

    A qualifying pair shares at least ceil(0.8 * length) terms in each set.
    Its prefixes of (length - ceil(0.8 * length) + 1) thus intersect when
    sorted in one global order. Always verify full sets after prefix lookup.
    """

    def __init__(self):
        self.exact = set()
        self.vocabulary = {}
        self.postings = defaultdict(list)
        self.sets = []

    def _keys(self, note):
        key = note_key(note)
        terms = key.split()
        grams = set()
        for gram in zip(terms, terms[1:], terms[2:]):
            gram_id = self.vocabulary.get(gram)
            if gram_id is None:
                gram_id = len(self.vocabulary)
                self.vocabulary[gram] = gram_id
            grams.add(gram_id)
        prefix = sorted(grams, reverse=True)[:len(grams) // 5 + 1]
        return key, grams, prefix

    def _match(self, key, grams, prefix):
        if key in self.exact:
            return "exact_duplicate"
        n = len(grams)
        for i in {i for term in prefix for i in self.postings.get(term, ())}:
            other = self.sets[i]
            m = len(other)
            if 5 * min(n, m) >= 4 * max(n, m) and 9 * len(grams & other) >= 4 * (n + m):
                return "near_duplicate"
        return None

    def match(self, note):
        return self._match(*self._keys(note))

    def add(self, note, *, force=False):
        key, grams, prefix = self._keys(note)
        reason = self._match(key, grams, prefix)
        if not reason or (force and reason != "exact_duplicate"):
            self.exact.add(key)
            i = len(self.sets)
            self.sets.append(grams)
            for term in prefix:
                self.postings[term].append(i)
        return reason


def anchors():
    index = NoteIndex()
    for path, lock in ((BASE / "train.jsonl", "base_train"), (COMMON / "test.jsonl", "common_test"),
                       (RUN / "development/test.jsonl", "development")):
        verify(path, lock)
        for row in jsonl(path).rows:
            index.add(unpack(row.value)[0], force=True)
    return index


def mt_parts(builder, row):
    raw = builder.mts_raw_note(row)
    section = row["section_text"]
    try:
        cleaned = builder.redact_note(section)
    except ValueError:
        cleaned = None
    parts = [raw, section]
    if cleaned:
        parts.extend([cleaned, f"{row['section_header']}:\n{cleaned}"])
    return dict.fromkeys(parts)


def hold_official_mts(builder, mts, validation):
    verify(validation, "mts_validation")
    rows = builder.holdout.csv_rows(validation)
    if len(rows) != 100:
        raise ValueError("Expected all 100 official MTS validation records")
    sections, conversations = NoteIndex(), NoteIndex()
    for row in rows + mts["test1"] + mts["test2"]:
        for text in mt_parts(builder, row):
            sections.add(text, force=True)
        if row["dialogue"].strip():
            conversations.add(row["dialogue"], force=True)
    return sections, conversations


def add_publisher_reserve(index):
    """Protect alternate held-note renderings and complete official MTS validation/test releases."""
    b = prior_builder()
    sim, _ = b.read_simsum()
    held, _ = b.simsum_reserved(sim)
    reserved_ids = {r["source_id"] for r in held}
    for row in sim:
        if row[""] in reserved_ids:
            for key in ("text", "advanced_text"):
                source = b.holdout.normalize(row[key])
                index.add(source, force=True)
                sanitized = b.redact_note(source)
                if sanitized and sanitized != source:
                    index.add(sanitized, force=True)
    mts, _ = b.mts_note_inputs()
    val = ASSEMBLY / "MTS_Dataset_ValidationSet.csv"
    verify(val, "mts_validation")
    validation = b.holdout.csv_rows(val)
    for row in validation + mts["test1"] + mts["test2"]:
        for source in mt_parts(b, row):
            index.add(source, force=True)
        if row["dialogue"].strip():
            index.add(row["dialogue"], force=True)
    return {"simsum_held_profiles": len(held), "alternate_renderings_per_held_record": 2,
            "mts_held_validation_rows": len(validation), "mts_held_test_rows": len(mts["test1"]) + len(mts["test2"])}


def build_candidates(args):
    b = prior_builder()
    verify(PRIOR / "train-candidates.jsonl", "prior_candidates")
    verify(PRIOR / "test-cases.jsonl", "diagnostic_cases")
    previous = b.holdout.jsonlines(PRIOR / "train-candidates.jsonl")
    old_ids = {r["case_id"] for r in previous}
    locked = b.holdout.jsonlines(PRIOR / "test-cases.jsonl")
    sim_rows, sim_sha = b.read_simsum()
    sim_by_id = {r[""]: r for r in sim_rows}
    reserved, _ = b.simsum_reserved(sim_rows)
    families = {r["source_group"] for r in reserved}
    mts, manifest = b.mts_note_inputs()
    mts_by_id = {r["ID"]: r for r in mts["train"]}
    official, official_conversations = hold_official_mts(b, mts, args.mts_validation)
    index, sections, conversations = anchors(), NoteIndex(), NoteIndex()
    for r in locked:
        index.add(r["note"], force=True)
    counts, profile, styles = defaultdict(Counter), Counter(), Counter()
    previous_exclusions = {}
    accepted = []
    sim_ids = set()

    def add_mts(case):
        row = mts_by_id[case["source_id"]]
        section = case["note"].split("\n", 1)[1]
        dialog = row["dialogue"]
        if any(official.match(p) for p in mt_parts(b, row)):
            return "official_val_or_test_section"
        if dialog.strip() and official_conversations.match(dialog):
            return "official_val_or_test_dialogue"
        duplicate = sections.match(section) or index.match(case["note"])
        if duplicate:
            return duplicate
        if dialog.strip() and conversations.match(dialog):
            return "duplicate_training_dialogue"
        sections.add(section)
        index.add(case["note"])
        if dialog.strip():
            conversations.add(dialog)
        accepted.append(case)
        return None

    def add_sim(case):
        family = case["source_group"]
        if family in families or case["source_id"] in sim_ids or profile[family] >= PROFILE_LIMIT:
            raise ValueError(f"Invalid SimSUM family or repeated record: {case['case_id']}")
        duplicate = official.match(case["note"]) or index.add(case["note"])
        if duplicate:
            return duplicate
        sim_ids.add(case["source_id"])
        profile[family] += 1
        styles[case["style"]] += 1
        accepted.append(case)
        return None

    for case in previous:
        source = case["source_type"]
        if source == "mts_dialog":
            checked = b.eligible_mts(mts_by_id[case["source_id"]], "train", manifest["splits"]["train"], Counter())
            if checked != case:
                raise ValueError(f"Pinned MTS source differs for {case['case_id']}")
            reason = add_mts(case)
        elif source == "simsum":
            checked = b.simsum_case(sim_by_id[case["source_id"]], case["style"], Counter())
            if checked != case:
                raise ValueError(f"Pinned SimSUM source differs for {case['case_id']}")
            reason = add_sim(case)
        else:
            raise ValueError(f"Unexpected prior source {source}")
        if reason:
            previous_exclusions[case["case_id"]] = reason
            counts[source][reason] += 1

    mts_candidates = []
    for row in mts["train"]:
        if f"mts_dialog-train-{row['ID']}" in old_ids:
            continue
        case = b.eligible_mts(row, "train", manifest["splits"]["train"], counts["mts_dialog"])
        if case:
            mts_candidates.append(case)
    for case in b.stable_mts_order(mts_candidates):
        reason = add_mts(case)
        if reason:
            counts["mts_dialog"][reason] += 1

    by_family = defaultdict(list)
    for row in b.ranked(sim_rows, lambda item: f"simsum-{item['']}"):
        group = b.simsum_profile(row)
        if group in families:
            counts["simsum"]["held_out_profile"] += 1
        elif row[""] not in sim_ids:
            by_family[group].append(row)
    for row in b.staggered(by_family):
        group = b.simsum_profile(row)
        if profile[group] >= PROFILE_LIMIT:
            counts["simsum"]["profile_cap"] += 1
            continue
        for style in sorted(("full", "compact"), key=lambda item: (styles[item], item)):
            case = b.simsum_case(row, style, counts["simsum_rendering_attempts"])
            if case and not add_sim(case):
                break
        else:
            counts["simsum"]["no_eligible_distinct_rendering"] += 1

    extra = [r for r in accepted if r["case_id"] not in old_ids]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "public_candidates": b.save_rows(args.out / "public-candidates.jsonl", accepted),
        "extra_candidates": b.save_rows(args.out / "extra-candidates.jsonl", extra),
        "previous_candidates": len(previous), "previous_excluded_ids": previous_exclusions,
        "source_locks": LOCKS, "simsum_csv_sha256": sim_sha,
        "mts_official_train_rows": len(mts["train"]), "mts_official_validation_rows_quarantined": 100,
        "mts_official_test_rows_quarantined": len(mts["test1"]) + len(mts["test2"]),
        "mts_validation_url": f"https://github.com/microsoft/clinical_visit_note_summarization_corpus/blob/{b.MTS_REVISION}/data/mts-dialog/MTS_Dataset_ValidationSet.csv",
        "simsum_reserved_profiles": sorted(families), "simsum_cap_per_profile": PROFILE_LIMIT,
        "simsum_train_profiles": len(profile), "simsum_training_styles": styles,
        "simsum_profile_frequency": dict(sorted(Counter(profile.values()).items())),
        "exclusions": dict(counts),
        "selection": "Previous candidates first. One SimSUM rendering per source record, balanced by style and profile. All reserved profiles include both renderings. MTS sections require five words, with raw and redacted section text, header, and dialogue screened for official validation/test overlap.",
    }
    write_json(args.out / "candidate-summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("public_candidates", "extra_candidates", "previous_excluded_ids", "simsum_train_profiles")}, indent=2))


def note_digest(note):
    return digest(note.encode("utf-8"))


def meta(case):
    return {k: v for k, v in case.items() if k != "note"}


def checked_source(path):
    for row in jsonl(path).rows:
        case = row.value
        for key in ("case_id", "source_type", "source_group", "source_revision", "source_url", "license", "note"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f"{path}:{row.number}: invalid {key}")
        checksum = note_digest(case["note"])
        if case.get("note_sha256", checksum) != checksum:
            raise ValueError(f"{path}:{row.number}: source note hash mismatch")
        yield {**case, "note_sha256": checksum}


def group(case):
    return case["source_type"], case["source_group"]


def immutable_files(directory, artifacts):
    for name, data in artifacts.items():
        p = directory / name
        if p.exists() and p.read_bytes() != data:
            raise ValueError(f"{p}: an earlier frozen artifact differs; use a new output directory")
    for name, data in artifacts.items():
        if not (directory / name).exists():
            write_bytes(directory / name, data)


def lock(args):
    """Place common 400 and all new evaluation families before accepting train sources."""
    verify(PRIOR / "test-cases.jsonl", "diagnostic_cases")
    verify(COMMON / "manifest.jsonl", "common_manifest")
    index = anchors()
    common = [r.value for r in jsonl(COMMON / "manifest.jsonl").rows]
    common_test = jsonl(COMMON / "test.jsonl")
    for case, row in zip(common, common_test.rows, strict=True):
        if case["note_sha256"] != note_digest(unpack(row.value)[0]):
            raise ValueError(f"{case['case_id']}: mismatched original test row and manifest")
    held_groups = {group(c) for c in common}
    seen = {c["case_id"] for c in common}
    held = []
    held_files = args.holdouts or DEFAULT_HOLDOUTS
    train_files = args.train or DEFAULT_TRAINS
    for path in held_files:
        for case in checked_source(path):
            if case["case_id"] in seen:
                raise ValueError(f"Repeated held case ID {case['case_id']}")
            reason = index.add(case["note"])
            if reason:
                raise ValueError(f"{case['case_id']}: locked evaluation source overlaps an anchor or another test note ({reason})")
            held_groups.add(group(case))
            seen.add(case["case_id"])
            held.append(case)
    if Counter(c["source_type"] for c in held) != DIAGNOSTIC_COUNTS:
        raise ValueError("New evaluation must contain 35 SimSUM, 50 MTS, 50 MedDeID and 50 Synthetic Hospital cases")
    previous_diagnostics = list(checked_source(PRIOR / "test-cases.jsonl"))
    if [(c["case_id"], c["note_sha256"]) for c in held[:85]] != [
        (c["case_id"], c["note_sha256"]) for c in previous_diagnostics
    ]:
        raise ValueError("The original 85 diagnostic case identities and order must be preserved")

    publisher = add_publisher_reserve(index)
    exclusions, train = [], []
    for path in train_files:
        for case in checked_source(path):
            if case["case_id"] in seen:
                raise ValueError(f"Repeated source ID {case['case_id']}")
            seen.add(case["case_id"])
            reason = "held_out_family" if group(case) in held_groups else index.add(case["note"])
            if reason:
                exclusions.append({**meta(case), "reason": reason})
            else:
                train.append(case)
    if set(c["source_type"] for c in train) != set(DIAGNOSTIC_COUNTS):
        raise ValueError("Expected training candidates from all four public source collections")
    train_data, held_data = encoded(train), encoded(held)
    manifest = append_jsonl((COMMON / "manifest.jsonl").read_bytes(), encoded(map(meta, held)))
    files = {"train-candidates.jsonl": train_data, "new-test-cases.jsonl": held_data,
             "evaluation-manifest.jsonl": manifest, "train-exclusions.jsonl": encoded(exclusions)}
    summary = {
        "dataset_anchors": {k: LOCKS[k] for k in ("base_train", "common_test", "common_manifest", "development", "diagnostic_cases")},
        "source_files": [{"name": p.name, "sha256": digest(p.read_bytes())} for p in [*held_files, *train_files]],
        "training_by_source": Counter(c["source_type"] for c in train),
        "held_by_source": Counter(c["source_type"] for c in [*common, *held]),
        "heldout_groups": len(held_groups), "excluded_training": len(exclusions),
        "artifacts": {name: fingerprint(data, len(data.splitlines())) for name, data in files.items()},
        "train_groups": len({group(c) for c in train}),
        "clinical_reference": "The case order and source notes are frozen before teacher labeling. The original 400 references retain their exact bytes.",
    }
    ledger = (json.dumps(summary, indent=2) + "\n").encode()
    immutable_files(args.out, {**files, "lock.json": ledger,
                              "publisher-reserve.json": (json.dumps(publisher, indent=2) + "\n").encode()})
    print(json.dumps(summary, indent=2))


MISSING_CUE = re.compile(
    r"\b(?:not\s+(?:\w+\s+){0,2}(?:recorded|documented|available|checked|known|listed|given|obtained|"
    r"reported|measured|provided|mentioned|assessed|performed|specified|stated|done|taken|sure|yet|asked)|"
    r"pending|await(?:ing|ed)?|unavailable|unknown|unverified|unrecorded|unclear|undocumented|unspecified|"
    r"unable|unassessed|missing|no\s+(?:\w+\s+){0,2}(?:record|result|measurement|information)|"
    r"could(?:\s+not|n't)|does(?:\s+not|n't)\s+(?:know|recall)|cannot\s+(?:recall|confirm))\b", re.I)
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
SMALL_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
UNIT_GROUPS = (
    ("mcg", "µg", "μg", "ug", "microgram", "micrograms"), ("mg", "milligram", "milligrams"),
    ("g", "gram", "grams"), ("kg", "kilogram", "kilograms"), ("ml", "milliliter", "millilitre", "milliliters", "millilitres"),
    ("l", "liter", "litre", "liters", "litres"), ("units", "unit", "iu"), ("mmhg",),
    ("mmol/l",), ("mg/dl",), ("mg/l",), ("ng/ml",), ("mcg/ml",), ("g/dl",),
)
UNIT_ALIASES = {name: names[0] for names in UNIT_GROUPS for name in names}
UNIT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(" +
                  "|".join(re.escape(name) for name in sorted(UNIT_ALIASES, key=len, reverse=True)) + r")\b", re.I)
PENDING_RESULT = re.compile(r"^(?:pending\b|not (?:recorded|done|measured|taken|available)\b|missing_information\b|unavailable\b)", re.I)
PROVISIONAL = re.compile(r"^(?:possible|suspected|provisional|rule out)\b", re.I)
DOSE_EVENT = re.compile(
    r"\b(?:single dose|one[- ]time|one dose|administered|administration|given|received|injected|"
    r"took a dose|injection in (?:the )?(?:ed|department|clinic))\b", re.I)
EVENT_CONTEXT = re.compile(
    r"\b(?:single dose|one[- ]time|one dose|\d{1,2}:\d{2}|(?:in|during|this|per) (?:the )?"
    r"(?:emergency department|ed|department|clinic|shift|admission)|stat dose|by injection)\b", re.I)
REGIMEN = re.compile(
    r"\b(?:daily|nightly|weekly|regularly|bid|tid|qid|prn|q\d+h|every \d+ hours?|"
    r"(?:complete|continue) (?:the )?(?:course|regimen)|prescription (?:supplied|issued)|"
    r"for (?:\d+|five|seven|ten|fourteen) days)\b", re.I)
ADMIN_LIST = re.compile(r"^(?:home medications?|current medications?|active medications?|discharge (?:medications?|medicines))\s*:\s*$", re.I)
TEST_NAME = re.compile(
    r"\b(?:lumbar puncture|(?:blood|urine|wound|swab|csf) cultures?|cultures?|"
    r"crystal (?:analysis|microscopy)|(?:chest )?x[- ]?ray|angiography|electrocardiogra(?:m|phy)|"
    r"ecg|ekg|basic labs?|cbc|cmp|tsh|biopsy|ultrasound|echocardiogra(?:m|phy)|"
    r"ct (?:scan|imaging)|mri|radiograph|microscopy|swab)\b", re.I)
TEST_ACTION = re.compile(
    r"\b(?:perform(?:ed)?|underwent|completed|obtained?|obtain|ordered?|order|scheduled|planned|"
    r"sent|collected|sampled|taken|drawn|requested|request|arrang(?:ed|e))\b", re.I)
RESULT_ASSUMPTION = re.compile(
    r"\b(?:results?|reports?|values?)\b.{0,35}\b(?:not (?:yet )?(?:recorded|documented|available|provided)|"
    r"pending|unavailable|unknown|unreported)|\b(?:pending|unavailable|unreported|unknown)\b.{0,20}\b(?:results?|reports?)\b", re.I)


def numeric_values(text):
    # Widely used alternate renderings of a quantity are equivalent at this screen.
    normalized = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text.casefold())
    numbers = {format(Decimal(token).normalize(), "f") for token in NUMBER.findall(normalized)}
    for i, name in enumerate(SMALL_NUMBERS):
        if re.search(rf"\b{name}\b", normalized):
            numbers.add(str(i))
    return numbers


def quantities(text):
    return {(format(Decimal(n).normalize(), "f"), UNIT_ALIASES[u.casefold()])
            for n, u in UNIT.findall(text.casefold())}


def ongoing_medication(note, name, contexts):
    """Require evidence tied to this drug, so a neighbouring prescription cannot clear an isolated dose."""
    term = r"(?<!\w)" + re.escape(name) + r"(?!\w)"
    if re.search(r"\b(?:continue|continues|taking|takes|maintained on|home medication is|discharged on)\s+(?:oral\s+|his\s+|her\s+)?" + term, note, re.I):
        return True
    for _, segment in contexts:
        after = re.split(term, segment, maxsplit=1, flags=re.I)[-1]
        after = re.split(r";|,\s*(?:followed by|then|with|and)|\b(?:followed by|and commenced|and started)\b", after, maxsplit=1, flags=re.I)[0]
        if REGIMEN.search(after):
            return True
    active_list = False
    for line in note.splitlines():
        if ADMIN_LIST.match(line.strip()):
            active_list = True
        elif not line.strip() or line.rstrip().endswith(":"):
            active_list = False
        elif active_list and re.search(term, line, re.I):
            return True
    return False


def status_flags(note, report):
    flags = []
    for entry in report["observations"]:
        value = entry["value"]
        if not PENDING_RESULT.match(value.strip()) and qc.MISSING.search(value):
            flags.append({"code": "unavailable_detail_in_observation", "level": "review", "field": entry["name"]})
    for entry in report["medications"]:
        if entry["status"] != "current":
            continue
        name = entry["name"]
        contexts = qc.snippets(note, name)
        if not contexts:
            continue
        fragments = [text for _, text in contexts]
        event = DOSE_EVENT.search(entry["details"]) or any(DOSE_EVENT.search(s) for s in fragments)
        isolated = EVENT_CONTEXT.search(entry["details"]) or any(EVENT_CONTEXT.search(s) for s in fragments)
        if event and isolated and not ongoing_medication(note, name, contexts):
            flags.append({"code": "isolated_administration_marked_current", "level": "review", "field": name})
    for item in report["missing_information"]:
        if not RESULT_ASSUMPTION.search(item):
            continue
        for procedure in dict.fromkeys(t.group().casefold() for t in TEST_NAME.finditer(item)):
            contexts = [text for _, text in qc.snippets(note, procedure)]
            if any(TEST_ACTION.search(text) for text in contexts) and not any(qc.MISSING.search(text) for text in contexts):
                flags.append({"code": "test_result_status_inferred_from_action", "level": "review", "field": procedure})
    return flags


def fidelity_flags(note, report):
    """Mechanical contradictions and review signals; these do not establish clinical accuracy."""
    flags = []
    if not any(report.values()):
        flags.append({"code": "all_empty_report_requires_source_review", "level": "review"})
    if any(PENDING_RESULT.match(item["value"].strip()) for item in report["observations"]):
        flags.append({"code": "missing_value_in_observations", "level": "rule"})
    if any(PROVISIONAL.match(item["finding"].strip()) for item in report["history"]):
        flags.append({"code": "provisional_finding_in_history", "level": "rule"})
    for item in report["medications"]:
        if item["status"] == "held" and re.search(r"\bran out\b|\brefill gap\b", item["details"], re.I):
            if not re.search(r"order|directed|advised|documented hold", item["details"], re.I):
                flags.append({"code": "refill_gap_marked_held", "level": "rule"})
                break
    if report["missing_information"] and not MISSING_CUE.search(note):
        flags.append({"code": "missing_information_without_explicit_cue", "level": "review"})
    source_numbers = numeric_values(note)
    source_quantities = quantities(note)
    for section, key in (("observations", "value"), ("medications", "details")):
        values = set()
        units = set()
        for item in report[section]:
            values.update(numeric_values(item[key]) - source_numbers)
            for quantity, unit in quantities(item[key]) - source_quantities:
                # A different explicit source unit attached to the same number needs review.
                if any(other_value == quantity for other_value, _ in source_quantities):
                    units.add(f"{quantity} {unit}")
        if values:
            flags.append({"code": f"unmatched_{section}_quantity", "level": "review", "values": sorted(values)})
        if units:
            flags.append({"code": f"changed_{section}_unit", "level": "review", "values": sorted(units)})
    return flags + status_flags(note, report)


def report_sha(report):
    return digest(json.dumps(report, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def decisions_at(path):
    result = {}
    if path is None:
        return result
    for row in jsonl(path).rows:
        d = row.value
        key = (d["case_id"], d["note_sha256"], d["report_sha256"])
        if key in result or d["decision"] not in {"accept", "reject"} or not d.get("reason") or not d.get("reviewer"):
            raise ValueError(f"{path}:{row.number}: invalid or repeated adjudication")
        result[key] = d
    return result


def reviewed_seed_labels():
    review = EXPANDED / "qa/bad-seeds.jsonl"
    if not review.exists():
        return {}
    source = EXPANDED / "inputs/glm-preview"
    original = jsonl(source / "train.jsonl")
    manifest = jsonl(source / "seed-manifest.jsonl")
    if digest(original.raw) != "9eddd281eeeced3df50523b53d7593f8a04d1647453b538a6235db3ee0c987a7":
        raise ValueError("The original 48-pair seed file differs from the reviewed snapshot")
    rejected = {}
    for row in jsonl(review).rows:
        item = row.value
        position = item["row"] - 1
        note, report = study_unpack(original.rows[position].value)
        case = manifest.rows[position].value
        checksum = note_digest(note)
        if (item.get("decision") != "exclude" or checksum != item["note_sha256"] or checksum != case["note_sha256"]
            or item["source_type"] != case["source_type"] or case["case_id"] in rejected):
            raise ValueError(f"{review}:{row.number}: the seed review does not match its recorded training source")
        rejected[case["case_id"]] = {"case_id": case["case_id"], "note_sha256": checksum, "report_sha256": report_sha(report),
                                     "decision": "reject", "reviewer": "Codex source-text seed audit (nonclinical)",
                                     "reason": item["reason"]}
    return rejected


def public_reference_flags(note, report, prior_review):
    flags = fidelity_flags(note, report)
    if prior_review and prior_review["report_sha256"] != report_sha(report):
        flags.append({"code": "reviewed_seed_replacement_needs_adjudication", "level": "review"})
    return flags


def study_unpack(row):
    """An entirely empty but structurally valid output is a separate adjudication case."""
    try:
        return unpack(row)
    except ValueError as error:
        if str(error) != "empty or repeated facts":
            raise
        messages = row["messages"]
        report = json.loads(messages[-1]["content"], object_pairs_hook=unique_keys)
        if any(report.values()):
            raise
        # unpack already checked the roles, note text, seven keys and array types.
        return messages[-2]["content"], report


def source_note_from_invalid_row(row):
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        return None
    users = [msg.get("content") for msg in row["messages"] if isinstance(msg, dict) and msg.get("role") == "user"]
    if len(users) == 1 and isinstance(users[0], str):
        return users[0]
    return None


def label_stream(paths):
    """Read even incomplete JSONL exports. A malformed referencing row must be retried."""
    for path in paths:
        checksum = digest(path.read_bytes())
        receipt = EXPANDED / "receipts" / (path.parent.name + "-job.json")
        job = json.loads(receipt.read_text(encoding="utf-8-sig")).get("id") if receipt.exists() else None
        with path.open(encoding="utf-8-sig") as stream:
            for line, text in enumerate(stream, 1):
                if not text.strip():
                    continue
                origin = {"file": path.parent.name + "/" + path.name, "file_sha256": checksum, "line": line}
                if job:
                    origin["distil_job_id"] = job
                item = None
                try:
                    item = json.loads(text, object_pairs_hook=unique_keys)
                    note, report = study_unpack(item)
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    yield origin, source_note_from_invalid_row(item), None, str(exc)
                else:
                    yield origin, note, report, None


def source_lookup(paths):
    by_note, case_ids = {}, set()
    for path in paths:
        for case in checked_source(path):
            if case["note"] in by_note or case["case_id"] in case_ids:
                raise ValueError(f"{path}: duplicate input note or case ID {case['case_id']}")
            by_note[case["note"]] = case
            case_ids.add(case["case_id"])
    return by_note


def screen(args):
    sources = source_lookup(args.candidates)
    decisions = decisions_at(args.adjudications)
    seed_reviews = reviewed_seed_labels()
    chosen = {}
    rejects, flags_found = [], []
    reports = defaultdict(set)
    matched, usable = set(), set()
    counters = Counter()
    authorized_exports = getattr(args, "authorized_exports", {})
    for origin, note, report, error in label_stream(args.labels):
        counters["cloud_rows"] += 1
        if origin["file"] in authorized_exports and note not in authorized_exports[origin["file"]]:
            counters["outside_submitted_trace_manifest"] += 1
            rejects.append({**origin, "reason": "outside_submitted_trace_manifest",
                            "returned_note_sha256": note_digest(note) if note else None})
            continue
        if error:
            counters["invalid_schema"] += 1
            case = sources.get(note)
            identity = {"case_id": case["case_id"], "note_sha256": case["note_sha256"]} if case else {}
            rejects.append({**origin, **identity, "reason": "invalid_schema", "detail": error})
            continue
        case = sources.get(note)
        if case is None:
            counters["unmatched_source_text"] += 1
            rejects.append({**origin, "reason": "unmatched_source_text", "returned_note_sha256": note_digest(note)})
            continue
        case_id = case["case_id"]
        checksum = report_sha(report)
        matched.add(case_id)
        reports[case_id].add(checksum)
        previous = seed_reviews.get(case_id)
        flags = public_reference_flags(note, report, previous)
        decision = decisions.get((case_id, case["note_sha256"], checksum))
        if previous and previous["report_sha256"] == checksum:
            decision = previous
        trace = {**origin, "case_id": case_id, "source_type": case["source_type"],
                 "note_sha256": case["note_sha256"], "report_sha256": checksum}
        if flags:
            flags_found.append({**trace, "flags": flags, "adjudication": decision})
        if (decision and decision["decision"] == "reject") or (flags and not decision):
            counters["held_for_fidelity"] += 1
            rejects.append({**trace, "reason": "held_for_fidelity", "flags": flags, "adjudication": decision})
            continue
        usable.add(case_id)
        if case_id not in chosen:
            chosen[case_id] = {**case, "report": report, "report_sha256": checksum, "label_origin": origin,
                               "screen_version": SCREEN_VERSION, "fidelity_flags": flags, "adjudication": decision}
    order = list(sources.values())
    accepted = [chosen[c["case_id"]] for c in order if c["case_id"] in chosen]
    missing = [c for c in order if c["case_id"] not in chosen]
    summary = {
        "screen_version": SCREEN_VERSION, "screen_changes": SCREEN_CHANGES,
        "recorded_seed_rejections": len(seed_reviews),
        "counts": dict(counters), "candidate_notes": len(order), "schema_valid_verbatim_notes": len(matched),
        "usable_source_notes": len(usable), "missing_or_quarantined": len(missing),
        "accepted_by_source": Counter(c["source_type"] for c in accepted),
        "missing_by_source": Counter(c["source_type"] for c in missing),
        "flags_by_code": Counter(flag["code"] for item in flags_found for flag in item["flags"]),
        "notes_with_multiple_distinct_schema_valid_references": sum(len(refs) > 1 for refs in reports.values()),
        "selection": "First acceptable reference in supplied export order; verbatim source join, seven-section schema and fidelity checks. Flagged responses require a replacement or checksum-bound adjudication. Flags are screens, not measures of clinical accuracy.",
    }
    for name, rows in (("accepted.jsonl", accepted), ("missing.jsonl", missing), ("fidelity-flags.jsonl", flags_found),
                       ("rejected.jsonl", rejects)):
        write_bytes(args.out / name, encoded(rows))
    write_json(args.out / "screen-summary.json", summary)
    print(json.dumps(summary, indent=2))


def final_public(args):
    """Use the recorded terminal status, submitted trace manifest and raw export of each shard."""
    production = [f"med-production-{n:02d}" for n in range(1, 10)] + [f"hospital-production-{n:02d}" for n in range(1, 6)]
    waiting = [batch for batch in production if not (EXPANDED / "collected" / (batch + ".json")).exists()]
    if waiting:
        raise ValueError(f"Waiting for terminal collection receipts: {', '.join(waiting)}")
    batches = ["initial-train", "med-train-preview", "hospital-train-preview", *production]
    files, stages, authorized_exports = [], {}, {}
    for batch in batches:
        plan = PRIOR / "train-candidates.jsonl" if batch == "initial-train" else EXPANDED / "inputs" / batch / "cases.jsonl"
        authorized = {case["note"] for case in checked_source(plan)}
        receipt = json.loads((EXPANDED / "receipts" / (batch + "-job.json")).read_bytes())
        if receipt["operation"] != "relabel_traces_train":
            raise ValueError(f"{batch}: expected a training trace relabel receipt")
        job = receipt["id"]
        stages[batch] = {"job_id": job, "planned": len(authorized), "plan_sha256": digest(plan.read_bytes())}
        info = stages[batch]
        marker = EXPANDED / "collected" / (batch + ".json")
        output = EXPANDED / "downloads" / batch / "train.jsonl"
        if marker.exists():
            terminal = json.loads(marker.read_bytes())
            if terminal["job_id"] != job:
                raise ValueError(f"{batch}: terminal receipt belongs to a different job")
            info["status"] = terminal["status"]
            if terminal["status"] != "JOB_SUCCESS":
                if terminal["status"] not in {"JOB_FAILURE", "JOB_FAILED", "JOB_CANCELLED", "JOB_CANCELED"}:
                    raise ValueError(f"{batch}: unexpected terminal status")
                info.update(returned=0, reason=terminal.get("failure"))
                continue
            if digest(output.read_bytes()) != terminal["sha256"]:
                raise ValueError(f"{output}: export differs from the terminal receipt")
        else:
            download = EXPANDED / "receipts" / (batch + "-download.json")
            if not download.exists():
                raise ValueError(f"{batch}: missing successful download receipt")
            info["status"] = "DOWNLOADED"
        exported = jsonl(output)
        returned = set()
        mismatched = []
        for row in exported.rows:
            note = source_note_from_invalid_row(row.value)
            if note not in authorized:
                mismatched.append({"line": row.number, "returned_note_sha256": note_digest(note) if note else None})
            else:
                returned.add(note)
        if marker.exists() and terminal["rows"] != len(exported.rows):
            raise ValueError(f"{batch}: export row count changed")
        info.update(returned=len(exported.rows), distinct_matched_to_submission=len(returned),
                    out_of_manifest_rows_quarantined=mismatched,
                    unreturned=len(authorized - returned), export_sha256=digest(exported.raw))
        files.append(output)
        authorized_exports[batch + "/train.jsonl"] = authorized
    screen(argparse.Namespace(candidates=[args.lock / "train-candidates.jsonl"], labels=files,
                              adjudications=args.adjudications, authorized_exports=authorized_exports, out=args.out))
    accepted = [r.value for r in jsonl(args.out / "accepted.jsonl").rows]
    accepted_jobs = Counter(r["label_origin"]["distil_job_id"] for r in accepted)
    for info in stages.values():
        info["accepted"] = accepted_jobs[info["job_id"]]
    selected_jobs = {info["job_id"] for info in stages.values() if info["returned"] > 0}
    if not set(accepted_jobs) <= selected_jobs:
        raise ValueError("An accepted label lacks a matching successful source export")
    audit = {"stages": stages, "source_only_failed_jobs": failed_public_label_jobs(accepted),
             "accepted_sha256": digest((args.out / "accepted.jsonl").read_bytes()),
             "seed_exclusions_sha256": digest(encoded(reviewed_seed_labels().values()))}
    write_json(args.out / "export-ledger.json", audit)


def load_locked(directory):
    ledger = json.loads((directory / "lock.json").read_bytes())
    for filename, expected in LOCKED_ARTIFACTS.items():
        if digest((directory / filename).read_bytes()) != expected or ledger["artifacts"][filename]["sha256"] != expected:
            raise ValueError(f"{directory / filename}: differs from the expanded study lock")
    return list(checked_source(directory / "train-candidates.jsonl")), list(checked_source(directory / "new-test-cases.jsonl"))


def validated_seed_file(path, manifest, train):
    by_note = {r["note"]: r for r in train}
    rows = jsonl(path)
    meta_rows = jsonl(manifest)
    seen = set()
    rejected = reviewed_seed_labels()
    known_bad = []
    for row, metadata in zip(rows.rows, meta_rows.rows, strict=True):
        note, report = study_unpack(row.value)
        case = by_note.get(note)
        if case is None or case["case_id"] in seen:
            raise ValueError(f"{path}:{row.number}: duplicate seed or seed outside the locked public training families")
        for field in ("case_id", "source_group", "source_type", "note_sha256"):
            if metadata.value.get(field) != case[field]:
                raise ValueError(f"{manifest}:{metadata.number}: seed {field} differs from the locked case")
        if "report_sha256" in metadata.value and metadata.value["report_sha256"] != report_sha(report):
            raise ValueError(f"{manifest}:{metadata.number}: reviewed seed handover checksum differs from the uploaded answer")
        seen.add(case["case_id"])
        previous = rejected.get(case["case_id"])
        if previous and previous["report_sha256"] == report_sha(report):
            known_bad.append(case["case_id"])
    if not seen:
        raise ValueError("Generation requires a recorded nonempty training seed file")
    return {"seed_train_sha256": digest(rows.raw), "seed_manifest_sha256": digest(meta_rows.raw),
            "seed_rows": len(seen), "known_incorrect_seed_references": len(known_bad)}


def masked_key(note):
    return note_digest(note_key(re.sub(r"\d+(?:[.,]\d+)?", " NUM ", note)))


def novel(args):
    train, held = load_locked(args.lock)
    seeds = validated_seed_file(args.seeds, args.seed_manifest or args.seeds.with_name("seed-manifest.jsonl"), train)
    seed_windows = qc.copy_index([r.value for r in jsonl(args.seeds).rows])
    origin_fields = {"generation_job_id": args.job_id, **seeds}
    index = anchors()
    add_publisher_reserve(index)
    templates = set()
    for path in (BASE / "train.jsonl", COMMON / "test.jsonl", RUN / "development/test.jsonl"):
        for row in jsonl(path).rows:
            templates.add(masked_key(unpack(row.value)[0]))
    for case in [*held, *train]:
        index.add(case["note"], force=True)
        templates.add(masked_key(case["note"]))
    decisions = decisions_at(args.adjudications)
    accepted, rejects, flagged = [], [], []
    counts = Counter()
    for origin, note, report, error in label_stream(args.labels):
        if origin.get("distil_job_id") and origin["distil_job_id"] != args.job_id:
            raise ValueError("Generation job ID differs from the export's Distil submission receipt")
        counts["export_rows"] += 1
        if error:
            counts["invalid_schema"] += 1
            rejects.append({**origin, "reason": "invalid_schema", "detail": error})
            continue
        checksum = note_digest(note)
        case_id = "glm-novel-" + note_digest(note_key(note))
        ref = report_sha(report)
        template = masked_key(note)
        evidence = {"case_id": case_id, "note_sha256": checksum, "report_sha256": ref, **origin}
        reason = index.match(note)
        if not reason and template in templates:
            reason = "numeric_template_duplicate"
        if not reason and re.search(r"\b(?:return|convert|generate|output|produce)\b[^\n.!?]{0,40}\b(?:handover|json)\b", note, re.I):
            reason = "instruction_in_generated_note"
        if not reason and (qc.identities(note) or qc.identities(json.dumps(report, ensure_ascii=False))):
            reason = "non_placeholder_identifier_in_generated_pair"
        if not reason and qc.seed_reuse(note, seed_windows):
            reason = "substantial_seed_text_reuse"
        if reason:
            counts[reason] += 1
            rejects.append({**evidence, "reason": reason})
            continue
        flags = fidelity_flags(note, report)
        decision = decisions.get((case_id, checksum, ref))
        if flags:
            flagged.append({**evidence, "flags": flags, "adjudication": decision})
        if (decision and decision["decision"] == "reject") or (flags and not decision):
            counts["held_for_fidelity"] += 1
            rejects.append({**evidence, "reason": "held_for_fidelity", "flags": flags})
            continue
        index.add(note)
        templates.add(template)
        accepted.append({
            "case_id": case_id, "source_type": "glm_novel", "source_group": case_id,
            "source_revision": "zai.glm-5.3-low-thinking", "source_group_basis": "normalized generated-note identity",
            "study_split": "train", "slice": "teacher_generated", "note": note, "note_sha256": checksum,
            "report": report, "report_sha256": ref, "label_origin": {**origin, **origin_fields},
            "screen_version": SCREEN_VERSION, "fidelity_flags": flags, "adjudication": decision,
        })
    for name, rows in (("accepted.jsonl", accepted), ("rejected.jsonl", rejects), ("fidelity-flags.jsonl", flagged)):
        write_bytes(args.out / name, encoded(rows))
    summary = {
        "screen_version": SCREEN_VERSION, "screen_changes": SCREEN_CHANGES,
        "counts": dict(counts), "accepted": len(accepted), **origin_fields,
        "flags_by_code": Counter(f["code"] for item in flagged for f in item["flags"]),
        "generated_lineage": "The recorded seeds come only from locked training families. Distil's generated pairs do not identify an individual parent case or longitudinal patient. Generated-note hashes, numeric-template matches and word-trigram screening cover detectable repeats.",
    }
    write_json(args.out / "novel-summary.json", summary)
    print(json.dumps(summary, indent=2))


def approved_record(row, location, seed_reviews=None):
    note = row["note"]
    if row.get("note_sha256") != note_digest(note) or row.get("report_sha256") != report_sha(row["report"]):
        raise ValueError(f"{location}: note or handover checksum changed after screening")
    study_unpack(example(note, row["report"]))
    known_bad = (seed_reviews or {}).get(row["case_id"])
    if known_bad and known_bad["report_sha256"] == row["report_sha256"]:
        raise ValueError(f"{location}: the exact label was rejected during source-text review of the GLM seeds")
    flags = public_reference_flags(note, row["report"], known_bad)
    if row.get("screen_version") != SCREEN_VERSION or flags != row.get("fidelity_flags") or not row.get("label_origin", {}).get("file_sha256"):
        raise ValueError(f"{location}: rerun screening to validate the current rules and label provenance")
    review = row.get("adjudication")
    if flags or review:
        bound = {"decision": "accept", "case_id": row["case_id"], "note_sha256": row["note_sha256"],
                 "report_sha256": row["report_sha256"]}
        if not review or any(review.get(k) != v for k, v in bound.items()) or not review.get("reason") or not review.get("reviewer"):
            raise ValueError(f"{location}: flagged handover requires a checksum-bound acceptance")
    return row


def spot_selection(pool, job_id, count, salt, exclude_reviewed):
    rows = [record.value for record in pool.rows]
    if count < 1 or len(rows) < count:
        raise ValueError("the accepted pool must contain the complete requested sample")
    seen = set()
    for row in rows:
        checksum = row["note_sha256"]
        if (row["label_origin"]["generation_job_id"] != job_id or checksum in seen
                or checksum != note_digest(row["note"]) or row["report_sha256"] != report_sha(row["report"])):
            raise ValueError("source, label or job lineage differs from the accepted generation pool")
        seen.add(checksum)
    excluded = {record.value["case_id"] for path in exclude_reviewed for record in jsonl(path).rows}
    eligible = [row for row in rows if row["case_id"] not in excluded]
    if len(eligible) < count:
        raise ValueError("there are too few previously unreviewed eligible cases")
    prefix = job_id + "|" + (salt + "|" if salt else "")
    def rank(row):
        return digest((prefix + row["note_sha256"]).encode("ascii"))
    selected = sorted(eligible, key=rank)[:count]
    records = [{key: row[key] for key in ("case_id", "note_sha256", "report_sha256", "note", "report")}
               for row in selected]
    packet = encoded(records)
    summary = {"generation_job_id": job_id, "candidate_pairs": len(rows), "sampled": len(selected),
               "accepted_sha256": digest(pool.raw), "review_packet_sha256": digest(packet),
               "selection": "Ascending SHA-256 of generation_job_id, pipe, and note_sha256."}
    if salt or exclude_reviewed:
        summary.update(selection="Ascending SHA-256 of the recorded prefix followed by note_sha256.",
                       prefix=prefix, eligible_after_exclusions=len(eligible),
                       exclusion_manifest_digests=[digest(path.read_bytes()) for path in exclude_reviewed])
    return records, packet, summary


def spot_check(args):
    """Draw a reproducible source-review sample before correcting any production labels."""
    _, packet, summary = spot_selection(jsonl(args.accepted), args.job_id, args.count, args.salt, args.exclude_reviewed)
    immutable_files(args.out, {"review.jsonl": packet})
    write_json(args.out / "selection.json", summary)
    print(json.dumps(summary, indent=2))


def replay_residual_gates(args):
    """Recreate both native review collections, then match the exact ordered accepted streams."""
    import expanded_label_review as review

    result = review.read_document(args.qwen_accepted.with_name("summary.json"))
    terminal = {"JOB_SUCCESS", "JOB_FAILURE", "JOB_FAILED", "JOB_CANCELED", "JOB_CANCELLED"}
    if (result["mode"] != "followup" or result["judge"] != review.FOLLOWUP_JUDGE or not result["shards"]
        or any(s["status"] not in terminal for s in result["shards"].values())):
        raise ValueError("The final freeze requires terminal receipts for every Qwen follow-up shard")
    options = argparse.Namespace(
        package=args.qwen_package, first_package=args.broad_package, first_results=args.broad_accepted.parent,
        pool=args.first_pass, generation_job_id=review.GENERATION_JOB, preview_packet=args.initial_packet,
        preview_selection=args.initial_packet.with_name("selection.json"), confirmed_rejections=args.confirmed_status,
        manual_review=[args.initial_packet.with_name(f"assessment-{suffix}.jsonl") for suffix in ("a", "b")],
        judge=review.FOLLOWUP_JUDGE, judge_config=args.qwen_config, exports=EXPANDED / "results",
        collected=EXPANDED / "collected", run_label=[f"{name}={s['run_label']}" for name, s in result["shards"].items()],
    )
    request, prompts, request_hash, original_sample = review.read_locked_request(options)
    if request.get("required_grader") != review.FOLLOWUP_JUDGE or request["mode"] != "followup":
        raise ValueError("Expected the frozen second-stage Qwen review of broad-pass pairs")
    proof, artifacts = review.collect_artifacts(options, request, prompts, request_hash, original_sample)
    if proof != result or any(args.qwen_accepted.with_name(n).read_bytes() != v for n, v in artifacts.items()):
        raise ValueError("The final Qwen review summary or dispositions differ from native replay")
    broad, qwen = jsonl(args.broad_accepted), jsonl(args.qwen_accepted)
    if (digest(broad.raw) != request["parent"]["accepted_sha256"] or qwen.raw != artifacts["accepted.jsonl"]
        or request["parent"]["retained_rows"] != len(broad.rows) or len(qwen.rows) != result["dispositions"].get("retained", 0)):
        raise ValueError("Accepted training streams disagree with their two replayed review jobs")
    verdicts = {r.value["case_id"]: r.value["disposition"] for r in jsonl(args.qwen_accepted.with_name("verdicts.jsonl")).rows}
    return broad, qwen, verdicts


def residual_packet(path, pool, count, exclusions):
    import expanded_label_review as review

    cases, packet, selection = spot_selection(pool, review.GENERATION_JOB, count, "post-screen-v1", exclusions)
    if path.read_bytes() != packet or review.read_document(path.with_name("selection.json")) != selection:
        raise ValueError(f"{path}: residual packet differs from the predeclared rank, source, or label")
    if count == 40 and digest(packet) != PROSPECTIVE_REVIEW_SHA:
        raise ValueError("The prospective 40-case review differs from the packet frozen before Qwen predictions")
    return cases


def residual_artifacts(args, broad, qwen, dispositions):
    import expanded_label_review as review

    exclusions = [args.initial_packet, args.confirmed_status]
    prefix = residual_packet(args.prefix_packet, broad, 40, exclusions)
    selected = residual_packet(args.selected_packet, qwen, 24, exclusions)
    ratings, prefix_files = review.manual_assessments(args.prefix_assessments, prefix)
    selected_ids = {c["case_id"] for c in selected}
    overlap = selected_ids & ratings.keys()
    extra_ids = {r.value["case_id"] for p in args.extra_assessments for r in jsonl(p).rows}
    if not extra_ids <= selected_ids or selected_ids - ratings.keys() - extra_ids:
        missing = sorted(selected_ids - ratings.keys() - extra_ids)
        raise ValueError(f"Additional ratings must cover the remaining selected cases and belong to the final 24. Missing: {missing}")
    extras, extra_files = review.manual_assessments(args.extra_assessments, [r for r in selected if r["case_id"] in extra_ids])
    if any(ratings[key]["category"] != extras[key]["category"] for key in ratings.keys() & extras.keys()):
        raise ValueError("Overlapping source assessments disagree on a final residual verdict")
    all_ratings = ratings | extras
    definite = {key for key, r in all_ratings.items() if r["category"] == "definite"}
    retained = {row.value["case_id"] for row in qwen.rows}
    if (len(retained) != len(qwen.rows) or set(dispositions) != {r.value["case_id"] for r in broad.rows}
        or retained != {key for key, status in dispositions.items() if status == "retained"}):
        raise ValueError("The Qwen case-level dispositions do not match the broad and follow-up streams")
    cuts = retained & definite
    initial_lines = qwen.raw.splitlines(keepends=True)
    accepted = b"".join(line for line, row in zip(initial_lines, qwen.rows, strict=True) if row.value["case_id"] not in cuts)

    def sample_stats(rows, file):
        counts = Counter(all_ratings[r["case_id"]]["category"] for r in rows)
        return {"n": len(rows), "counts": {c: counts[c] for c in review.REVIEW_CATEGORIES},
                "definite_fraction": counts["definite"] / len(rows), "packet_sha256": digest(file.read_bytes())}

    grouped = {}
    for category in review.REVIEW_CATEGORIES:
        states = Counter(dispositions[key] for key, r in ratings.items() if r["category"] == category)
        n = sum(states.values())
        grouped[category] = {"reviewed": n, "retained": states["retained"], "fraction": states["retained"] / n if n else None,
                             "dispositions": dict(sorted(states.items()))}
    evidence = {"first_pass": args.first_pass, "broad_accepted": args.broad_accepted,
                "broad_summary": args.broad_accepted.with_name("summary.json"), "qwen_accepted": args.qwen_accepted,
                "qwen_summary": args.qwen_accepted.with_name("summary.json"), "original_sample": args.initial_packet,
                "confirmed_status": args.confirmed_status, "prospective_selection": args.prefix_packet.with_name("selection.json"),
                "residual_selection": args.selected_packet.with_name("selection.json")}
    summary = {
        "candidates": {"broad_retained": len(broad.rows), "qwen_retained": len(qwen.rows), "new_confirmed_removed": len(cuts),
                       "reviewed_definite_unique": len(definite), "already_withheld_by_qwen": len(definite - cuts),
                       "final_retained": len(qwen.rows) - len(cuts)},
        "prospective_40": sample_stats(prefix, args.prefix_packet), "residual_24": sample_stats(selected, args.selected_packet),
        "qwen_retention_on_prospective_40": grouped, "overlap_40_and_24": len(overlap),
        "newly_reviewed_for_24": len(selected_ids - overlap), "accepted_sha256": digest(accepted),
        "evidence_sha256": {key: digest(path.read_bytes()) for key, path in evidence.items()} |
                           {"prospective_assessments": [r["sha256"] for r in prefix_files],
                            "additional_assessments": [r["sha256"] for r in extra_files]},
        "interpretation": "Both samples use nonclinical Codex source review of training labels. The 40 were sampled before Qwen grading. The 24 were sampled among Qwen survivors before residual exclusions. Shared cases count once when removing confirmed errors. The remaining training examples have no clinical accuracy estimate.",
    }
    return accepted, summary


def residual_freeze(args):
    accepted, summary = residual_artifacts(args, *replay_residual_gates(args))
    encoded_summary = (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode()
    immutable_files(args.out, {"accepted.jsonl": accepted, "quality-summary.json": encoded_summary})
    print(json.dumps(summary, indent=2))


def public_labels(paths, candidates):
    by_id = {c["case_id"]: c for c in candidates}
    accepted = {}
    seed_reviews = reviewed_seed_labels()
    for path in paths:
        for row in jsonl(path).rows:
            record = approved_record(row.value, f"{path}:{row.number}", seed_reviews)
            case_id = record["case_id"]
            case = by_id.get(case_id)
            if not case or case["note"] != record["note"] or group(case) != group(record):
                raise ValueError(f"{path}:{row.number}: case does not match its locked source note and family")
            if case_id in accepted:
                raise ValueError(f"{path}:{row.number}: repeated accepted case {case_id}; join retries in screen")
            accepted[case_id] = {**case, **{k: record[k] for k in (
                "report", "report_sha256", "screen_version", "fidelity_flags", "adjudication", "label_origin")}}
    return accepted


def replay_reference_edits(parent, changes, note):
    amended = deepcopy(parent)
    for edit in changes:
        if not edit["reason"] or not edit["literal_source_evidence"] or any(
            not q or q not in note for q in edit["literal_source_evidence"]
        ):
            raise ValueError("A reference amendment lacks verbatim source evidence")
        tokens = edit["field"].split("/")
        if tokens[0] or len(tokens) < 2:
            raise ValueError("Invalid amended field path")
        obj = amended
        for tok in tokens[1:-1]:
            obj = obj[int(tok)] if isinstance(obj, list) else obj[tok]
        key, value = tokens[-1], edit["after"]
        if key == "-":
            if not isinstance(obj, list) or edit["before"] is not None:
                raise ValueError("Invalid append to a reference array")
            obj.append(value)
            continue
        if isinstance(obj, list):
            key = int(key)
        if obj[key] != edit["before"]:
            raise ValueError("A reference amendment does not match the named official parent field")
        if value is None:
            del obj[key]
        else:
            obj[key] = value
    return amended


def official_export(name, cache):
    parts = Path(name).parts
    if len(parts) != 2 or parts[1] != "test.jsonl" or not re.fullmatch(r"[a-zA-Z0-9_-]+", parts[0]):
        raise ValueError(f"Unrecognized official reference export {name}")
    if name not in cache:
        export = jsonl(EXPANDED / "downloads" / name)
        receipt = json.loads((EXPANDED / "receipts" / (parts[0] + "-job.json")).read_bytes())
        cache[name] = export, digest(export.raw), receipt["id"]
    return cache[name]


def official_parent(origin, case, cache):
    name = origin["file"]
    export, checksum, job = official_export(name, cache)
    if checksum != origin["export_sha256"] or job != origin["job_id"]:
        raise ValueError(f"{name}: mismatch between a GLM parent, its archived export and the job receipt")
    source = export.rows[origin["line"] - 1]
    if source.number != origin["line"] or digest(source.raw) != origin["raw_line_sha256"] or source_note_from_invalid_row(source.value) != case["note"]:
        raise ValueError(f"{name}:{source.number}: GLM parent does not reproduce the locked note and raw line")
    parent = json.loads(source.value["messages"][-1]["content"], object_pairs_hook=unique_keys)
    if report_sha(parent) != origin["report_sha256"]:
        raise ValueError("Official parent handover hash mismatch")
    return parent


def freeze_references(args):
    """Finalize only after an independent source check of every edited clinical reference."""
    _, held = load_locked(args.lock)
    by_id = {c["case_id"]: c for c in held}
    original = public_labels(args.glm_accepted, held)
    cache = {}
    for record in original.values():
        trace = record["label_origin"]
        export, checksum, job = official_export(trace["file"], cache)
        raw_row = export.rows[trace["line"] - 1]
        note, report = study_unpack(raw_row.value)
        if (raw_row.number != trace["line"] or checksum != trace["file_sha256"] or job != trace.get("distil_job_id")
            or note != record["note"] or report != record["report"]):
            raise ValueError(f"{record['case_id']}: archived GLM label differs from its source and submission receipt")
    packet, audit = jsonl(args.packet), jsonl(args.audit)
    report_hash = digest(packet.raw)
    audit_hash = digest(audit.raw)
    votes = {}
    for row in audit.rows:
        v = row.value
        key = (v["case_id"], v["note_sha256"], v["report_sha256"])
        if key in votes or v.get("verdict") not in {"pass", "revise"} or not v.get("reason") or not v.get("reviewer"):
            raise ValueError(f"{args.audit}:{row.number}: malformed or repeated independent review")
        votes[key] = (v, row.number)
    additions, log = {}, []
    for row in packet.rows:
        p = row.value
        case_id = p["case_id"]
        case = by_id[case_id]
        if case_id in original or case_id in additions or case["note"] != p["note"] or case["note_sha256"] != p["note_sha256"]:
            raise ValueError(f"{case_id}: amendment would replace an accepted case or change a locked source note")
        parent = official_parent(p["official_glm_parent"], case, cache)
        revised = replay_reference_edits(parent, p["field_changes"], case["note"])
        if parent != p["parent_report"] or revised == parent or revised != p["corrected_report"] or report_sha(revised) != p["report_sha256"]:
            raise ValueError(f"{case_id}: the archived field modifications do not reproduce the proposed answer")
        study_unpack(example(case["note"], revised))
        review = votes.get((case_id, case["note_sha256"], p["report_sha256"]))
        if not review or review[0]["verdict"] != "pass" or review[0]["reviewer"] == p["editor"]:
            raise ValueError(f"{case_id}: an independent source-text pass bound to the corrected answer is required")
        vote, audit_line = review
        method = "GLM 5.3 plus Codex source-text adjudication"
        if p.get("reference_method") != method:
            raise ValueError(f"{case_id}: missing corrected reference attribution")
        lineage = {"file":args.packet.parent.name + "/" + args.packet.name, "file_sha256":report_hash, "line":row.number,
                   "reference_method":method, "editor":p["editor"], "official_glm_parent":p["official_glm_parent"],
                   "field_changes":p["field_changes"], "independent_source_review":{**vote, "file_sha256":audit_hash, "line":audit_line}}
        flags = fidelity_flags(case["note"], revised)
        decision = {"case_id":case_id, "note_sha256":case["note_sha256"], "report_sha256":p["report_sha256"],
                    "decision":"accept", "reviewer":vote["reviewer"], "reason":vote["reason"]}
        record = {**case, "report":revised, "report_sha256":p["report_sha256"], "label_origin":lineage,
                  "screen_version":SCREEN_VERSION, "fidelity_flags":flags, "adjudication":decision}
        approved_record(record, case_id)
        additions[case_id] = record
        log.append({"case_id":case_id, "source_type":case["source_type"], "note_sha256":case["note_sha256"],
                    "report_sha256":p["report_sha256"], **lineage})
    if set(original) | set(additions) != set(by_id):
        raise ValueError("Every locked diagnostic note must have an acceptable original or a separately verified amendment")
    labels = original | additions
    result = encoded(labels[c["case_id"]] for c in held)
    summary = {"screen_version":SCREEN_VERSION, "original_400_sha256":LOCKS["common_test"], "diagnostic_rows":len(held),
               "unaltered_glm_references":len(original), "source_text_amendments":len(additions),
               "amendments_by_source":Counter(r["source_type"] for r in additions.values()),
               "diagnostic_accepted_sha256":digest(result), "packet_sha256":report_hash, "independent_audit_sha256":audit_hash,
               "reference_authorship":"Source-based SLM benchmark. The amended subset uses saved GLM responses corrected by a Codex editor and independently source-checked by a second Codex reviewer. All review was nonclinical."}
    immutable_files(args.out, {"accepted.jsonl":result, "amendment-manifest.jsonl":encoded(log),
                              "reference-summary.json":(json.dumps(summary,indent=2)+"\n").encode()})
    print(json.dumps(summary, indent=2))


def stratified(records, limit):
    if limit is not None and not 0 < limit <= len(records):
        raise ValueError(f"Requested {limit} rows but {len(records)} are eligible")
    sources = defaultdict(list)
    for item in records:
        sources[item["source_type"]].append(item)
    pools = [sorted(rows, key=lambda r: note_digest("expanded-public-mix-v1|" + r["case_id"]))
             for _, rows in sorted(sources.items())]
    ordered = [pool[i] for i in range(max(map(len, pools), default=0)) for pool in pools if i < len(pool)]
    return ordered[:limit]


def original_provenance(base):
    candidates = {}
    for path in (RUN / "accepted-stage1.jsonl", RUN / "accepted-stage2.jsonl",
                 SCALING / "curated/broad-full.jsonl", SCALING / "curated/observations-full.jsonl"):
        split = jsonl(path)
        checksum = digest(split.raw)
        for row in split.rows:
            note, report = unpack(row.value)
            key = note_digest(note), report_sha(report)
            if key in candidates:
                raise ValueError(f"Original training lineage is ambiguous at {path}:{row.number}")
            candidates[key] = {"pool": path.stem, "pool_sha256": checksum, "pool_line": row.number}
    manifests = []
    for row in base.rows:
        note, report = unpack(row.value)
        checksum, ref = note_digest(note), report_sha(report)
        label = candidates.pop((checksum, ref))
        case_id = "original-glm-" + checksum
        manifests.append({"training_line": row.number, "case_id": case_id, "source_type": "original_glm",
                          "source_group": case_id, "source_group_basis": "generated note identity; upstream family unavailable",
                          "note_sha256": checksum, "report_sha256": ref, "training_row_sha256": digest(row.raw),
                          "label_origin": label})
    if candidates:
        raise ValueError("Original training provenance contains unexpected extra rows")
    return manifests


def addition_data(rows, offset):
    additions, provenance = [], []
    for line, row in enumerate(rows, offset + 1):
        data = encoded([example(row["note"], row["report"])])
        additions.append(data)
        provenance.append({k: v for k, v in row.items() if k not in {"note", "report"}} |
                          {"training_line": line, "training_row_sha256": digest(data)})
    return b"".join(additions), provenance


def failed_public_label_jobs(selected):
    """Account for zero-yield runs separately from source eligibility or schema screening."""
    by_job = Counter(row["label_origin"].get("distil_job_id") for row in selected)
    failures = []
    for failure in sorted((EXPANDED / "receipts").glob("*-failure-log.json")):
        batch = failure.name.removesuffix("-failure-log.json")
        receipt = failure.with_name(batch + "-job.json")
        plan = EXPANDED / "inputs" / batch / "cases.jsonl"
        if not (receipt.exists() and plan.exists()):
            continue
        meta = json.loads(receipt.read_bytes())
        if meta.get("operation") != "relabel_traces_train":
            continue
        log = json.loads(failure.read_bytes()).get("logs", "")
        sources = Counter(row.value["source_type"] for row in jsonl(plan).rows)
        failures.append({"batch": batch, "distil_job_id": meta["id"], "planned_by_source": sources,
                         "failure_log_sha256": digest(failure.read_bytes()), "upstream_403": "Error code: 403" in log,
                         "selected_rows_from_this_job": by_job[meta["id"]]})
    return failures


def generation_evidence(receipt_path, inputs, train):
    """Bind the frozen augmentation to the reviewed seed upload and literal rows of one completed generation."""
    job = json.loads(receipt_path.read_bytes())
    stage = receipt_path.name.removesuffix("-job.json")
    upload = json.loads((EXPANDED / "receipts/glm-reviewed-preview-root.json").read_bytes())
    if (job["operation"] != "generate_synthetic_data_train" or upload["operation"] != "direct_upload"
        or upload["status"] != "JOB_SUCCESS" or job["parent_dataset_id"] != upload["id"]):
        raise ValueError(f"{stage}: generation is not a child of the reviewed seed upload")
    for path, records in inputs.items():
        for row in records.rows:
            origin = row.value.get("label_origin", {})
            if origin.get("generation_job_id") != job["id"] or origin.get("distil_job_id") != job["id"]:
                raise ValueError(f"{path}:{row.number}: screened row does not belong to the expected generation job {job['id']}")
    seeds = validated_seed_file(REVIEWED_SEEDS / "train.jsonl", REVIEWED_SEEDS / "seed-manifest.jsonl", train)
    if (seeds["seed_train_sha256"] != "9fcf8b64b58651d0c3ffe7e0b43147018d3539fd6683ec2b03f9c45f680e6090"
        or seeds["seed_manifest_sha256"] != "5f5fa51d13597e612be5cb4204a86ec6624476345beadb291e088a97619ebf90"
        or seeds["known_incorrect_seed_references"] or seeds["seed_rows"] != 32):
        raise ValueError("Generation seed files differ from the reviewed 32-pair cloud submission")
    marker = EXPANDED / "collected" / (stage + ".json")
    if not marker.is_file():
        raise ValueError(f"{stage}: waiting for the terminal dataset download receipt")
    terminal = json.loads(marker.read_bytes())
    raw = EXPANDED / "downloads" / stage / "train.jsonl"
    if (terminal["status"] != "JOB_SUCCESS" or terminal["job_id"] != job["id"]
        or (EXPANDED / terminal["output"].replace("\\", "/")).resolve() != raw.resolve()
        or terminal["sha256"] != digest(raw.read_bytes())):
        raise ValueError(f"{stage}: downloaded generation export differs from its success receipt")
    rows = {}
    returned = 0
    for origin, note, report, error in label_stream([raw]):
        returned += 1
        if not error:
            rows[origin["line"]] = (note_digest(note), report_sha(report))
    if returned != terminal["rows"]:
        raise ValueError(f"{raw}: returned row count differs from the collection receipt")
    expected = {"generation_job_id": job["id"], "distil_job_id": job["id"], **seeds,
                "file": stage + "/train.jsonl", "file_sha256": terminal["sha256"]}
    for path, records in inputs.items():
        for row in records.rows:
            origin = row.value["label_origin"]
            if (any(origin.get(k) != v for k, v in expected.items()) or
                rows.get(origin.get("line")) != (row.value["note_sha256"], row.value["report_sha256"])):
                raise ValueError(f"{path}:{row.number}: handover does not match its official generated pair and seeds")
    return {**expected, "parent_dataset_id": upload["id"], "export_rows": returned}


def assemble(args):
    candidates, held = load_locked(args.lock)
    seed_reviews = reviewed_seed_labels()
    if len(seed_reviews) < 17:
        raise ValueError("Restore the source-text review of the original 48 GLM seeds before freezing training")
    checks = ((BASE / "train.jsonl", "base_train"), (COMMON / "test.jsonl", "common_test"),
              (COMMON / "manifest.jsonl", "common_manifest"))
    for path, name in checks:
        verify(path, name)
    test_labels = public_labels(args.test_accepted, held)
    missing = [c["case_id"] for c in held if c["case_id"] not in test_labels]
    if missing:
        raise ValueError(f"The 585-case evaluation lacks {len(missing)} usable labels; first IDs: {missing[:10]}")
    ordered_tests = [test_labels[c["case_id"]] for c in held]
    controlled = stratified(public_labels(args.train_accepted, candidates).values(), args.public_limit)
    if set(r["source_type"] for r in controlled) != set(DIAGNOSTIC_COUNTS):
        raise ValueError("The public-mix arm requires accepted labels from all four source collections")
    novel_records = []
    novel_duplicates = Counter()
    generation = None
    if args.novel_accepted:
        receipt = getattr(args, "expected_generation_receipt", PRODUCTION_GENERATION)
        screened = {path: jsonl(path) for path in args.novel_accepted}
        if args.out.resolve() == (ASSEMBLY / "final").resolve():
            if receipt.resolve() != PRODUCTION_GENERATION.resolve() or len(screened) != 1 or args.novel_limit is not None:
                raise ValueError("The final augmented arm requires the complete residual-reviewed production pool")
            path, records = next(iter(screened.items()))
            audit = path.with_name("quality-summary.json")
            if not audit.is_file():
                raise ValueError("Run residual-freeze before assembling the final augmented arm")
            quality = json.loads(audit.read_bytes())
            if (quality["accepted_sha256"] != digest(records.raw) or quality["candidates"]["final_retained"] != len(records.rows)
                or quality["prospective_40"]["packet_sha256"] != PROSPECTIVE_REVIEW_SHA or quality["residual_24"]["n"] != 24):
                raise ValueError("The final augmentation does not match the residual-reviewed training rows")
        generation = generation_evidence(receipt, screened, candidates)
        index = anchors()
        for case in [*held, *candidates]:
            index.add(case["note"], force=True)
        templates = set()
        for path, records in screened.items():
            for row in records.rows:
                record = approved_record(row.value, f"{path}:{row.number}")
                if (record.get("source_type") != "glm_novel" or not record["label_origin"].get("generation_job_id")
                    or not record["label_origin"].get("seed_manifest_sha256")
                    or record["case_id"] != "glm-novel-" + note_digest(note_key(record["note"]))):
                    raise ValueError(f"{path}:{row.number}: missing generated-case provenance")
                key = masked_key(record["note"])
                duplicate = "numeric_template_duplicate" if key in templates else index.add(record["note"])
                if duplicate:
                    novel_duplicates[duplicate] += 1
                    continue
                templates.add(key)
                novel_records.append(record)
        if not novel_records:
            raise ValueError("No distinct teacher-generated rows survived final cross-job screening")
    generated = stratified(novel_records, args.novel_limit) if novel_records else []
    if args.novel_limit is not None and not generated:
        raise ValueError("--novel-limit requires accepted generated records")

    base = jsonl(BASE / "train.jsonl")
    common = jsonl(COMMON / "test.jsonl")
    legacy_provenance = original_provenance(base)
    diagnostics = encoded(example(c["note"], c["report"]) for c in ordered_tests)
    combined = append_jsonl(common.raw, diagnostics)
    eval_meta = (args.lock / "evaluation-manifest.jsonl").read_bytes()
    public_data, public_provenance = addition_data(controlled, len(base.rows))
    control = append_jsonl(base.raw, public_data)
    metadata = {filename: (BASE / filename).read_bytes() for filename in METADATA}
    config_line = b"  student_model_name: Qwen3.5-2B"
    if metadata["config.yaml"].count(config_line) != 1:
        raise ValueError("Unexpected frozen config; verify the 4B student before upload")
    metadata["config.yaml"] = metadata["config.yaml"].replace(config_line, b"  student_model_name: Qwen3.5-4B")
    arms = {"baseline": (base.raw, legacy_provenance), "control": (control, legacy_provenance + public_provenance)}
    if generated:
        generated_data, generated_provenance = addition_data(generated, len(legacy_provenance) + len(public_provenance))
        arms["augmented"] = (append_jsonl(control, generated_data), arms["control"][1] + generated_provenance)
    artifacts = {
        "evaluation/common/test.jsonl": common.raw, "evaluation/common/manifest.jsonl": (COMMON / "manifest.jsonl").read_bytes(),
        "evaluation/combined/test.jsonl": combined, "evaluation/combined/manifest.jsonl": eval_meta,
        "evaluation/diagnostic/test.jsonl": diagnostics, "evaluation/diagnostic/manifest.jsonl": encoded(meta(c) for c in held),
        "provenance/diagnostic-references.jsonl": encoded({k: v for k, v in r.items() if k not in {"note", "report"}} for r in ordered_tests),
    }
    summary = {
        "screen_version": SCREEN_VERSION, "screen_changes": SCREEN_CHANGES,
        "lock_sha256": digest((args.lock / "lock.json").read_bytes()), "arms": {},
        "new_reference_authorship": Counter(r["label_origin"].get("reference_method", "Unaltered GLM handover") for r in ordered_tests),
        "common_evaluation": fingerprint(common.raw, len(common.rows)), "diagnostic_evaluation": fingerprint(diagnostics, len(held)),
        "evaluation_manifest": fingerprint(eval_meta, len(common.rows) + len(held)),
        "public_candidates": len(candidates), "public_selected": len(controlled),
        "reviewed_seed_rejections": len(seed_reviews),
        "reviewed_seed_rejections_sha256": digest(encoded(seed_reviews.values())),
        "public_candidates_by_source": Counter(r["source_type"] for r in candidates),
        "public_selected_by_source": Counter(r["source_type"] for r in controlled),
        "failed_public_label_jobs": failed_public_label_jobs(controlled),
        "novel_selected": len(generated), "novel_distinct_across_exports": len(novel_records),
        "novel_duplicates_removed_at_final_merge": dict(novel_duplicates),
        "input_exports": [{"filename": p.parent.name + "/" + p.name, "sha256": digest(p.read_bytes())}
                          for p in [*args.train_accepted, *args.test_accepted, *(args.novel_accepted or [])]],
        "config_sha256": digest(metadata["config.yaml"]), "task_sha256": digest(metadata["job_description.json"]),
        "selection": "Original 10k preserved byte-for-byte. New public labels are screened then interleaved across sources with stable hashed case order. Augmentation appends unique teacher-generated pairs. Only note and assistant handover are sent as messages.",
    }
    for arm, (data, provenance) in arms.items():
        for filename, content in {**metadata, "train.jsonl": data, "test.jsonl": combined}.items():
            artifacts[f"{arm}/{filename}"] = content
        prov = encoded(provenance)
        artifacts[f"provenance/{arm}-train.jsonl"] = prov
        summary["arms"][arm] = {"train": fingerprint(data, len(provenance)),
                                "test": fingerprint(combined, len(common.rows) + len(held)),
                                "train_manifest": fingerprint(prov, len(provenance))}
    if generation:
        summary["novel_generation"] = generation
    existing = args.out / "assembly-summary.json"
    if existing.exists():
        prior = json.loads(existing.read_bytes())
        if any(summary["arms"].get(k) != v for k, v in prior["arms"].items()):
            raise ValueError("Existing frozen arms differ; choose a new output directory")
    immutable_files(args.out, artifacts)
    write_json(existing, summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    candidates = commands.add_parser("candidates", help="screen pinned SimSUM and Microsoft training sources")
    candidates.add_argument("--mts-validation", type=Path, default=ASSEMBLY / "MTS_Dataset_ValidationSet.csv")
    candidates.add_argument("--out", type=Path, default=ASSEMBLY)
    candidates.set_defaults(run=build_candidates)
    freeze = commands.add_parser("lock", help="freeze 585 held-out notes and cross-screen all public training sources")
    freeze.add_argument("--train", nargs="+", type=Path, help="ordered public training candidate files")
    freeze.add_argument("--holdouts", nargs="+", type=Path, help="ordered diagnostic files, original 85 first")
    freeze.add_argument("--out", type=Path, default=LOCKED)
    freeze.set_defaults(run=lock)
    labels = commands.add_parser("screen", help="join cloud labels verbatim and export missing inputs and fidelity flags")
    labels.add_argument("--candidates", nargs="+", type=Path, required=True)
    labels.add_argument("--labels", nargs="+", type=Path, required=True)
    labels.add_argument("--adjudications", type=Path)
    labels.add_argument("--out", type=Path, required=True)
    labels.set_defaults(run=screen)
    full = commands.add_parser("final-public", help="screen only verified terminal training shards and record per-job attrition")
    full.add_argument("--lock", type=Path, default=LOCKED)
    full.add_argument("--out", type=Path, default=ASSEMBLY / "final-public-screen")
    full.add_argument("--adjudications", type=Path)
    full.set_defaults(run=final_public)
    refs = commands.add_parser("references", help="verify edits, independent review and official GLM parentage before freezing 185 references")
    refs.add_argument("--lock", type=Path, default=LOCKED)
    refs.add_argument("--glm-accepted", type=Path, nargs="+", default=[ASSEMBLY / "panel-guided-v2/accepted.jsonl"])
    refs.add_argument("--packet", type=Path, default=ASSEMBLY / "reference-amendments/review-packet.jsonl")
    refs.add_argument("--audit", type=Path, default=EXPANDED / "qa/reference-amendment-audit.jsonl")
    refs.add_argument("--out", type=Path, default=ASSEMBLY / "final-references")
    refs.set_defaults(run=freeze_references)
    generated = commands.add_parser("novel", help="screen a GLM generation export against locked families and train-only seed provenance")
    generated.add_argument("--lock", type=Path, default=LOCKED)
    generated.add_argument("--seeds", type=Path, required=True)
    generated.add_argument("--seed-manifest", type=Path, help="defaults to seed-manifest.jsonl next to --seeds")
    generated.add_argument("--labels", type=Path, nargs="+", required=True)
    generated.add_argument("--job-id", required=True)
    generated.add_argument("--adjudications", type=Path)
    generated.add_argument("--out", type=Path, required=True)
    generated.set_defaults(run=novel)
    review = commands.add_parser("spot-check", help="sample accepted generated pairs for a separate source-text review")
    review.add_argument("--accepted", required=True, type=Path)
    review.add_argument("--job-id", required=True)
    review.add_argument("--count", type=int, default=24)
    review.add_argument("--salt", default="", help="use a distinct deterministic sample for a later review")
    review.add_argument("--exclude-reviewed", nargs="*", type=Path, default=[],
                        help="earlier case-ID packets to exclude from the sampling pool")
    review.add_argument("--out", required=True, type=Path)
    review.set_defaults(run=spot_check)
    residual = commands.add_parser("residual-freeze", help="replay both training-label reviews and remove confirmed residual errors")
    residual.add_argument("--first-pass", type=Path, required=True)
    residual.add_argument("--broad-accepted", type=Path, required=True)
    residual.add_argument("--qwen-accepted", type=Path, required=True)
    residual.add_argument("--initial-packet", type=Path, required=True, help="original 24 with sibling selection and ratings")
    residual.add_argument("--confirmed-status", type=Path, required=True, help="source-confirmed medication errors")
    residual.add_argument("--prefix-packet", type=Path, required=True, help="frozen prospective 40 with sibling selection")
    residual.add_argument("--prefix-assessments", type=Path, nargs=2, required=True)
    residual.add_argument("--selected-packet", type=Path, required=True, help="predeclared 24 Qwen survivors with sibling selection")
    residual.add_argument("--extra-assessments", type=Path, nargs="*", default=[], help="cover selected cases outside the prospective 40")
    residual.add_argument("--broad-package", type=Path, default=EXPANDED / "qa/semantic-gate/full")
    residual.add_argument("--qwen-package", type=Path, default=EXPANDED / "qa/semantic-gate/qwen-followup")
    residual.add_argument("--qwen-config", type=Path, default=EXPANDED / "qa/semantic-gate/qwen-medium.yaml")
    residual.add_argument("--out", type=Path, required=True)
    residual.set_defaults(run=residual_freeze)
    build = commands.add_parser("assemble", help="freeze original, public-mix, and optional public-plus-GLM uploads on one 585-note test set")
    build.add_argument("--lock", type=Path, default=LOCKED)
    build.add_argument("--train-accepted", type=Path, nargs="+", required=True)
    build.add_argument("--test-accepted", type=Path, nargs="+", required=True)
    build.add_argument("--novel-accepted", type=Path, nargs="+")
    build.add_argument("--expected-generation-receipt", type=Path, default=PRODUCTION_GENERATION,
                       help="defaults to the full revised 5k generation; other receipts are for private replays")
    build.add_argument("--public-limit", type=int)
    build.add_argument("--novel-limit", type=int)
    build.add_argument("--out", type=Path, default=ASSEMBLY / "final")
    build.set_defaults(run=assemble)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
