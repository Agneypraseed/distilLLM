"""Freeze source-only encounter inputs for cited prose using the local research snapshots.

Run ``python data_build.py smoke``, ``python data_build.py full`` and ``python data_build.py verify``.
The optional path arguments locate the historical artifacts and the native MITRE Synthea export.
"""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import closing
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DEFAULT_RUN = STUDY.parents[2] / ".trial-tools/study-run"
DEFAULT_OUT = STUDY.parents[2] / ".trial-tools/narrative-study/inputs"
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(STUDY.parent / "offline"))
from expanded_mix import NoteIndex
from narrative import request_for_note
from prepare import NoteIndex as FullPostingsIndex, note_key
import build_public_mix


SNAPSHOTS = {
    "expanded-public-mix/meddeid/train-candidates.jsonl": "d56d7579130c998ae32806e20b257686bf304def8783ac027ff3c4b7ff3f703b",
    "expanded-public-mix/synthetic-hospital/train.jsonl": "59592fc2fc0d5369eebda28b4da468114d95bdf9a0e7112b08475eb13bc8922b",
    "expanded-public-mix/assembly/public-candidates.jsonl": "7138b5e27a349c226cdbc2a57c7b689271fa6c1150a8f94d018a4e713849deb5",
    "expanded-public-mix/assembly/final/provenance/augmented-train.jsonl": "8ba07ceb76246ae4043c7759721fa0c106ebd09a1ae795674010aa349675197e",
    "expanded-public-mix/assembly/final/evaluation/combined/manifest.jsonl": "b6d8dafc8be82ee3491529da8fed0a3bcd6f5142500ad7b05b5367f987f98e59",
    "development/test.jsonl": "ac415319431827f9ad740d137f214787cbfbbb09999f1ce2624f928f4abfba3e",
    "expanded-public-mix/assembly/final/augmented/train.jsonl": "54b8a0e57285830b2f7dd1fd380fbb6fe31f32068c91dd28234a115ef2a4a56e",
    "expanded-public-mix/assembly/final/evaluation/combined/test.jsonl": "0f1481ea74ae07181a96e323dd353e552e659b6e9d1e78721cdb75487135a507",
}
MED = "expanded-public-mix/meddeid/train-candidates.jsonl"
HOSP = "expanded-public-mix/synthetic-hospital/train.jsonl"
PUBLIC = "expanded-public-mix/assembly/public-candidates.jsonl"
OLD = "expanded-public-mix/assembly/final"
UNSEEN = "no_prior_case_or_family_match"
FIELDS = ("case_id", "source_type", "source_group", "source_revision", "source_url", "license", "upstream_split")
SYNTHEA_RELEASE = {
    "synthea-train.jsonl": "2a300036405f9b9b6539e071e687b3a9b4a1198fdf39bca55db58481876d9dc0",
    "synthea-holdout.jsonl": "b968628fab55fb8d1cbdc19b5b90fa4dd51eb3a0c0111dbb04f5c3ea23af8b1a",
    "synthea-selection.json": "7f0af55c0a6a5afa268dec45ab7d13afcfaadbe023861591cb22d1c64dfa8bd1",
}
SOURCE_DESCRIPTIONS = {
    "aci_bench": "Microsoft ACI-Bench simulated encounter documentation; de-identified note field from the official training release.",
    "mts_dialog": "Microsoft MTS-Dialog artificial doctor-patient dialogues. Input is the dialogue field only. The published target section is used only to detect duplicated source material.",
    "simsum": "SimSUM simulated respiratory encounter notes; one rendering per underlying record, with synthetic patient profiles grouped across renderings.",
    "meddeid": "MedDeID English synthetic clinical documents, with native entity spans used for prior identifier removal. The publisher's separate de-identification benchmark was never opened.",
    "synthetic_hospital": "Synthetic Hospital v1.3 observed encounter text from the patient profile/benchmark release. Exact note-text agreement checked across official SQLite assets; encounter date and named provider headers removed upstream. No outcome labels or answers included.",
    "synthea_native": "MITRE Synthea v3.3.0 native encounter-text export from simulated US patients. Code is Apache-2.0 and MITRE permits research use of generated records. This is a simulation source, not a patient-record benchmark used to train a named foundation model.",
}
IDENTIFIER = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|https?://|(?<!\w)\d{7,}\b|\b\d{3}[- .]\d{2}[- .]\d{4}\b|"
    r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b|"
    r"\b(?:DOB|date of birth|MRN|patient ID|NHS number|SSN|phone|phone number|home address|"
    r"patient name|provider name)[\s:#=-]+(?!\[)[A-Za-z0-9][^\n]{2,}|"
    r"\b(?:name (?:is|was)|(?:my|your|her|his|patient.s) (?:full |first |last )?name|my phone|my address|I am Dr\.)\b", re.I
)
TITLED_NAME = re.compile(r"\b(?:Dr\.|Mr\.?|Mrs\.?|Miss|Ms\.?)\s+[A-Z][a-z'’-]+")
PERSON_INTRO = re.compile(r"\b(?:I am|I'm|I’m|[Cc]all me|[Aa]sk for|[Tt]his is|[Ss]igned by|[Pp]atient is)\s+"
                          r"[A-Z][a-z'’-]{1,30}\s+[A-Z][a-z'’-]{1,30}\b")
VOCATIVE = re.compile(r"(?:\b(?:Doctor|Patient)\s*:\s*|,\s*)([A-Z][a-z'’-]{2,30})\s*[,!]")
COMMON_REPLIES = set((
    "Absolutely Actually Alright Also Anyway Certainly Correct Doctor Exactly Finally Fine First Good Great "
    "Hello Hey Hmm Honestly Hopefully Listen Nice Nope Now Oh Okay Patient Please Really Right Second So "
    "Sometimes Sooner Sorry Sure Thanks Unfortunately Welcome Well Wow Yeah Yes"
).split())
NON_ENCOUNTER = re.compile(r"\b(?:answer key|correct answer|multiple[- ]choice|quiz question|randomized controlled trial|"
                           r"systematic literature review|select all that apply|ground truth|future truth)\b", re.I)
OUTSIDE_CARE = re.compile(r"\b(?:bioweapon\w*|bioterror\w*|weaponiz\w*|gain.of.function|viral vector engineering|"
                          r"recombinant pathogen|pathogen synthesis|DNA synthesis screening|reverse genetics|"
                          r"infectious clone|serial passag\w*|aerosol dissemination)\b", re.I)


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def order(label, value):
    return sha(f"narrative-v1/{label}/{value}")


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verified(run, name):
    path = run / name
    if sha(path.read_bytes()) != SNAPSHOTS[name]:
        raise ValueError(f"Changed source snapshot: {name}")
    return read_rows(path)


def encoded(rows):
    return b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode() for r in rows)


def write_locked(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace frozen {path}; use a new --out for a new version")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        partial = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            partial.unlink(missing_ok=True)
            raise
    try:
        # Windows rename and POSIX link both refuse to replace an existing destination.
        if os.name == "nt":
            os.rename(partial, path)
        else:
            os.link(partial, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"Concurrent freeze differs for {path}") from None
    finally:
        partial.unlink(missing_ok=True)


def message(note):
    return request_for_note(note)[0]["messages"][1]


def prior(run):
    previous = {}
    for label, filename in (("training", f"{OLD}/provenance/augmented-train.jsonl"),
                            ("evaluation", f"{OLD}/evaluation/combined/manifest.jsonl")):
        rows = verified(run, filename)
        previous[label] = ({r["note_sha256"] for r in rows}, {r["source_group"] for r in rows})
    dev = verified(run, "development/test.jsonl")
    previous["development"] = ({sha(next(m["content"] for m in r["messages"] if m["role"] == "user")) for r in dev}, set())
    return previous


def prepare(row, previous, reasons):
    if any(not isinstance(row.get(k), str) or not row[k] for k in (*FIELDS, "note")):
        raise ValueError("Source row missing input, provenance, split or stable family")
    note = row["note"]
    digest = sha(note)
    if row.get("note_sha256", digest) != digest:
        raise ValueError(f"Incorrect source hash for {row['case_id']}")
    reason = None
    if IDENTIFIER.search(note) or TITLED_NAME.search(note) or PERSON_INTRO.search(note):
        reason = "residual_identifier_cue"
    elif OUTSIDE_CARE.search(note) or NON_ENCOUNTER.search(note):
        reason = "outside_encounter_scope"
    elif not 22 <= len(note.split()) <= 525 or len(note) > 3900:
        reason = "length_outside_note_window"
    else:
        request, excerpts = request_for_note(note)
        numbered = request["messages"][1]["content"]
        spans = len(excerpts)
        if not 2 <= spans <= 45:
            reason = "excerpt_count"
    if reason:
        reasons[(row["source_type"], reason)] += 1
        return None
    exposure = UNSEEN
    for stage in ("evaluation", "development", "training"):
        notes, groups = previous[stage]
        if digest in notes or row["source_group"] in groups:
            exposure = "previous_" + stage + ("_note" if digest in notes else "_family")
            break
    result = {k: row[k] for k in FIELDS}
    for k in ("slice", "locale", "license_url", "source_note_sha256", "source_native_id"):
        if k in row:
            result[k] = row[k]
    result.update(note=note, note_sha256=digest, numbered_note_sha256=sha(numbered), excerpt_count=spans,
                  previous_exposure=exposure)
    return result


def balanced(rows, label, dimensions=("source_type", "slice")):
    """Round-robin source and document style, hash-ranked within each cell."""
    if not dimensions:
        yield from sorted(rows, key=lambda r: order(label, r["case_id"]))
        return
    groups = defaultdict(list)
    for r in rows:
        groups[str(r.get(dimensions[0], "unspecified"))].append(r)
    queues = deque(iter(balanced(groups[k], label, dimensions[1:])) for k in sorted(groups))
    while queues:
        q = queues.popleft()
        row = next(q, None)
        if row is not None:
            yield row
            queues.append(q)


def split_files(out, name, rows):
    manifest = [{**r, "split": "train" if name == "smoke" else name} for r in rows]
    inputs = [{"messages": [message(r["note"])]} for r in rows]
    if any(sha(native["messages"][0]["content"]) != r["numbered_note_sha256"] for r, native in zip(rows, inputs)):
        raise ValueError(f"Numbered prompt drifted in {name}")
    artifacts = {}
    for filename, values in (("manifest.jsonl", manifest), ("inputs.jsonl", inputs)):
        data = encoded(values)
        write_locked(out / name / filename, data)
        artifacts[filename] = sha(data)
    return {"rows": len(rows), "families": len({r["source_group"] for r in rows}),
            "sources": dict(sorted(Counter(r["source_type"] for r in rows).items())),
            "previous_exposure": dict(sorted(Counter(r["previous_exposure"] for r in rows).items())), "sha256": artifacts}


def smoke(run, out):
    previous, reasons = prior(run), Counter()
    pool = []
    for name in (MED, HOSP):
        for raw in verified(run, name):
            row = prepare(raw, previous, reasons)
            if row and not row["previous_exposure"].startswith(("previous_evaluation", "previous_development")):
                pool.append(row)
    index, families, chosen = NoteIndex(), set(), []
    for row in balanced(pool, "smoke"):
        if row["source_group"] in families or index.add(row["note"]):
            continue
        families.add(row["source_group"])
        chosen.append(row)
        if len(chosen) == 128:
            break
    if len(chosen) != 128:
        raise ValueError("Could not fill the family-disjoint 128-note pilot")
    summary = split_files(out, "smoke", chosen)
    write_locked(out / "smoke" / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    return chosen, summary


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_csv(path, digest):
    if sha(path.read_bytes()) != digest:
        raise ValueError(f"Changed publisher CSV: {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def mts_sources(run, reasons):
    base = run / "qwen-scaling/public-mix-source/mts"
    revision = build_public_mix.MTS_REVISION
    prefix = f"https://github.com/microsoft/clinical_visit_note_summarization_corpus/blob/{revision}/data/mts-dialog/"
    paths = (
        ("test1", "test", base / "MTS_Dataset_Final_200_TestSet_1.csv", "5a5d0ea5989a4c6bcd2b03a85c1114c7bf0bf06f8bbc1226a9478164740da083"),
        ("test2", "test", base / "MTS_Dataset_Final_200_TestSet_2.csv", "226644466ed3af82382b327a3e684aab70aa605b96cfd93b04f584f1826ab1a6"),
        ("valid", "development", run / "expanded-public-mix/assembly/MTS_Dataset_ValidationSet.csv", "227206520c4534381c0d7fba6d3f09319a9af5a6d9603a93c0341af1198e3958"),
        ("train", "train", base / "MTS_Dataset_TrainingSet.csv", "195e66419b0eb71aa8d0d963899c2b3ab333be948a0924a59c0f8f432cd9bd44"),
    )
    held_dialogues, held_sections = NoteIndex(), set()
    for split, role, path, digest in paths:
        for raw in source_csv(path, digest):
            original = raw["dialogue"]
            section_key = note_key(raw["section_text"])
            if role != "train":
                held_dialogues.add(original, force=True)
                if len(section_key.split()) >= 12:
                    held_sections.add(section_key)
            elif held_dialogues.match(original) or section_key in held_sections:
                reasons[("mts_dialog", "official_dialogue_or_detailed_section_overlap")] += 1
                continue
            try:
                note = build_public_mix.redact_note(original)
            except ValueError:
                note = None
            if (not note or re.search(r"\b(?:[Hh]ello|[Hh]i|[Dd]ear|[Gg]ood (?:morning|afternoon)),? +(?!(?:Doctor|Patient|How|Good|What|Thank|The)\b)[A-Z][a-z]{2,}", note)
                    or any(token not in COMMON_REPLIES for token in VOCATIVE.findall(note))):
                reasons[("mts_dialog", "redaction_or_possible_greeting_name")] += 1
                continue
            group = f"mts_dialog-{('val' if split == 'valid' else split)}-{raw['ID']}"
            yield role, {"case_id": "narr-dialogue-" + group, "source_group": group, "source_type": "mts_dialog",
                         "source_revision": revision, "source_url": prefix + path.name, "license": "CC-BY-4.0",
                         "license_url": build_public_mix.MTS_LICENSE, "upstream_split": split,
                         "source_note_sha256": sha(original), "slice": raw["section_header"], "note": note}


def hospital_public(run):
    mod = load_module(STUDY / "expanded-sources/build_synthetic_hospital.py")
    directory = run / "expanded-public-mix/synthetic-hospital/upstream"
    benchmark, profile = directory / "benchmark_v1.3.db", directory / "patient_profiles.db"
    if mod.file_hash(benchmark) != mod.BENCHMARK_SHA256 or mod.file_hash(profile) != mod.PROFILE_SHA256:
        raise ValueError("Changed Synthetic Hospital SQLite release")
    with closing(sqlite3.connect(mod.read_only_uri(benchmark), uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS profiles", (mod.read_only_uri(profile),))
        mod.validate_splits(db)
        for item in mod.encounters(db, "public"):
            yield mod.output_row(item, mod.cleaned_note(item), "public")


def aci_training(run):
    mod = load_module(STUDY / "public-source/build_cases.py")
    archive = run.parent / "study-source/aci-bench-293e454.zip"
    if sha(archive.read_bytes()) != "44483b17838ac6d12453e8cd366aacf205a46ce09aa3da8263f4ca0ff3ab37c3":
        raise ValueError("Changed Microsoft ACI release")
    with zipfile.ZipFile(archive) as z:
        metadata = {r["encounter_id"]: r for r in mod.read_csv(z, "train_metadata.csv")}
        for row in mod.read_csv(z, "train.csv"):
            group = "aci-bench-" + row["encounter_id"]
            yield {"case_id": group, "source_group": group, "source_type": "aci_bench", "source_revision": mod.REVISION,
                   "source_url": f"{mod.REPOSITORY}/blob/{mod.REVISION}/{mod.SOURCE_DIRECTORY}/train.csv",
                   "upstream_split": "train", "license": "CC-BY-4.0", "slice": "documented_encounter",
                   "note": mod.redact_note(row, metadata[row["encounter_id"]]), "source_note_sha256": sha(row["note"])}


def source_pool(run, incoming, previous, reasons, pilot_families):
    rows = []
    def add(raw, role):
        row = prepare(raw, previous, reasons)
        if row:
            rows.append((role, row))
    for name in (MED, HOSP, PUBLIC):
        for row in verified(run, name):
            if row["source_type"] == "mts_dialog":  # Use the actual encounter dialogue, not the legacy target section.
                continue
            role = "train"
            if row["source_type"] in {"meddeid", "simsum"} and row["source_group"] not in pilot_families:
                bucket = int(order("unsplit-reserve", row["source_group"])[:8], 16) % 100
                if bucket < 20:
                    role = "test" if bucket < 15 else "development"
            add(row, role)
    for role, row in mts_sources(run, reasons):
        add(row, role)
    for row in hospital_public(run):
        role = "development" if int(order("hospital-dev", row["source_group"])[:8], 16) % 4 == 0 else "test"
        add(row, role)
    for row in aci_training(run):
        add(row, "train")
    upstream_families = {}
    for path in incoming:
        if not path.name.endswith(("-train.jsonl", "-holdout.jsonl")):
            raise ValueError(f"Use explicit -train.jsonl / -holdout.jsonl incoming filenames: {path.name}")
        training = path.name.endswith("-train.jsonl")
        for row in read_rows(path):
            if "split_role" in row and row["split_role"] != ("training" if training else "holdout"):
                raise ValueError(f"Publisher partition tag conflicts with {path.name}")
            group = row["source_group"]
            if upstream_families.setdefault((row["source_type"], group), training) != training:
                raise ValueError(f"Publisher family occurs in both incoming partitions: {group}")
            role = "train" if training else ("development" if int(order("external-dev", group)[:8], 16) % 4 == 0 else "test")
            add(row, role)
    case_ids = {r["case_id"] for _, r in rows}
    if len(case_ids) != len(rows):
        raise ValueError("Duplicate candidate case_id; inputs must have distinct provenance")
    return rows


def old_indices(run):
    historic = NoteIndex()
    held = NoteIndex()
    for path in (f"{OLD}/evaluation/combined/test.jsonl", "development/test.jsonl", f"{OLD}/augmented/train.jsonl"):
        for row in verified(run, path):
            note = next(m["content"] for m in row["messages"] if m["role"] == "user")
            historic.add(note, force=True)
            if not path.endswith("/augmented/train.jsonl"):
                held.add(note, force=True)
    return historic, held


def full(args):
    run, out = args.run, args.out
    pilot, smoke_summary = smoke(run, out)
    previous, reasons = prior(run), Counter()
    families = {r["source_group"] for r in pilot}
    release = args.synthea_dir or run.parent / "narrative-study/sources/synthea/release-us33"
    for filename, expected in SYNTHEA_RELEASE.items():
        if sha((release / filename).read_bytes()) != expected:
            raise ValueError(f"Changed approved Synthea source: {filename}")
    sources = [release / "synthea-train.jsonl", release / "synthea-holdout.jsonl", *args.source]
    if len({p.name for p in sources}) != len(sources):
        raise ValueError("Incoming sources must have unique filenames")
    pool = source_pool(run, sources, previous, reasons, families)
    protected_families = {r["source_group"] for role, r in pool if role != "train"}
    if protected_families & families:
        raise ValueError("Pilot family also occurs in a reserved source partition")
    historical, old_held = old_indices(run)
    index = NoteIndex()
    for row in pilot:
        if old_held.match(row["note"]) or index.add(row["note"]):
            raise ValueError(f"Frozen pilot conflicts with protected data: {row['case_id']}")
    splits = {}
    for split, quota in (("test", args.test), ("development", args.development)):
        chosen = []
        for row in balanced([r for role, r in pool if role == split], split):
            why = None
            if row["previous_exposure"] != UNSEEN:
                why = "prior_case_or_family"
            elif row["source_group"] in families:
                why = "family_already_selected"
            elif historical.match(row["note"]):
                why = "near_or_exact_prior_note"
            elif index.add(row["note"]):
                why = "near_or_exact_narrative_note"
            if why:
                reasons[(row["source_type"], split + "_" + why)] += 1
                continue
            families.add(row["source_group"])
            chosen.append(row)
            if len(chosen) == quota:
                break
        if len(chosen) != quota:
            raise ValueError(f"Eligible {split} families support {len(chosen)} of {quota} requested notes")
        splits[split] = chosen
    for split, rows in splits.items():
        split_files(out, split, rows)  # Freeze source-only panels before teacher labeling or training selection.
    for role, row in pool:
        if role != "train":
            # Protect even the eligible upstream dev/test records that were not drawn for this benchmark.
            old_held.add(row["note"], force=True)
    training = list(pilot)
    reserve = []
    pilot_ids = {r["case_id"] for r in pilot}
    for row in balanced([r for role, r in pool if role == "train"], "training"):
        if row["case_id"] in pilot_ids:
            continue
        group = row["source_group"]
        if group in families or group in protected_families:
            reasons[(row["source_type"], "train_repeated_or_held_family")] += 1
            continue
        if row["previous_exposure"].startswith(("previous_evaluation", "previous_development")) or old_held.match(row["note"]):
            reasons[(row["source_type"], "train_protected_prior_or_official")] += 1
            continue
        if index.add(row["note"]):
            reasons[(row["source_type"], "train_exact_or_near_narrative")] += 1
            continue
        families.add(group)
        (training if len(training) < args.train else reserve).append(row)
    if len(training) != args.train:
        raise ValueError(f"Eligible train families support {len(training)} of {args.train} requested notes")
    splits.update(train=training, train_reserve=reserve)
    for name, rows in splits.items():
        if len({r["source_group"] for r in rows}) != len(rows):
            raise ValueError(f"A published {name} includes a repeated family")
    source_catalog = {}
    for kind in sorted({r["source_type"] for _, r in pool}):
        inputs = [(role, r) for role, r in pool if r["source_type"] == kind]
        source_catalog[kind] = {"description": SOURCE_DESCRIPTIONS.get(kind, "Additional licensed encounter-note source"),
                                "eligible_before_global_dedup": dict(sorted(Counter(role for role, _ in inputs).items())),
                                "upstream_splits": dict(sorted(Counter(r["upstream_split"] for _, r in inputs).items())),
                                "revisions": sorted({r["source_revision"] for _, r in inputs}),
                                "licenses": sorted({r["license"] for _, r in inputs}),
                                "source_urls": sorted({r["source_url"] for _, r in inputs})}
    batches = []
    for start in range(len(pilot), len(training), 384):
        block = training[start:start + 384]
        name = f"lines-{start + 1:04d}-{start + len(block):04d}.jsonl"
        data = encoded({"messages": [message(r["note"])]} for r in block)
        write_locked(out / "train/batches" / name, data)
        batches.append({"file": name, "rows": len(block), "first_train_line": start + 1, "sha256": sha(data)})
    summary = {"smoke": smoke_summary, "splits": {k: split_files(out, k, v) for k, v in splits.items()},
               "cross_split_case_family_overlap": 0, "training_starts_with_smoke": True,
               "near_duplicate_rule": "NFKC/casefold word trigrams, set Jaccard >=0.8, plus exact normalized text",
               "prior_exposure_scope": "Final structured augmented training, 585 associated frozen evaluation notes and 80 prior development notes; upstream model pretraining is unknown.",
               "heldout_policy": "One note per documented source family. Primary test and development reject exact/family exposure and near matches to all recorded prior notes. MTS official validation goes only to development; both MTS official test splits go only to test. Synthetic Hospital uses official public encounters for test/development; sealed heldout is untouched. Unsplit MedDeID and SimSUM use family hash partitions. ACI official evaluation cases were already in prior evaluations and are excluded.",
               "source_family_limitations": "MTS artificial dialogues expose a dialogue ID, not any original patient ID. Similar dialogues and detailed upstream note sections are checked across official partitions. Previously trained students can have seen other public releases independently.",
               "prompt_sha256": sha((HERE / "job_description.json").read_bytes()),
               "incoming_sha256": {p.name: sha(p.read_bytes()) for p in sources}, "source_catalog": source_catalog,
               "source_snapshots_sha256": SNAPSHOTS, "synthea_release_sha256": SYNTHEA_RELEASE,
               "training_after_smoke_batches": batches,
               "rejected": {source: {why: n for (s, why), n in sorted(reasons.items()) if s == source} for source in sorted({s for s, _ in reasons})}}
    write_locked(out / "dataset-manifest.json", (json.dumps(summary, indent=2) + "\n").encode())
    return {k: v for k, v in summary["splits"].items()}


def verify_freeze(run, out):
    """Rejoin every export to the actual app and independently test all held-out notes for overlap."""
    summary = json.loads((out / "dataset-manifest.json").read_bytes())
    if sha((HERE / "job_description.json").read_bytes()) != summary["prompt_sha256"]:
        raise ValueError("Narrative task descriptor differs from the frozen study")
    cases, groups, notes = set(), set(), set()
    held = FullPostingsIndex()  # Independent full postings, instead of the builder's prefix lookup.
    counts = Counter()
    for name in ("test", "development", "train", "train_reserve"):
        meta = summary["splits"][name]
        for file, expected in meta["sha256"].items():
            if sha((out / name / file).read_bytes()) != expected:
                raise ValueError(f"Changed frozen {name}/{file}")
        rows, native = (read_rows(out / name / file) for file in ("manifest.jsonl", "inputs.jsonl"))
        if not len(rows) == len(native) == meta["rows"] == meta["families"]:
            raise ValueError(f"Incorrect row count or family count in {name}")
        for row, prompt in zip(rows, native):
            case, group, note = row["case_id"], row["source_group"], row["note"]
            if case in cases or group in groups or row["note_sha256"] in notes:
                raise ValueError(f"Repeated case, family or raw note: {case}")
            cases.add(case)
            groups.add(group)
            notes.add(row["note_sha256"])
            request, spans = request_for_note(note)
            user = request["messages"][1]
            if (prompt != {"messages": [user]} or row["split"] != name or sha(note) != row["note_sha256"]
                    or sha(user["content"]) != row["numbered_note_sha256"] or len(spans) != row["excerpt_count"]):
                raise ValueError(f"Numbered raw-note binding failed: {case}")
            if build_public_mix.conflict(held, note):
                raise ValueError(f"Near or normalized exact match to evaluation/development: {case}")
            if name in ("test", "development"):
                if row["previous_exposure"] != UNSEEN:
                    raise ValueError(f"Historical family in new holdout: {case}")
                build_public_mix.add_reference(held, note)
            counts[name] += 1
    for path in (f"{OLD}/augmented/train.jsonl", f"{OLD}/evaluation/combined/test.jsonl", "development/test.jsonl"):
        for row in verified(run, path):
            source = next(m["content"] for m in row["messages"] if m["role"] == "user")
            if build_public_mix.conflict(held, source):
                raise ValueError(f"Historical {path} overlaps a new held-out note")
            counts["historical_notes_checked"] += 1
    train = (out / "train/inputs.jsonl").read_bytes()
    smoke_bytes = (out / "smoke/inputs.jsonl").read_bytes()
    pieces = [smoke_bytes]
    for part in summary["training_after_smoke_batches"]:
        block = (out / "train/batches" / part["file"]).read_bytes()
        if sha(block) != part["sha256"] or len(block.splitlines()) != part["rows"]:
            raise ValueError(f"Changed post-pilot input shard: {part['file']}")
        pieces.append(block)
    if b"".join(pieces) != train or sha(smoke_bytes) != summary["smoke"]["sha256"]["inputs.jsonl"]:
        raise ValueError("Smoke and production shards do not reconstruct the exact training input")
    result = {"all_checks_passed": True, "rows": dict(counts), "distinct_cases": len(cases), "distinct_source_families": len(groups),
              "all_app_prompts_and_note_hashes_reproduced": True, "native_train_reconstructed_from_smoke_and_shards": True,
              "heldout_normalized_exact_or_trigram_jaccard_0_8_matches": 0,
              "dataset_manifest_sha256": sha((out / "dataset-manifest.json").read_bytes())}
    write_locked(out / "verification.json", (json.dumps(result, indent=2) + "\n").encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full", "verify"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--source", type=Path, action="append", default=[], help="Approved additional input JSONL with -train/-holdout filename")
    parser.add_argument("--synthea-dir", type=Path, help="Location of the pinned MITRE Synthea v3.3.0 local export")
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--development", type=int, default=60)
    args = parser.parse_args()
    if args.train < 128 or min(args.test, args.development) < 1:
        parser.error("At least 128 training notes and positive held-out sizes are required")
    if args.mode == "smoke":
        result = smoke(args.run, args.out)[1]
    elif args.mode == "verify":
        result = verify_freeze(args.run, args.out)
    else:
        result = full(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
