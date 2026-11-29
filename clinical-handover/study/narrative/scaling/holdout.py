"""Freeze a new four-source test panel and the source-only audit for nested scale runs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
NARRATIVE = HERE.parent
sys.path[:0] = [str(NARRATIVE), str(NARRATIVE / "sources"), str(NARRATIVE / "evaluation")]
import blind
import cloud_inputs
import data_build as data
import evaluate
import prepare_synthea as synthea


FROZEN_COHORT = "bb24ab463db5024d79bd9e8a1babd6c4a44ce08984ea53df40af45f7d75e8d4b"
AMIE_PANEL = "eec3f332529af8b9e71b32266f25663822e3a8a93e59661031522ce83fde94c0"
PREVIOUS_FRESH_CASES = "73490442191eb96f1747f696261645e8e0a39923a62af1054a98c174c7b3dbc7"
SOURCES = ("meddeid", "mts_dialog", "synthea_native", "synthetic_hospital")
REVIEWER = "moonshotai.kimi-k3.1-pro"
ATTRIBUTION = (
    "Scaling evaluation source credits. Microsoft MTS-Dialog, Asma Ben Abacha et al., CC BY 4.0, "
    "https://github.com/microsoft/MTS-Dialog. stighellemans, MedDeID English Synthetic Corpus, CC BY 4.0, "
    "https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus. For both: "
    "https://creativecommons.org/licenses/by/4.0/. Synthetic Hospital project, v1.3 author data-release terms, "
    "https://github.com/sparkcpark/synthetic_hospital/releases/tag/v1.3. MITRE Synthea v3.3.0, Apache-2.0 "
    "software and publicly usable simulated data, https://synthetichealth.github.io/synthea/. Changes: selected "
    "patient- or encounter-family-disjoint English histories; de-identified and numbered the supplied text. "
    "For simulation exports, selected encounter and continuing-care fields. No published case answers included."
)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows_checked(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Changed source anchor {path}")
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            yield json.loads(line)


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def anchors(run, history):
    earlier = data.STUDY / "scale-holdout/public-cases.jsonl"
    amis = run / "sources/frontier-external/panel/manifest.jsonl"
    native = run / "inputs/dataset-manifest.json"
    if file_hash(native) != FROZEN_COHORT:
        raise ValueError("Unknown original narrative dataset")
    snap = json.loads(native.read_bytes())
    for split, metadata in snap["splits"].items():
        for row in rows_checked(run / "inputs" / split / "manifest.jsonl", metadata["sha256"]["manifest.jsonl"]):
            yield split, row["note"], row["case_id"], row["source_group"]
    for label, path, sha in (("archived_holdout_and_unused_reserves", earlier, PREVIOUS_FRESH_CASES), ("amie_external", amis, AMIE_PANEL)):
        for row in rows_checked(path, sha):
            yield label, row["note"], row["case_id"], row["source_group"]
    for name in (f"{data.OLD}/augmented/train.jsonl", f"{data.OLD}/evaluation/combined/test.jsonl", "development/test.jsonl"):
        for row in rows_checked(history / name, data.SNAPSHOTS[name]):
            note = next(m["content"] for m in row["messages"] if m["role"] == "user")
            yield "historical", note, None, None


def mts_sections(history):
    """The same detailed clinical target can underlie differently phrased dialogues."""
    directory = history / "qwen-scaling/public-mix-source/mts"
    sources = [(p.name, p) for p in sorted(directory.glob("MTS_Dataset*.csv"))]
    validation = history / "expanded-public-mix/assembly/MTS_Dataset_ValidationSet.csv"
    sources.append((validation.name, validation))
    result = {}
    for filename, path in sources:
        split = {"MTS_Dataset_Final_200_TestSet_1.csv": "test1", "MTS_Dataset_Final_200_TestSet_2.csv": "test2",
                 "MTS_Dataset_ValidationSet.csv": "val", "MTS_Dataset_TrainingSet.csv": "train"}[filename]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                text = data.note_key(row["section_text"])
                if len(text.split()) >= 12:
                    result[f"mts_dialog-{split}-{row['ID']}"] = text
    return result


def candidates(history, native, reasons):
    for row in data.verified(history, data.MED):
        if int(data.order("unsplit-reserve", row["source_group"])[:8], 16) % 100 < 15:
            yield row
    for role, row in data.mts_sources(history, reasons):
        if role == "test":
            yield row
    yield from data.hospital_public(history)
    for row, template, _ in native:
        yield {**row, "upstream_split": "dedicated_scaling_evaluation_simulation", "template_sha256": template}


def build(run, history, out):
    previous = data.prior(history)
    blockers = data.NoteIndex()
    groups = set().union(*(s for _, s in previous.values()))
    ids, counts = set(), Counter()
    for category, note, case, group in anchors(run, history):
        blockers.add(note, force=True)
        if case:
            ids.add(case)
            groups.add(group)
        counts[category] += 1
    source_dir = out / "massachusetts-native/text_encounters"
    if not source_dir.is_dir():
        raise ValueError("Missing dedicated Synthea cohort; see the documented seed and exporter command")
    native, exclusions, families, source_hash = synthea.candidates(source_dir)
    if families != 85 or source_hash != "f8f3d33a73bf75e195b33c3bf31f70545f853c405562414376e04666d983feaa":
        raise ValueError("Expected the dedicated population of 85 simulated patients")
    reasons, pool = Counter(), defaultdict(list)
    for raw in candidates(history, native, reasons):
        if raw["case_id"] in ids or raw["source_group"] in groups:
            reasons[(raw["source_type"], "known_case_or_family")] += 1
            continue
        row = data.prepare(raw, previous, reasons)
        if row is not None:
            if raw.get("template_sha256"):
                row["template_sha256"] = raw["template_sha256"]
            if row["previous_exposure"] == data.UNSEEN:
                pool[row["source_type"]].append(row)
    sections = mts_sections(history)
    protected_sections = {section for group, section in sections.items() if group in groups}
    chosen, templates = [], set()
    for source in SOURCES:
        selected = 0
        for row in data.balanced(pool[source], "scaling-v1-100", dimensions=("slice",)):
            group, note = row["source_group"], row["note"]
            section = sections.get(group)
            template = row.get("template_sha256")
            if group in groups or (template and template in templates):
                continue
            if section and (section in protected_sections or blockers.match(section)):
                reasons[(source, "detailed_published_section_overlap")] += 1
                continue
            if blockers.add(note):
                reasons[(source, "normalized_exact_or_near_source_overlap")] += 1
                continue
            groups.add(group)
            if section:
                protected_sections.add(section)
            if template:
                templates.add(template)
            chosen.append({**row, "split": "test", "study_role": "fresh_nested_scaling"})
            selected += 1
            if selected == 25:
                break
        if selected != 25:
            raise ValueError(f"{source}: only {selected} eligible independent families; reopen before freezing")
    chosen = list(data.balanced(chosen, "scaling-v1-order"))
    # Independent full postings check across every original source, including protected archived reserves.
    held = data.FullPostingsIndex()
    for row in chosen:
        if data.build_public_mix.add_reference(held, row["note"]):
            raise ValueError("Selected cases contain repeated or near-identical sources")
    for category, note, _, _ in anchors(run, history):
        if data.build_public_mix.conflict(held, note):
            raise ValueError(f"Independent scan found a near duplicate in {category}")
    fields = ("case_id", "source_type", "source_group", "note_sha256", "note")
    subset = data.encoded([{k: row[k] for k in fields} for row in chosen])
    manifest = data.encoded(chosen)
    prompts = data.encoded([{"messages": [data.message(row["note"])]} for row in chosen])
    for name, blob in (("exclusions.jsonl", subset), ("manifest.jsonl", manifest), ("inputs.jsonl", prompts)):
        data.write_locked(out / name, blob)
    report = {"cases": len(chosen), "families": len({r["source_group"] for r in chosen}),
              "sources": dict(sorted(Counter(r["source_type"] for r in chosen).items())),
              "candidate_rows_before_text_dedup": {s: len(pool[s]) for s in SOURCES}, "compared_rows": dict(counts),
              "prior_or_cross_panel_normalized_exact_or_trigram_jaccard_ge_0_8": 0,
              "frozen_primary_manifest_sha256": FROZEN_COHORT, "frozen_external_amie_sha256": AMIE_PANEL,
              "manifest_sha256": data.sha(manifest), "inputs_sha256": data.sha(prompts), "exclusions_sha256": data.sha(subset),
              "synthea": {"generator_sha256": synthea.ARTIFACT_SHA256, "patient_seed": 74191637, "clinician_seed": 38172461,
                          "region": "Massachusetts", "raw_patient_families": families, "native_files": len(native) + sum(exclusions.values()),
                          "native_file_set_sha256": source_hash}, "eligible_slices": {s: dict(sorted(Counter(r["slice"] for r in chosen if r["source_type"] == s).items())) for s in SOURCES}}
    data.write_locked(out / "source-lock.json", json_bytes(report))
    return report


def bundles(run, out):
    manifest, inputs = out / "manifest.jsonl", out / "inputs.jsonl"
    proof = json.loads((out / "source-lock.json").read_bytes())
    if (file_hash(manifest), file_hash(inputs), file_hash(out / "exclusions.jsonl")) != (proof["manifest_sha256"], proof["inputs_sha256"], proof["exclusions_sha256"]):
        raise ValueError("Scale panel differs from its source lock")
    evaluate.verify_inputs(evaluate.load_cases(manifest, "test"), inputs)
    with TemporaryDirectory(dir=out) as temporary:
        stage = Path(temporary)
        teacher = stage / "bundles/scale-fresh-references"
        teacher.mkdir(parents=True)
        cloud_inputs.write_bundle(argparse.Namespace(traces=None, teacher_inputs=inputs, train=None, test=None, student="Qwen3.5-4B", split="test"), teacher)
        fixed = argparse.Namespace(train=run / "inputs/train/manifest.jsonl", development=run / "inputs/development/manifest.jsonl", test=manifest,
                                   inputs=inputs, out=stage / "blind-lock", audit_count=60, quota=[s + "=15" for s in SOURCES])
        evaluate.freeze(fixed)
        blind.pack_inventory(argparse.Namespace(lock=fixed.out / "lock.json", manifest=manifest, inputs=inputs, out=stage / "source-inventory", reviewer=REVIEWER))
        for dataset in (teacher, stage / "source-inventory/dataset"):
            path = dataset / "job_description.json"
            desc = json.loads(path.read_bytes())
            key = "synthetic_data_generation_instructions"
            desc[key] = (desc[key] + "\n\n" if key in desc else "") + ATTRIBUTION
            path.write_bytes(json_bytes(desc))
        for file in sorted(stage.rglob("*")):
            if file.is_file():
                data.write_locked(out / file.relative_to(stage), file.read_bytes())
    return {"high_reference_inputs": 100, "source_inventory_cases": 60,
            "blind_lock_sha256": file_hash(out / "blind-lock/lock.json"), "teacher_test_sha256": file_hash(out / "bundles/scale-fresh-references/test.jsonl"),
            "inventory_test_sha256": file_hash(out / "source-inventory/dataset/test.jsonl")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "bundles"))
    parser.add_argument("--run", type=Path, default=data.DEFAULT_OUT.parent)
    parser.add_argument("--history", type=Path, default=data.DEFAULT_RUN)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.run / "scaling/holdout"
    summary = build(args.run, args.history, out) if args.stage == "build" else bundles(args.run, out)
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
