"""Build the additional source bank for the nested narrative scaling study."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import sys

from reserve import batch, document, frozen, write_summary

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_build import (
    HOSP, MED, OLD, PUBLIC, NoteIndex, aci_training, balanced, build_public_mix, encoded, mts_sources, order, prepare,
    prior, read_rows, sha, verified, write_locked,
)
from expanded_mix import add_publisher_reserve
from sources import prepare_synthea


COHORTS = {
    "4367311": ("Pennsylvania", 8763311),
    "4367321": ("Ohio", 8763321),
    "4367359": ("North Carolina", 8763359),
}
FAMILY_CAP = 3
TEMPLATE_CAP = 3
PREVIEW_METHODS = ("hospital-visit", "fresh-synthea")
PREVIEW_SEED = "4367311"
PREVIEW_RAW_COUNT = 4096
ADDITIONAL_SIMSUM_CAP = 800


def extract(native, seed, out, *, preview=False):
    if not ((native / "export-complete.txt").is_file() or seed == "2711617"):
        raise ValueError(f"Native Synthea generation is incomplete for seed {seed}")
    files = native / "text_encounters"
    selected = None
    if preview:
        if seed != PREVIEW_SEED:
            raise ValueError("The Synthea preview uses the predetermined Pennsylvania seed")
        selected = sorted(files.glob("*.txt"), key=lambda path: sha("narrative-scaling-preview-v1/" + path.name))[
            :PREVIEW_RAW_COUNT
        ]
        if len(selected) != PREVIEW_RAW_COUNT:
            raise ValueError("The native preview file set is incomplete")
    rows, exclusions, families, raw_digest = prepare_synthea.candidates(files, paths=selected)
    if not preview and seed != "2711617" and families != 1200:
        raise ValueError(f"Unexpected synthetic patient count for seed {seed}: {families}")
    entries = []
    for row, template, score in rows:
        if seed == "2711617" and row["split_role"] != "training":
            continue
        entries.append({**row, "synthea_seed": seed, "template_sha256": template, "native_finding_rank": list(score)})
    if not entries:
        raise ValueError(f"No eligible native Synthea notes for {seed}")
    notes = out / "source.jsonl"
    write_locked(notes, encoded(entries))
    manifest = {"seed": seed, "state": "Massachusetts" if seed == "2711617" else COHORTS[seed][0],
                "generator_sha256": prepare_synthea.ARTIFACT_SHA256, "revision": prepare_synthea.REVISION,
                "raw_set_sha256": raw_digest, "raw_files": len(rows) + sum(exclusions.values()),
                "raw_patient_families": families, "source_rows": len(entries),
                "source_families": len({row["source_group"] for row in entries}),
                "source_sha256": sha(notes.read_bytes()), "native_exclusions": dict(sorted(exclusions.items()))}
    if selected is not None:
        manifest["scope"] = "hash-ranked preview"
        manifest["preview_paths_sha256"] = sha("\n".join(path.name for path in selected))
    write_summary(out / "source-manifest.json", manifest)
    return manifest


def read_synthea(directory, seed, *, preview=False):
    record = document(directory / "source-manifest.json")
    source = directory / "source.jsonl"
    if (record["seed"] != seed or record["revision"] != prepare_synthea.REVISION
            or record["generator_sha256"] != prepare_synthea.ARTIFACT_SHA256
            or record["source_sha256"] != sha(source.read_bytes())):
        raise ValueError(f"Invalid Synthea snapshot for {seed}")
    if preview and (record["scope"] != "hash-ranked preview" or record["raw_files"] != PREVIEW_RAW_COUNT):
        raise ValueError("Invalid early Synthea preview snapshot")
    rows = read_rows(source)
    if len(rows) != record["source_rows"] or any(row["synthea_seed"] != seed for row in rows):
        raise ValueError(f"Changed Synthea snapshot count or seed assignment for {seed}")
    return rows, record


def protect(study, historical, split, holdout_path, expected_sha):
    index = NoteIndex()
    groups, ids, fingerprints = set(), set(), {}

    def add(records):
        for row in records:
            note = row.get("note")
            if note is None:
                note = next(item["content"] for item in row["messages"] if item["role"] == "user")
            if sha(note) != row.get("note_sha256", sha(note)):
                raise ValueError("Held-out note hash differs")
            index.add(note, force=True)
            if "source_group" in row:
                groups.add(row["source_group"])
            if "case_id" in row:
                ids.add(row["case_id"])

    old_manifest = verified(historical, f"{OLD}/evaluation/combined/manifest.jsonl")
    old_eval = verified(historical, f"{OLD}/evaluation/combined/test.jsonl")
    for source, payload in zip(old_manifest, old_eval, strict=True):
        add([{**source, **payload}])
    add(verified(historical, "development/test.jsonl"))
    for label in ("development", "test"):
        add(split[label])
    amie = study / "sources" / "frontier-external" / "panel" / "manifest.jsonl"
    fingerprints["amie"] = sha(amie.read_bytes())
    amie_rows = read_rows(amie)
    if len(amie_rows) != 20:
        raise ValueError("Expected the locked 20-case external AMIE panel")
    add(amie_rows)
    fresh_digest = sha(holdout_path.read_bytes())
    if fresh_digest != expected_sha:
        raise ValueError("The fresh holdout does not match its agreed digest")
    fresh = read_rows(holdout_path)
    if (len(fresh) != 100 or len({row["source_group"] for row in fresh}) != 100
            or len({row["case_id"] for row in fresh}) != 100):
        raise ValueError("Expected 100 independent scaling holdout cases")
    fingerprints["fresh_holdout"] = fresh_digest
    fixed = NoteIndex()
    fixed_ids = set()
    nonheld = split["train"] + split["train_reserve"]
    for row in nonheld:
        fixed_ids.add(row["case_id"])
        fixed.add(row["note"], force=True)
    fixed_group = {row["source_group"] for row in nonheld}
    if any(row["source_group"] in fixed_group or row["case_id"] in fixed_ids or fixed.match(row["note"]) for row in fresh):
        raise ValueError("Fresh holdout collides with previously frozen training or reserve")
    add(fresh)
    publisher = add_publisher_reserve(index)
    return index, groups, ids, fixed, fixed_ids, fingerprints, publisher


def cached_training(historical, previous, reasons):
    for path, origin in ((MED, "cached-meddeid"), (HOSP, "hospital-visit"), (PUBLIC, "cached-simsum")):
        for raw in verified(historical, path):
            if path == PUBLIC and raw["source_type"] != "simsum":
                continue
            if raw["source_type"] in {"meddeid", "simsum"} and int(order("unsplit-reserve", raw["source_group"])[:8], 16) % 100 < 20:
                reasons[(raw["source_type"], "reserved_hash_partition")] += 1
                continue
            if path == HOSP and raw["upstream_split"] != "train":
                raise ValueError("Synthetic Hospital expansion must use its official training split")
            row = prepare(raw, previous, reasons)
            if row:
                yield row, origin, None
    for level, raws, origins in (
        ("train", mts_sources(historical, reasons), "cached-dialogue"),
        ("train", (("train", row) for row in aci_training(historical)), "cached-aci"),
    ):
        for role, raw in raws:
            if role == level:
                row = prepare(raw, previous, reasons)
                if row:
                    yield row, origins, None


def extra_simsum(historical, previous, reasons):
    publisher = build_public_mix
    raw, _ = publisher.read_simsum()
    reserved, _ = publisher.simsum_reserved(raw)
    held_groups = {row["source_group"] for row in reserved}
    known = {row["source_id"] for row in verified(historical, PUBLIC) if row["source_type"] == "simsum"}
    upstream_exclusions = Counter()
    for item in raw:
        family = publisher.simsum_profile(item)
        if item[""] in known or family in held_groups or int(order("unsplit-reserve", family)[:8], 16) % 100 < 20:
            continue
        preference = ("compact", "full") if int(sha(item[""])[:2], 16) % 2 else ("full", "compact")
        for style in preference:
            candidate = publisher.simsum_case(item, style, upstream_exclusions)
            if candidate:
                row = prepare(candidate, previous, reasons)
                if row:
                    yield row, "expanded-simsum", None
                    break
    for reason, count in upstream_exclusions.items():
        reasons[("simsum", "publisher_" + reason)] += count


def stream_for(pool, method):
    subset = [(row, more, template) for row, more, template in pool if more == method]
    decorated = {row["case_id"]: (row, name, template) for row, name, template in subset}
    if len(decorated) != len(subset):
        raise ValueError(f"Repeated source identifiers in {method}")
    axes = ("synthea_seed", "slice") if method == "fresh-synthea" else ("source_type", "slice")
    return iter(decorated[row["case_id"]] for row in balanced([row for row, _, _ in subset], "scale/" + method, axes))


class Selection:
    def __init__(self, protected, reasons, families, templates):
        self.held, self.held_groups, self.held_ids, self.notes, self.case_ids, _, _ = protected
        self.reasons = reasons
        self.families = families
        self.templates = templates
        self.methods = Counter()

    def take(self, supply, count):
        result = []
        for row, source, template in supply:
            kind = row["source_type"]
            group = row["source_group"]
            if group in self.held_groups or row["case_id"] in self.held_ids or row["previous_exposure"].startswith(
                ("previous_development", "previous_evaluation")
            ):
                why = "protected_family_or_case"
            elif source == "expanded-simsum" and self.methods[source] >= ADDITIONAL_SIMSUM_CAP:
                why = "expanded_simsum_source_cap"
            elif row["case_id"] in self.case_ids:
                why = "already_frozen_case"
            elif self.families[group] >= FAMILY_CAP:
                why = "family_cap"
            elif template and self.templates[template] >= TEMPLATE_CAP:
                why = "synthea_template_cap"
            elif self.held.match(row["note"]):
                why = "protected_note_exact_or_near"
            else:
                why = self.notes.add(row["note"])
            if why:
                self.reasons[(kind, why)] += 1
                continue
            self.case_ids.add(row["case_id"])
            self.families[group] += 1
            self.methods[source] += 1
            if template:
                self.templates[template] += 1
            result.append(dict(row, split="train", scale_source_method=source))
            if len(result) == count:
                break
        return result


def round_robin(iterators):
    todo = deque(iterators)
    while todo:
        iterator = todo.popleft()
        item = next(iterator, None)
        if item is not None:
            yield item
            todo.append(iterator)


def pack(out, rows, prefix, size):
    allocated, batches = [], []
    for start in range(0, len(rows), size):
        name = f"scale-label-{prefix}-{1 + start // size:02d}"
        group = [dict(row, scale_label_batch=name, scale_label_state="new_source_job")
                 for row in rows[start:start + size]]
        batches.append(batch(out, name, group))
        allocated.extend(group)
    return allocated, batches


def assemble(args):
    study, out = args.study, args.out
    if args.minimum > args.target:
        raise ValueError("The expansion minimum cannot exceed its target")
    scaling = study / "scaling"
    lock, split = frozen(study)
    reserve_summary = document(scaling / "reserve-summary.json")
    reserve_file = scaling / "reserve-order.jsonl"
    if reserve_summary["order_sha256"] != sha(reserve_file.read_bytes()):
        raise ValueError("Previously frozen reserve order changed")
    reserve_rows = read_rows(reserve_file)
    if len(reserve_rows) != 4024 or [row["scale_label_state"] for row in reserve_rows[:53]] != ["approved_carried"] * 53:
        raise ValueError("Unexpected carried label or reserve counts")
    protected = protect(study, args.historical, split, args.holdout, args.holdout_sha256)
    held, held_groups, held_ids, _, _, fingerprints, publisher = protected
    if any(row["source_group"] in held_groups or row["case_id"] in held_ids or held.match(row["note"]) for row in reserve_rows):
        raise ValueError("A protected case or near match conflicts with the predeclared reserve")
    previous, reasons = prior(args.historical), Counter()
    pool = list(cached_training(args.historical, previous, reasons))
    seed_records = []
    preview_pool = list(pool)
    preview_snapshot = None
    if not args.hospital_only:
        preview_raws, preview_snapshot = read_synthea(
            scaling / "sources" / f"synthea-{PREVIEW_SEED}-preview-{PREVIEW_RAW_COUNT}", PREVIEW_SEED, preview=True,
        )
        preview_pool.extend(prepared_synthea(preview_raws, PREVIEW_SEED, previous, Counter()))
        if not (args.preview or args.simsum_preview) and PREVIEW_SEED not in args.seed:
            raise ValueError("The full bank needs the source seed used in its preview")
    family_seen = Counter(row["source_group"] for row in split["train"] + split["train_reserve"])
    selection = Selection(protected, reasons, family_seen, Counter())
    preview, preview_batches = {}, {}
    preview_methods = PREVIEW_METHODS[:1] if args.hospital_only else PREVIEW_METHODS
    for method in preview_methods:
        group = selection.take(stream_for(preview_pool, method), 128)
        if len(group) != 128:
            raise ValueError(f"Only {len(group)} eligible notes for the {method} preview")
        preview[method], batches = pack(out, group, f"preview-{method}", 128)
        preview_batches[method], = batches
    previews = list(round_robin(iter(preview[method]) for method in preview_methods))
    preview_prefix = "hospital-preview" if args.hospital_only else "preview"
    write_locked(out / f"{preview_prefix}-manifest.jsonl", encoded(previews))
    if args.hospital_only or (args.preview and not args.simsum_preview):
        summary = {"protected_input_sha256": fingerprints, "previews": preview_batches}
        if preview_snapshot is not None:
            summary["synthea_preview_snapshot"] = preview_snapshot
        write_summary(out / f"{preview_prefix}-summary.json", summary)
        return summary
    additional_simsum = list(extra_simsum(args.historical, previous, reasons))
    simsum_pool = pool + additional_simsum
    simsum_streams = (stream_for(simsum_pool, method) for method in ("expanded-simsum", "cached-simsum"))
    simsum = selection.take(round_robin(simsum_streams), 128)
    if len(simsum) != 128:
        raise ValueError(f"Only {len(simsum)} eligible notes for the SimSUM preview")
    preview["simsum"], simsum_batches = pack(out, simsum, "preview-simsum", 128)
    preview_batches["simsum"], = simsum_batches
    simsum_summary = {"protected_input_sha256": fingerprints, "preview": preview_batches["simsum"],
                      "methods": dict(sorted(Counter(row["scale_source_method"] for row in simsum).items()))}
    write_locked(out / "simsum-preview-manifest.jsonl", encoded(preview["simsum"]))
    write_summary(out / "simsum-preview-summary.json", simsum_summary)
    if args.simsum_preview:
        return simsum_summary
    previews = list(round_robin(iter(preview[method]) for method in (*PREVIEW_METHODS, "simsum")))
    for seed in args.seed:
        raws, origin = read_synthea(scaling / "sources" / f"synthea-{seed}", seed)
        seed_records.append(origin)
        if seed == PREVIEW_SEED:
            full = {row["case_id"]: row for row in raws}
            if any(row != full.get(row["case_id"]) for row in preview_raws):
                raise ValueError("Some Synthea preview records differ from the full native cohort")
        pool.extend(prepared_synthea(raws, seed, previous, reasons))
    pool.extend(additional_simsum)
    methods = sorted({method for _, method, _ in pool})

    remaining = args.target - len(reserve_rows) - len(previews)
    if remaining < 1:
        raise ValueError("The expansion target must include reserve and additional sources")
    extra = selection.take(round_robin(stream_for(pool, method) for method in methods), remaining)
    measured = len(extra) + len(previews) + len(reserve_rows)
    if measured < args.minimum:
        raise ValueError(f"Eligible expansion supports {measured} notes, short of {args.minimum}: "
                         f"{dict(Counter(row['scale_source_method'] for row in previews + extra))}")
    extras, batches = pack(out, extra, "added", 128)
    # Keep the carried 53 and the in-flight 384 first. Then blend new source
    # styles with the unsubmitted reserve, preserving relative order in each.
    order_rows = reserve_rows[:437] + list(round_robin(
        (iter(reserve_rows[437:]), iter(previews + extras))
    ))
    write_locked(out / "expansion-order.jsonl", encoded(order_rows))
    family_counts = Counter(row["source_group"] for row in order_rows)
    summary = {
        "study_candidate_rows": len(order_rows), "requested_candidates": args.target, "minimum_candidates": args.minimum,
        "baseline_3k_sha256": reserve_summary["3k_train_sha256"],
        "narrative_input_lock_sha256": sha((study / "inputs" / "dataset-manifest.json").read_bytes()),
        "native_task_sha256": lock["prompt_sha256"], "independently_approved_carried": 53,
        "reserve_order_sha256": reserve_summary["order_sha256"],
        "expansion_order_sha256": sha((out / "expansion-order.jsonl").read_bytes()),
        "protected_input_sha256": fingerprints, "publisher_holdouts": publisher,
        "deduplication": "normalized exact and set Jaccard >= 0.80 on word trigrams",
        "family_cap_across_original_inputs_and_expansion": FAMILY_CAP,
        "maximum_selected_encounters_from_one_expansion_family": max(family_counts.values()),
        "expansion_families": len(family_counts), "synthea_template_cap": TEMPLATE_CAP,
        "additional_full_release_simsum_cap": ADDITIONAL_SIMSUM_CAP,
        "source_seed_snapshots": seed_records,
        "synthea_preview_snapshot": preview_snapshot,
        "source_totals": dict(sorted(Counter(row["source_type"] for row in order_rows).items())),
        "new_sources": dict(sorted(Counter(row["scale_source_method"] for row in previews + extras).items())),
        "previous_exposure": dict(sorted(Counter(row["previous_exposure"] for row in order_rows).items())),
        "rejected": {key: {reason: count for (source, reason), count in sorted(reasons.items()) if source == key}
                     for key in sorted({source for source, _ in reasons})},
        "preview_batches": preview_batches,
        "added_batches": batches,
    }
    write_summary(out / "bank-summary.json", summary)
    return {k: summary[k] for k in ("study_candidate_rows", "source_totals", "expansion_families", "new_sources",
                                    "expansion_order_sha256", "previous_exposure")}


def prepared_synthea(raws, seed, previous, reasons):
    method = "older-synthea" if seed == "2711617" else "fresh-synthea"
    for raw in raws:
        row = prepare(raw, previous, reasons)
        if row:
            yield dict(row, synthea_seed=seed), method, raw["template_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    extract_parser = actions.add_parser("extract")
    extract_parser.add_argument("--native", type=Path, required=True)
    extract_parser.add_argument("--seed", choices=["2711617", *COHORTS], required=True)
    extract_parser.add_argument("--out", type=Path, required=True)
    extract_parser.add_argument("--preview-sample", action="store_true", help="Parse the fixed hash-ranked native preview file set")
    assemble_parser = actions.add_parser("assemble")
    for name in ("study", "historical", "out", "holdout"):
        assemble_parser.add_argument("--" + name, type=Path, required=True)
    assemble_parser.add_argument("--holdout-sha256", required=True)
    assemble_parser.add_argument("--seed", nargs="+", choices=["2711617", *COHORTS], default=[])
    assemble_parser.add_argument("--target", type=int, default=9500)
    assemble_parser.add_argument("--minimum", type=int, default=9000)
    assemble_parser.add_argument("--preview", action="store_true")
    assemble_parser.add_argument("--hospital-only", action="store_true", help="Stage the cached hospital preview before Synthea extraction")
    assemble_parser.add_argument("--simsum-preview", action="store_true", help="Stage the additional SimSUM preview")
    args = parser.parse_args()
    try:
        result = (extract(args.native, args.seed, args.out, preview=args.preview_sample)
                  if args.action == "extract" else assemble(args))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Expansion stage failed. {error}\n")
    print(json.dumps(result, ensure_ascii=False))
