"""Independently verify the source bank and export data-free aggregate provenance."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from bank import COHORTS, FAMILY_CAP
from reserve import baseline, document, frozen, source_inputs, write_summary
from data_build import note_key, read_rows, sha


RIGHTS = {
    "meddeid": {
        "terms": "CC BY 4.0, attribution and disclose masking",
        "source": "https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/tree/ef7e791afe0485babbd15cfc8da4ede81c99577f",
    },
    "simsum": {
        "terms": "CC BY 4.0, one original publisher rendering per included case",
        "source": "https://huggingface.co/datasets/prabaey/simsum/blob/fc27d1bf701bcda21da58e8c1e5b028ec7cf8b53/README.md",
    },
    "synthetic_hospital": {
        "terms": "Author data-release terms permit research training on official train; exclude clinical decision-making use",
        "source": "https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/README.md#license--citation",
    },
    "synthea_native": {
        "terms": "Apache-2.0 generator; MITRE permits research use of simulated records",
        "source": "https://synthetichealth.github.io/synthea/",
    },
    "mts_dialog_fresh_holdout": {
        "terms": "CC BY 4.0 original Microsoft corpus; 25 official test dialogues in the fresh panel",
        "source": "https://github.com/microsoft/MTS-Dialog",
    },
}


def terms(note):
    key = note_key(note)
    words = key.split()
    return key, set(zip(words, words[1:], words[2:]))


def require(test, message):
    if not test:
        raise ValueError(message)


def verify(study):
    out = study / "scaling"
    _, splits = frozen(study)
    baseline_sha, base = baseline(study, splits)
    source = out / "expansion-order.jsonl"
    frozen_summary = document(out / "bank-summary.json")
    order_sha = sha(source.read_bytes())
    rows = read_rows(source)
    require(order_sha == frozen_summary["expansion_order_sha256"], "Expansion source order changed")
    require(baseline_sha == frozen_summary["baseline_3k_sha256"] and len(base) == 3000, "Baseline moved")
    require(len(rows) == frozen_summary["study_candidate_rows"], "Source count changed")
    for field in ("case_id", "numbered_note_sha256"):
        require(len({row[field] for row in rows}) == len(rows), f"Repeated expansion {field}")
    require([row["scale_label_state"] for row in rows[:53]] == ["approved_carried"] * 53,
            "The exact carried prefix changed")
    require(all(row["split"] == "train" and sha(row["note"]) == row["note_sha256"] for row in rows),
            "Changed source text or assignment")

    original = splits["train"] + splits["train_reserve"]
    original_cases = {row["case_id"] for row in original}
    families = Counter(row["source_group"] for row in original)
    families.update(row["source_group"] for row in rows if row["case_id"] not in original_cases)
    require(max(families.values()) <= FAMILY_CAP, "A family exceeds its encounter cap")

    fresh = out / "holdout" / "exclusions.jsonl"
    fresh_sha = sha(fresh.read_bytes())
    require(fresh_sha == frozen_summary["protected_input_sha256"]["fresh_holdout"], "Fresh holdout changed")
    held = read_rows(fresh)
    protected = [(row["source_group"], *terms(row["note"])) for row in held]
    for row in rows:
        key, items = terms(row["note"])
        for family, held_key, other in protected:
            require(row["source_group"] != family and key != held_key, "Held-out family or exact note match")
            if 5 * min(len(items), len(other)) >= 4 * max(len(items), len(other)):
                require(9 * len(items & other) < 4 * (len(items) + len(other)), "Held-out near duplicate")

    batches = defaultdict(list)
    for row in rows[53:]:
        batches[row["scale_label_batch"]].append(row)
    routes = Counter()
    for name, chunk in batches.items():
        existing = name.startswith("reserve-")
        root = study / "reserve-activation" if existing else out
        folder = root / "partitions" / name
        manifest = read_rows(folder / "manifest.jsonl")
        require([row["case_id"] for row in manifest] == [row["case_id"] for row in chunk], "Batch source order changed")
        inputs = list(source_inputs(chunk))
        require(read_rows(folder / "inputs.jsonl") == inputs, "Numbered source changed")
        native = root / "bundles" / name
        config = (native / "config.yaml").read_text(encoding="utf-8")
        require("teacher_model_name: zai.glm-5.3-high-thinking" in config, "Teacher model changed")
        if existing and (native / "traces.jsonl").exists():
            require(read_rows(native / "traces.jsonl") == inputs, "Existing trace inputs changed")
            routes["existing_trace_roots"] += 1
        else:
            fixed = [{"messages": [row["messages"][0], {"role": "assistant", "content": '{"unlabeled":true}'}]}
                     for row in inputs]
            require(read_rows(native / "test.jsonl") == fixed, "Fixed-input teacher bundle changed")
            routes["fixed_inputs"] += 1
    verification = {
        "baseline_train_sha256": baseline_sha, "expansion_order_sha256": order_sha,
        "fresh_exclusion_sha256": fresh_sha, "candidate_rows": len(rows), "fresh_heldout_cases": len(held),
        "exhaustive_candidate_to_fresh_checks": len(rows) * len(held), "exact_near_or_family_overlap": 0,
        "no_repeated_numbered_note": True, "max_training_family_visits": max(families.values()),
        "native_batches_verified": len(batches), "native_routes": dict(routes),
        "source_totals": dict(sorted(Counter(row["source_type"] for row in rows).items())),
    }
    return verification, rows, frozen_summary


def public_record(study, path):
    verified, candidates, bank = verify(study)
    out = study / "scaling"
    review = out / "bank-verification.json"
    write_summary(review, verified)
    notes_by_seed = defaultdict(list)
    for row in candidates:
        if "synthea_seed" in row:
            notes_by_seed[row["synthea_seed"]].append(row)
    training_seeds = []
    for source in bank["source_seed_snapshots"]:
        seed = source["seed"]
        rows = notes_by_seed[seed]
        training_seeds.append({
            "state": source["state"], "patient_seed": int(seed),
            "clinician_seed": 7731589 if seed == "2711617" else COHORTS[seed][1],
            "native_source_rows": source["source_rows"], "bank_candidates": len(rows),
            "bank_candidate_families": len({row["source_group"] for row in rows}),
            "native_files": source["raw_files"], "native_set_sha256": source["raw_set_sha256"],
        })
    held = document(out / "holdout" / "source-lock.json")
    require(held["exclusions_sha256"] == verified["fresh_exclusion_sha256"], "Held-out receipt differs")
    result = {
        "schema_version": 1, "phase": "source order frozen before scaled student training, with reserve and preview labeling already underway",
        "training_source_bank": {
            "rows": verified["candidate_rows"], "families": bank["expansion_families"],
            "prior_approved_labels_carried": bank["independently_approved_carried"],
            "source_counts": verified["source_totals"], "new_source_method_counts": bank["new_sources"],
            "prior_structured_study_exposure": bank["previous_exposure"],
        },
        "synthea": {"generator_sha256": bank["source_seed_snapshots"][0]["generator_sha256"],
                    "revision": bank["source_seed_snapshots"][0]["revision"], "training_inputs": training_seeds,
                    "fresh_holdout": held["synthea"]},
        "fresh_holdout": {"cases": held["cases"], "families": held["families"], "source_counts": held["sources"],
                          "source_manifest_sha256": held["manifest_sha256"],
                          "exclusion_sha256": held["exclusions_sha256"]},
        "checks": verified, "rights": RIGHTS,
        "provenance_sha256": {"source_bank_summary": sha((out / "bank-summary.json").read_bytes()),
                              "independent_verification": sha(review.read_bytes())},
    }
    write_summary(path, result)
    print(json.dumps(result["training_source_bank"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--public-json", type=Path, required=True)
    args = parser.parse_args()
    try:
        public_record(args.study, args.public_json)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Source audit failed. {error}\n")
