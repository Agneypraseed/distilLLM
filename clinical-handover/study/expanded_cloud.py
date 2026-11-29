"""Prepare Distil uploads for the public-note labeling and augmentation experiment."""

import argparse
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import median

from prepare import example, read_rows, unpack, write_config, write_json, write_rows


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / ".trial-tools/study-run"
PREVIOUS = RUN / "qwen-scaling/public-mix-source"
ROOT = RUN / "expanded-public-mix"


def ordering(value):
    return sha256(("expanded-public-v1\0" + value).encode()).hexdigest()


def representative(rows):
    """Alternate source strata, then families, before visiting a family twice."""
    families = defaultdict(lambda: defaultdict(list))
    for row in rows:
        stratum = (row["source_type"], row.get("locale", ""), row.get("style", ""),
                   row.get("note_type", ""), row.get("section_header", ""))
        families[stratum][row["source_group"]].append(row)
    strata = []
    for stratum in sorted(families, key=lambda key: ordering(str(key))):
        groups = families[stratum]
        queues = [sorted(groups[group], key=lambda row: ordering(row["case_id"]))
                  for group in sorted(groups, key=ordering)]
        strata.append(list(interleave(queues)))
    return list(interleave(strata))


def interleave(groups):
    for offset in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if offset < len(group):
                yield group[offset]


def trace_upload(name, cases, split, *, reviewed_rules=False, corrections=None):
    output = ROOT / "inputs" / name
    output.mkdir(parents=True, exist_ok=True)
    template = PREVIOUS / ("quote-" + split)
    config = (template / "config.yaml").read_text(encoding="utf-8").splitlines()
    key = f"  num_{split}_relabelled:"
    if sum(line.startswith(key) for line in config) != 1:
        raise ValueError("unexpected trace config")
    config = [f"{key} {len(cases)}" if line.startswith(key) else line for line in config]
    if corrections:
        config.insert(config.index("base:") + 1, "  variable_system_prompt: true")
    (output / "config.yaml").write_text("\n".join(config) + "\n", encoding="utf-8", newline="\n")
    if reviewed_rules:
        description = json.loads((template / "job_description.json").read_text(encoding="utf-8"))
        description["trace_processing_instructions"] += (
            " Include each unique supported fact once. Copy the source's recorded quantity and unit, "
            "dose and route without conversion. Only use missing_information when the note explicitly "
            "identifies something as missing, pending, withheld or unavailable. A recommendation to "
            "order a future test alone is outside the report. Never list absent readings as observed "
            "values, a suspected condition as confirmed history, or a proposed procedure as completed. "
            "Preserve a documented discharge condition in observations. A section giving only a future "
            "plan or destination can have seven empty arrays. Preserve the number of family members "
            "where known. Keep every array item nonempty and remove repeated entries."
        )
        write_json(output / "job_description.json", description)
    else:
        shutil.copyfile(template / "job_description.json", output / "job_description.json")
    write_rows(output / "cases.jsonl", cases)
    prompt = json.loads((output / "job_description.json").read_text(encoding="utf-8"))["task_description"]
    traces = []
    for row in cases:
        messages = [{"role": "user", "content": row["note"]}]
        if corrections:
            correction = corrections[row["case_id"]]
            if correction["note_sha256"] != row["note_sha256"] or not correction["instruction"].strip():
                raise ValueError("case-specific correction does not match its frozen note")
            messages.insert(0, {"role": "system", "content": prompt + "\nSource-review guidance for this reference: "
                             + correction["instruction"]})
        traces.append({"messages": messages})
    write_rows(output / "traces.jsonl", traces)
    return {"name": name, "count": len(cases),
            "sha256": sha256((output / "traces.jsonl").read_bytes()).hexdigest()}


def traces(args):
    rows = representative(read_rows(args.input))
    if len({row["case_id"] for row in rows}) != len(rows) or not rows:
        raise ValueError("expected nonempty distinct cases")
    if args.preview and not 0 < args.preview < len(rows):
        raise ValueError("preview must leave rows for production")
    if args.shard_size:
        if args.shard_size <= 0 or args.preview:
            raise ValueError("use a positive shard size on a production batch")
        # Each shard is a contiguous slice of the same interleaved source-family order.
        batches = [(f"{args.name}-{j // args.shard_size + 1:02}", rows[j:j + args.shard_size])
                   for j in range(0, len(rows), args.shard_size)]
    else:
        batches = [(args.name, rows)] if not args.preview else [
            (args.name + "-preview", rows[:args.preview]), (args.name + "-rest", rows[args.preview:])
        ]
    corrections = None
    if args.corrections:
        corrections = {r["case_id"]: r for r in read_rows(args.corrections)}
        if set(corrections) != {r["case_id"] for r in rows}:
            raise ValueError("every repair needs a case-specific source-checked instruction")
    return [trace_upload(name, part, args.split, reviewed_rules=args.reviewed_rules, corrections=corrections)
            for name, part in batches]


def augment(args):
    candidates = [row for path in args.cases for row in read_rows(path)]
    reviewed = {}
    if args.only_seeds:
        reviewed = {r["note_sha256"]: r for r in read_rows(args.only_seeds)}
        candidates = [r for r in candidates if r["note_sha256"] in reviewed]
    if args.exclude:
        excluded = {r["note_sha256"] for r in read_rows(args.exclude)}
        candidates = [r for r in candidates if r["note_sha256"] not in excluded]
    held_out = {row.get("note") or next(m["content"] for m in row["messages"] if m["role"] == "user")
                for path in args.holdout for row in read_rows(path)}
    labels = {}
    fingerprints = {}
    for path in args.labels:
        for row in read_rows(path):
            if not row.get("label_origin") or not row.get("report_sha256"):
                raise ValueError("augmentation requires screened public references with export provenance")
            expected = reviewed.get(row["note_sha256"], {}).get("report_sha256")
            if expected and expected != row["report_sha256"]:
                continue
            seed = example(row["note"], row["report"])
            try:
                note, _ = unpack(seed)
            except (KeyError, TypeError, ValueError):
                continue
            labels.setdefault(note, seed)
            fingerprints.setdefault(note, row["report_sha256"])
    if any(row.get("study_split") in {"test", "evaluation", "validation"} for row in candidates):
        raise ValueError("expected training-only metadata")
    by_source = defaultdict(list)
    for row in candidates:
        if row["note"] in labels and row["note"] not in held_out:
            by_source[row["source_type"]].append(row)
    if set(by_source) != set(args.sources):
        raise ValueError(f"eligible source coverage: {sorted(by_source)}")
    selected = [item for key in sorted(by_source)
                for item in representative(by_source[key])[:args.per_source]]
    if len(selected) != len(by_source) * args.per_source or len({r["note"] for r in selected}) != len(selected):
        raise ValueError("insufficient distinct train-only seeds")
    output = ROOT / "inputs" / args.name
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "train.jsonl", (labels[r["note"]] for r in selected))
    write_rows(output / "seed-manifest.jsonl", (
        {**{k: r[k] for k in ("case_id", "source_type", "source_group", "note_sha256")},
         "report_sha256": fingerprints[r["note"]]} for r in selected))
    write_config(output / "config.yaml", model="Qwen3.5-4B", target=args.target, split="train")
    if args.reviewed_rules:
        config_file = output / "config.yaml"
        with config_file.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write("    For an isolated dose with no evidence of ongoing treatment, reject current medication status.\n"
                         "    Keep measurements actually reported separate from unavailable readings and future plans.\n"
                         "    Reject a missing-result claim based only on performing a procedure.\n")
    description = json.loads((HERE / "job_description.json").read_text(encoding="utf-8"))
    description["synthetic_data_generation_instructions"] = (
        "Invent a new, self-contained English clinical source note and its evidence-grounded seven-array JSON handover. "
        "Use the train examples to learn documentation styles. Invent independent encounters, facts and wording, "
        "without reproducing an example, real identifiers or stock templates. Alternate outpatient sections, nursing "
        "handoffs, acute encounters, physical examination, investigations and discharge or referral descriptions. "
        "Vary specialty, age group, acuity and prose. Include both ordinary and difficult encounters, short "
        "single-section records and longer multisystem notes. Aim for 80 to 350 words when a full note is natural. "
        "Vary the assigned focus: denials versus unexamined symptoms, relatives versus patient diagnoses, held "
        "or former medicines versus current or proposed treatment, measurements versus pending results, and possible "
        "versus confirmed assessments or allergies. Retain clinically material observations, timing, dose and units. "
        "Do not silently resolve contradictions or add information absent from the source."
    )
    if args.reviewed_rules:
        description["synthetic_data_generation_instructions"] += (
            " A recorded one-off dose can be documented under medications with status unknown for ongoing use "
            "and the administration in details. Choose current only when there is separately documented current use. "
            "If no result is mentioned for a completed procedure, invent neither a result nor a pending status."
        )
    write_json(output / "job_description.json", description)
    return {"name": args.name, "target": args.target, "seeds": len(selected),
            "sources": sorted(by_source), "train_sha256": sha256((output / "train.jsonl").read_bytes()).hexdigest()}


def audit_selection(args):
    from audit import study_audit as audit
    cases = {r["case_id"]: audit.Case(r["case_id"], r["source_type"], r["source_group"],
                                      r.get("slice"), "", {}) for r in read_rows(args.manifest)}
    selected = audit.case_selection(cases, quotas=audit.EXPANDED_QUOTAS, seed=audit.EXPANDED_SEED)
    ids = [case.case_id for case in selected]
    if len(ids) != 60 or len({(case.source_type, case.source_group) for case in selected}) != 60:
        raise ValueError("expected 60 audit cases from distinct source groups")
    selection = {"seed": audit.EXPANDED_SEED, "quotas": audit.EXPANDED_QUOTAS, "case_ids": ids,
                 "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest()}
    if args.out.exists() and json.loads(args.out.read_text(encoding="utf-8")) != selection:
        raise ValueError("previous selection differs")
    write_json(args.out, selection)
    return {"selected": len(ids), "selected_sha256": sha256(args.out.read_bytes()).hexdigest()}


def ledger(args):
    records = []
    ids = set()
    for filename in sorted(args.receipts.glob("*-job.json")):
        label = filename.name.removesuffix("-job.json")
        job = json.loads(filename.read_text(encoding="utf-8-sig"))
        # The three full jobs use the revised explicit training configuration.
        suffix = "-final-quote.json" if label in {"original-10k", "public-mix", "public-plus-glm"} else "-quote.json"
        quote_file = args.receipts / (label + suffix)
        quote = json.loads(quote_file.read_text(encoding="utf-8-sig"))
        if job["id"] in ids:
            raise ValueError("a paid job appears twice")
        ids.add(job["id"])
        completion_path = args.receipts.parent / "collected" / (label + ".json")
        completion = json.loads(completion_path.read_text(encoding="utf-8")) if completion_path.exists() else {}
        if completion and completion["job_id"] != job["id"]:
            raise ValueError("status receipt points to a different job")
        records.append({"stage": label, "job_id": job["id"], "operation": job.get("operation") or completion.get("kind"),
                        "status": completion.get("status", job.get("status")), "rows_exported": completion.get("rows"),
                        "submitted": job.get("created_at"), "quoted_usd": quote["price"]["usd"],
                        "quote_receipt": quote_file.name,
                        "charges_quoted": quote["charges"]})
    total = sum((Decimal(str(r["quoted_usd"])) for r in records), Decimal(0))
    payload = {"paid_submissions": len(records), "combined_quotes_usd": float(total),
               "jobs": sorted(records, key=lambda r: r["submitted"] or "")}
    cohort = [r for r in records if r["stage"] in {"original-10k", "public-mix", "public-plus-glm"}]
    before = args.receipts / "before-students-balance.json"
    after = args.receipts / "after-students-balance.json"
    if len(cohort) == 3 and before.is_file() and after.is_file():
        amounts = [Decimal(str(json.loads(p.read_bytes())["balance"]["usd"])) for p in (before, after)]
        payload["training_submission_balance"] = {
            "before_usd": float(amounts[0]), "after_usd": float(amounts[1]),
            "observed_draw_usd": float(amounts[0] - amounts[1]),
            "combined_quote_usd": round(float(sum(Decimal(str(r["quoted_usd"])) for r in cohort)), 8),
            "job_ids": {r["stage"]: r["job_id"] for r in cohort},
            "receipt_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (before, after)},
        }
    if args.dashboard:
        payload["posted_billing"] = json.loads(args.dashboard.read_text(encoding="utf-8"))
    if args.opening and args.current:
        balances = [Decimal(str(json.loads(p.read_text(encoding="utf-8-sig"))["balance"]["usd"]))
                    for p in (args.opening, args.current)]
        payload.update(opening_balance_usd=float(balances[0]), last_balance_usd=float(balances[1]),
                       observed_account_draw_usd=float(balances[0] - balances[1]))
    if args.out:
        write_json(args.out, payload)
    return {key: value for key, value in payload.items() if key not in {"jobs", "posted_billing"}}


def memory_smoke(args):
    original = RUN / "qwen-scaling/datasets/10000"
    # Partition membership is fixed before selecting the longest rows.
    old_train = read_rows(original / "train.jsonl")
    public_train = [example(r["note"], r["report"]) for r in read_rows(args.train_accepted)]
    original_test = read_rows(RUN / "qwen-scaling/datasets/evaluation/combined/test.jsonl")
    public_test = [example(r["note"], r["report"]) for r in read_rows(args.test_accepted)]
    def length(row):
        return sum(len(m["content"].encode()) for m in row["messages"] if m["role"] in {"user", "assistant"})
    output = ROOT / "inputs" / "capacity-4b"
    train = sorted(old_train + public_train, key=length, reverse=True)[:128]
    test = sorted(original_test + public_test, key=length, reverse=True)[:32]
    if not (len(train) == 128 and len(test) == 32):
        raise ValueError("insufficient records for capacity check")
    write_rows(output / "train.jsonl", train)
    write_rows(output / "test.jsonl", test)
    shutil.copyfile(original / "job_description.json", output / "job_description.json")
    config = (original / "config.yaml").read_text(encoding="utf-8")
    if config.count("student_model_name: Qwen3.5-2B") != 1 or config.count("num_train_epochs: 2") != 1:
        raise ValueError("unexpected existing handover training configuration")
    (output / "config.yaml").write_text(config.replace("student_model_name: Qwen3.5-2B", "student_model_name: Qwen3.5-4B")
                                        .replace("num_train_epochs: 2", "num_train_epochs: 1"),
                                        encoding="utf-8", newline="\n")
    return {"train": len(train), "test": len(test), "max_old_train_bytes": max(map(length, old_train)),
            "max_public_train_bytes": max(map(length, public_train)), "max_smoke_test_bytes": max(map(length, test))}


def verify_cloud_datasets(assembly):
    names = {"baseline": "original-10k", "control": "public-mix", "augmented": "public-plus-glm"}
    verified = {}
    for arm, expected in assembly["arms"].items():
        label = names[arm]
        receipts = ROOT / "receipts"
        upload = json.loads((receipts / f"{label}-root.json").read_bytes())
        sizes = json.loads((receipts / f"{label}-root-metrics.json").read_bytes())
        if upload["status"] != "JOB_SUCCESS" or upload["operation"] != "direct_upload":
            raise ValueError(f"{label}: incomplete Distil dataset upload")
        result = {"distil_dataset_id": upload["id"]}
        returned = ROOT / "roundtrip" / label
        for filename, key in (("config.yaml", "config_sha256"), ("job_description.json", "task_sha256")):
            value = sha256((returned / filename).read_bytes()).hexdigest()
            if value != assembly[key]:
                raise ValueError(f"{label}: Distil returned different {filename} bytes")
            result[key] = value
        for split in ("train", "test"):
            path = returned / f"{split}.jsonl"
            digest = sha256()
            rows = 0
            with path.open("rb") as source:
                for line in source:
                    digest.update(line)
                    rows += bool(line.strip())
            fingerprint = {"rows": rows, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
            if expected[split] != fingerprint or sizes[f"{split}_data_size_bytes"] != fingerprint["bytes"]:
                raise ValueError(f"{label}: downloaded {split} differs from the frozen upload")
            result[split] = fingerprint
        job_path = receipts / f"{label}-job.json"
        if job_path.exists():
            job = json.loads(job_path.read_bytes())
            if job["dataset_id"] != upload["id"]:
                raise ValueError(f"{label}: training submission used another dataset")
            result["slm_id"] = job["id"]
        verified[arm] = result
    return verified


def publish_evidence(args):
    def document(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))
    assembly = document(ROOT / "assembly/final/assembly-summary.json")
    source_path = ROOT / "assembly/final-public-screen/accepted.jsonl"
    by_source = defaultdict(list)
    for row in read_rows(source_path):
        by_source[row["source_type"]].append((row["source_group"], len(row["note"].split())))
    if sum(map(len, by_source.values())) != assembly["public_selected"]:
        raise ValueError("the published public pool differs from the training assembly")
    evidence = {
        "assembled": {key: assembly[key] for key in (
            "arms", "lock_sha256", "common_evaluation", "diagnostic_evaluation", "evaluation_manifest",
            "public_candidates", "public_selected", "new_reference_authorship", "failed_public_label_jobs",
            "config_sha256", "task_sha256")},
        "public_training_by_source": {s: {
            "eligible": assembly["public_candidates_by_source"][s], "accepted": len(v),
            "distinct_groups": len({g for g, _ in v}), "median_note_words": median(n for _, n in v),
        } for s, v in sorted(by_source.items())},
        "accepted_public_file_sha256": sha256(source_path.read_bytes()).hexdigest(),
        "public_screen": document(ROOT / "assembly/final-public-screen/screen-summary.json"),
        "diagnostic_reference_review": document(ROOT / "assembly/final-references/reference-summary.json"),
        "generated": {path.parent.name: document(path) for path in args.novel_summary},
    }
    if "augmented" in assembly["arms"]:
        evidence["production_augmentation"] = {
            "source": assembly["novel_generation"],
            "screened_rows": assembly["novel_distinct_across_exports"],
            "duplicate_rejections_at_merge": assembly["novel_duplicates_removed_at_final_merge"],
            "added_rows": assembly["novel_selected"],
        }
    inventories = document(ROOT / "audit/inventory-frozen.json")
    fact_counts = [len(row["facts"]) for row in inventories["inventories"].values()]
    evidence["independent_inventory"] = {
        "judge": inventories["judge"], "cases": len(fact_counts), "total_facts": sum(fact_counts),
        "min_facts": min(fact_counts), "max_facts": max(fact_counts), "inventory_sha256": inventories["inventory_sha256"],
    }
    if args.verify_uploads:
        evidence["verified_cloud_datasets"] = verify_cloud_datasets(assembly)
    if args.review_summary:
        sample = document(ROOT / "qa/production-sample/summary.json")
        targeted = document(ROOT / "qa/production-status-check/review-summary.json")
        reviews = {}
        for path in args.review_summary:
            record = document(path)
            reviews[path.parent.name] = {key: record[key] for key in (
                "judge", "mode", "requested_rows", "training_pool_sha256", "request_sha256",
                "grader_counts", "dispositions", "calibration", "confirmed_rejections",
                "artifacts_sha256", "shards")}
        evidence["training_label_review"] = {
            "initial_sample": sample,
            "targeted_medication_review": {key: targeted[key] for key in (
                "input_sha256", "input_rows", "source_reviewed", "confirmed_by_class",
                "overlap_with_prior_review_rejections", "additional_rejections", "rejections_sha256")},
            "grader_reviews": reviews,
        }
    if args.quality_summary:
        from expanded_quality import quality_evidence

        evidence["training_data_quality"] = quality_evidence(args, assembly, ROOT)
    write_json(args.out, evidence)
    return {"out": str(args.out), "arms": list(assembly["arms"]), "public": assembly["public_selected"]}


def training_figure(args):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter
    from expanded_report import ARMS, PLOT_RC
    from report import save_svg

    evidence = json.loads(args.evidence.read_text(encoding="utf-8-sig"))
    assembly = evidence["assembled"]
    arms = assembly["arms"]
    production = evidence.get("production_augmentation", {})
    arm_keys = ("baseline", "control", "augmented")
    if set(arms) != set(arm_keys) or not production:
        raise ValueError("The training figure requires three frozen arms and a completed production augmentation")
    origin = production["source"]
    if (origin.get("file") != "glm-reviewed-full-5000/train.jsonl"
        or not origin.get("generation_job_id") or origin["generation_job_id"] != origin.get("distil_job_id")):
        raise ValueError("Augmentation evidence does not identify the final Distil generation export")
    sources = evidence["public_training_by_source"]
    public_keys = ("simsum", "mts_dialog", "meddeid", "synthetic_hospital")
    if set(sources) != set(public_keys):
        raise ValueError("Expected the four public training sources")
    totals = [arms[key]["train"]["rows"] for key in arm_keys]
    public = [sources[key]["accepted"] for key in public_keys]
    fresh = production["added_rows"]
    quality = evidence.get("training_data_quality")
    if quality is not None:
        residual = quality["residual_source_review"]
        if (residual["actual_training_additions"] != fresh
                or residual["candidates"]["final_retained"] != fresh + residual["removed_at_final_deduplication"]):
            raise ValueError("The augmentation count differs from the final training data quality evidence")
    counts = [totals[0], *public, fresh]
    if any(type(n) is not int or n <= 0 for n in [*counts, *totals, production["screened_rows"], origin["export_rows"]]):
        raise ValueError("Expected positive integer counts for all final training components")
    if (totals[0] != 10000 or sum(public) != assembly["public_selected"] or sum(counts[:-1]) != totals[1]
        or sum(counts) != totals[2] or not fresh <= production["screened_rows"] <= origin["export_rows"]):
        raise ValueError("Source counts do not reconcile with the three nested training sets")
    if any(arms[key]["train_manifest"]["rows"] != total or arms[key]["test"] != arms["baseline"]["test"]
           for key, total in zip(arm_keys, totals, strict=True)):
        raise ValueError("The frozen arms disagree on training manifest sizes or evaluation split")

    names = ("Original set", "SimSUM", "MTS-Dialog", "MedDeID", "Synthetic Hospital", "Fresh GLM 5.3")
    colors = ("#284963", "#e7b359", "#bb6849", "#368878", "#7babc6", "#895b85")
    title = "Training data for Qwen3.5-4B"
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(9.2, 4.15))
        fig.subplots_adjust(left=0.184, right=0.898, top=0.825, bottom=0.38)
        fig.text(0.045, 0.94, title, fontsize=19, fontweight="bold", va="top")
        for y, (total, parts) in enumerate(zip(totals, (counts[:1], counts[:-1], counts), strict=True)):
            left = 0
            for value, color in zip(parts, colors):
                ax.barh(y, value, left=left, height=0.58, color=color, edgecolor="white", linewidth=0.65)
                left += value
            ax.annotate(f"{total:,}", (total, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontweight="bold", fontsize=10)
        arm_names = {key: name for key, name, _ in ARMS.values()}
        ax.set_yticks(range(len(arm_keys)), [arm_names[key] for key in arm_keys])
        ax.set(xlim=(0, totals[-1] * 1.035), ylim=(2.50, -0.50), xlabel="Training examples")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce4e8", linewidth=0.7)
        ax.spines[:].set_visible(False)
        fig.text(0.045, 0.199, "Accepted note–handover pairs by source", fontsize=9.5, fontweight="bold")
        handles = [Patch(facecolor=color, label=f"{name}  {count:,}")
                   for name, count, color in zip(names, counts, colors, strict=True)]
        # Matplotlib fills columns before rows. Keep the legend in the same reading order as the bars.
        fig.legend(handles=[handles[i] for i in (0, 3, 1, 4, 2, 5)], ncols=3, mode="expand",
                   frameon=False, loc="lower left", bbox_to_anchor=(0.045, 0.039, 0.91, 0.15),
                   borderaxespad=0, borderpad=0, handlelength=1.25, labelspacing=0.65, fontsize=9.5)
        description = "Nested training sets with " + ", ".join(f"{n:,}" for n in totals) + " examples."
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_svg(fig, args.out, Title=title, Description=description)
        plt.close(fig)
    return {"out": str(args.out), "training_examples": dict(zip(arm_keys, totals, strict=True))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("traces")
    t.add_argument("input", type=Path)
    t.add_argument("name")
    t.add_argument("--split", choices=["train", "test"], default="train")
    t.add_argument("--preview", type=int)
    t.add_argument("--shard-size", type=int)
    t.add_argument("--reviewed-rules", action="store_true", help="apply the trace rules adopted after pilot review")
    t.add_argument("--corrections", type=Path, help="scoped source evidence used only when preparing references")
    g = sub.add_parser("augment")
    g.add_argument("name")
    g.add_argument("--cases", nargs="+", type=Path, required=True)
    g.add_argument("--labels", nargs="+", type=Path, required=True)
    g.add_argument("--holdout", nargs="+", type=Path, required=True)
    g.add_argument("--sources", nargs="+", required=True)
    g.add_argument("--per-source", type=int, default=8)
    g.add_argument("--only-seeds", type=Path, help="restrict to the source-reviewed seed manifest")
    g.add_argument("--exclude", type=Path, help="checksum-bound records excluded by source review")
    g.add_argument("--reviewed-rules", action="store_true")
    g.add_argument("--target", type=int, required=True)
    k = sub.add_parser("audit-selection")
    k.add_argument("--manifest", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    bill = sub.add_parser("ledger")
    bill.add_argument("--receipts", type=Path, default=ROOT / "receipts")
    bill.add_argument("--opening", type=Path)
    bill.add_argument("--current", type=Path)
    bill.add_argument("--dashboard", type=Path, help="sanitized totals and refunds read from Distil's billing view")
    bill.add_argument("--out", type=Path)
    smoke = sub.add_parser("memory-smoke")
    smoke.add_argument("--train-accepted", required=True, type=Path)
    smoke.add_argument("--test-accepted", required=True, type=Path)
    evidence = sub.add_parser("evidence")
    evidence.add_argument("--novel-summary", nargs="*", default=[], type=Path)
    evidence.add_argument("--review-summary", nargs="+", type=Path,
                          help="verified aggregate calibration or production training-label reviews")
    evidence.add_argument("--quality-summary", type=Path,
                          help="binding final residual quality summary; adds both gates and the diagnostic pilot")
    evidence.add_argument("--broad-review-summary", type=Path,
                          default=ROOT / "qa/semantic-gate/full-results/summary.json")
    evidence.add_argument("--followup-review-summary", type=Path,
                          default=ROOT / "qa/semantic-gate/qwen-followup-results/summary.json")
    evidence.add_argument("--dimension-pilot-summary", type=Path,
                          default=ROOT / "qa/dimension-review/pilot-results/summary.json")
    evidence.add_argument("--verify-uploads", action="store_true",
                          help="match downloaded cloud training and test bytes, row counts and dataset IDs")
    evidence.add_argument("--out", type=Path, required=True)
    figure = sub.add_parser("training-figure", help="plot the three final training sets from published aggregate evidence")
    figure.add_argument("--evidence", type=Path, required=True)
    figure.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"traces": traces, "augment": augment, "audit-selection": audit_selection,
                      "ledger": ledger, "memory-smoke": memory_smoke, "evidence": publish_evidence,
                      "training-figure": training_figure}[args.command](args),
                     indent=2))


if __name__ == "__main__":
    main()
