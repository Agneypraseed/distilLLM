"""Build the external teacher prediction or source-first inventory bundle locally."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from prepare_amie import HERE, file_hash, study
import cloud_inputs

sys.path.insert(0, str(HERE.parents[1] / "evaluation"))
import blind
import evaluate


INPUT_SHA = "e5cf4adc2962bd988d91352ec6b8147dd39dc3ce070b31e526b1fc20853ff7af"
MANIFEST_SHA = "eec3f332529af8b9e71b32266f25663822e3a8a93e59661031522ce83fde94c0"
NOTICE_SHA = "90e009c8f38ebdc7762f3935cca24b61fbb285f16b80bdfa66b7ff9872c87433"
SYNTHETIC = "synthetic_data_generation_instructions"


def attach_notice(path, notice):
    desc = json.loads(path.read_bytes())
    text = desc.get(SYNTHETIC, "")
    desc[SYNTHETIC] = (text + "\n\n" if text else "") + "Source attribution for this fixed-input evaluation:\n" + notice.rstrip()
    cloud_inputs.write_text(path, json.dumps(desc, ensure_ascii=False, indent=2) + "\n")
    return desc


def copy_locked(source, destination):
    for item in sorted(source.rglob("*")):
        if item.is_file():
            study.write_locked(destination / item.relative_to(source), item.read_bytes())


def teacher(args, stage, inputs, notice):
    stage.mkdir()
    native_files = {"config.yaml", "job_description.json", "test.jsonl"}
    if args.out.exists() and any(p.name not in native_files for p in args.out.iterdir()):
        raise ValueError("Existing teacher destination contains extra files")
    native_args = argparse.Namespace(traces=None, teacher_inputs=inputs, train=None, test=None,
                                     student="Qwen3.5-4B", split="test")
    cloud_inputs.write_bundle(native_args, stage)
    primary = json.loads((args.primary_bundle / "job_description.json").read_bytes())
    desc_path = stage / "job_description.json"
    if json.loads(desc_path.read_bytes()) != primary or file_hash(stage / "config.yaml") != file_hash(args.primary_bundle / "config.yaml"):
        raise ValueError("External teacher config, original prompt or placeholder judge differ from primary fixed-input run")
    desc = attach_notice(desc_path, notice)
    if set(desc) != {"task_description", "llm_as_a_judge_instructions", SYNTHETIC} or {k for k in desc if desc[k] != primary[k]} != {SYNTHETIC}:
        raise ValueError("Only a documented generation-only field may carry the source notice")
    native = study.read_rows(stage / "test.jsonl")
    originals = study.read_rows(inputs)
    for original, actual in zip(originals, native, strict=True):
        if actual["messages"] != [*original["messages"], {"role": "assistant", "content": cloud_inputs.PLACEHOLDER}]:
            raise ValueError("External fixed input or interface placeholder changed")
    evidence = {"operation": "Distil teacher-evaluation create-from-dataset; ignore all placeholder judge scores",
                "teacher": cloud_inputs.HIGH, "rows": len(native), "source_manifest_sha256": MANIFEST_SHA,
                "inputs_sha256": INPUT_SHA, "attribution_sha256": NOTICE_SHA,
                "task_description_sha256": study.sha(desc["task_description"]),
                "fixed_interface_judge_sha256": study.sha(desc["llm_as_a_judge_instructions"]),
                "primary_job_description_sha256": file_hash(args.primary_bundle / "job_description.json"),
                "bundle": {p.name: file_hash(p) for p in sorted(stage.iterdir())}}
    copy_locked(stage, args.out)
    study.write_locked(args.evidence / "ATTRIBUTION.txt", notice.encode())
    study.write_locked(args.evidence / "teacher-bundle.json", (json.dumps(evidence, indent=2) + "\n").encode())
    print(json.dumps(evidence, indent=2))


def inventory(args, stage, inputs, notice):
    stage.mkdir()
    manifest = stage / "external-test-role.jsonl"
    # The existing audit reader requires the split label 'test'. The explicit study
    # role and original manifest digest preserve the distinction from the primary 200.
    rows = study.read_rows(args.panel / "manifest.jsonl")
    study.write_locked(manifest, study.encoded([{**row, "study_role": row["split"], "split": "test"} for row in rows]))
    evaluate.freeze(argparse.Namespace(train=args.frozen / "train/manifest.jsonl", development=args.frozen / "development/manifest.jsonl",
                                       test=manifest, inputs=inputs, out=stage / "source-lock", audit_count=len(rows), quota=[]))
    lock = stage / "source-lock/lock.json"
    blind.pack_inventory(argparse.Namespace(lock=lock, manifest=manifest, inputs=inputs,
                                            out=stage / "source-inventory", reviewer="moonshotai.kimi-k3.1-pro"))
    attach_notice(stage / "source-inventory/dataset/job_description.json", notice)
    study.write_locked(stage / "ATTRIBUTION.txt", notice.encode())
    plan = stage / "source-inventory/inventory-plan.json"
    evidence = {"role": "external_only_source_first_inventory", "cases": len(rows), "source_manifest_sha256": MANIFEST_SHA,
                "inputs_sha256": INPUT_SHA, "role_adapted_manifest_sha256": file_hash(manifest),
                "source_lock_sha256": file_hash(lock), "inventory_plan_sha256": file_hash(plan),
                "inventory_job_description_sha256": file_hash(stage / "source-inventory/dataset/job_description.json")}
    study.write_locked(stage / "coverage-inventory.json", (json.dumps(evidence, indent=2) + "\n").encode())
    copy_locked(stage, args.out)
    print(json.dumps(evidence, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for mode in ("teacher", "inventory"):
        sub = subs.add_parser(mode)
        sub.add_argument("--panel", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if mode == "teacher":
            sub.add_argument("--primary-bundle", type=Path, required=True)
            sub.add_argument("--evidence", type=Path, required=True)
        else:
            sub.add_argument("--frozen", type=Path, default=study.DEFAULT_OUT)
    args = parser.parse_args()
    inputs, manifest, attribution = (args.panel / filename for filename in ("inputs.jsonl", "manifest.jsonl", "ATTRIBUTION.txt"))
    if (file_hash(inputs), file_hash(manifest), file_hash(attribution)) != (INPUT_SHA, MANIFEST_SHA, NOTICE_SHA):
        raise ValueError("External panel or its attribution differs from the freeze")
    evaluate.verify_inputs(evaluate.load_cases(manifest, "external_coverage"), inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        run = teacher if args.mode == "teacher" else inventory
        run(args, Path(temp) / "stage", inputs, attribution.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
