"""Build a private CPU GGUF from one official Qwen base and a Distil adapter."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
from pathlib import Path
from uuid import UUID

from tokenizer_check import pre_tokenizer


HERE = Path(__file__).resolve().parent
CPU_RELEASE = HERE.parents[2] / "offline" / "release-manifest.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
ADAPTER_FILES = TOKENIZER_FILES | {"adapter_config.json", ADAPTER_WEIGHTS}
RUNTIME_TOOLS = ("llama-server.exe", "llama-tokenize.exe", "llama-quantize.exe")
LINUX_ARCHIVE = {
    "name": "llama-b11669-bin-ubuntu-x64.tar.gz", "bytes": 17851611,
    "sha256": "cf07c1c112d709bd67e522017471de57ed0ec8bea031d732c5422351c07f65ac",
}
COPY_BLOCK = 8 * 1024**2
DTYPE_BYTES = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "U64": 8,
    "I32": 4, "U32": 4, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}
FLOAT_DTYPES = {"BF16", "F16", "F32"}


def require(test, message):
    if not test:
        raise ValueError(message)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def verify_file(path, size, fingerprint):
    require(path.is_file() and path.stat().st_size == size, f"Wrong size or missing file: {path.name}")
    with path.open("rb") as stream:
        if len(fingerprint) == 40:
            blob = hashlib.sha1(f"blob {size}\0".encode("ascii"), usedforsecurity=False)
            for block in iter(lambda: stream.read(COPY_BLOCK), b""):
                blob.update(block)
            sha = None
            actual = blob.hexdigest()
        else:
            sha = actual = hashlib.file_digest(stream, "sha256").hexdigest()
    require(actual == fingerprint, f"Digest differs from the official lock: {path.name}")
    return {"bytes": size, "verified_fingerprint": fingerprint, "sha256": sha or checksum(path)}


def verify_runtime(runtime_dir, *, benchmark_only=False):
    release = load(CPU_RELEASE)["runtime"]
    members = release["members"]
    files = {name for name in members if name.endswith(".dll")}
    require({p.name for p in runtime_dir.glob("*.dll")} == files,
            "The runtime DLL set differs from the pinned Windows CPU release")
    files.update(RUNTIME_TOOLS[:1] if benchmark_only else RUNTIME_TOOLS)
    actual = {
        name: verify_file(runtime_dir / name, members[name]["bytes"], members[name]["sha256"])
        for name in sorted(files)
    }
    return {"build": release["build"], "commit": release["commit"], "files": actual}


def extract_linux_runtime(archive, destination):
    """Unpack only the pinned Ubuntu x64 CPU release in a fresh directory."""
    release = load(CPU_RELEASE)["runtime"]
    require(release["build"] == 11669, "The Linux CPU build must match the pinned llama.cpp revision")
    verify_file(archive, LINUX_ARCHIVE["bytes"], LINUX_ARCHIVE["sha256"])
    destination.mkdir()
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(destination, filter="data")
    folder = destination / "llama-b11669"
    files = {}
    for name in RUNTIME_TOOLS:
        binary = folder / Path(name).stem
        require(binary.is_file() and os.access(binary, os.X_OK), f"Missing runtime tool: {binary.name}")
        files[binary.name] = {"bytes": binary.stat().st_size, "sha256": checksum(binary)}
    return folder, {"build": release["build"], "commit": release["commit"], "files": files,
                    "platform": "Ubuntu x86-64 CPU", "archive": LINUX_ARCHIVE}


def checked_artifact(artifact):
    manifest = load(artifact / "export-manifest.json")
    model = artifact / manifest["model"]["filename"]
    descriptor = artifact / "job_description.json"
    template = artifact / "adapter" / "chat_template.jinja"
    require(model.name == "narrative-Q4_K_M.gguf" and model.parent == artifact, "Expected the verified narrative export")
    require(checksum(model) == manifest["model"]["sha256"] and model.stat().st_size == manifest["model"]["bytes"],
            "The narrative GGUF differs from the export")
    require(checksum(descriptor) == manifest["job_description_sha256"], "The native task descriptor changed")
    proof = manifest["tokenizer_final"]
    require(checksum(template) == proof["template_sha256"], "The archived chat template changed")
    return manifest, model, descriptor, template


def extract_adapter(archive, expected_sha, destination):
    require(re.fullmatch(r"[0-9a-f]{64}", expected_sha), "Provide the archive SHA-256 from the checkpoint receipt")
    require(checksum(archive) == expected_sha, "Checkpoint archive does not match the supplied SHA-256")
    destination.mkdir()
    seen = set()
    with tarfile.open(archive, "r:*") as handle:
        for member in handle:
            name = member.name.removeprefix("./")
            if not name.startswith("model-adapter/") or name.split("/", 1)[1] not in ADAPTER_FILES:
                continue
            leaf = name.split("/", 1)[1]
            limit = 4 * 1024**3 if leaf == ADAPTER_WEIGHTS else 64 * 1024**2
            require(member.isfile() and 0 < member.size <= limit and leaf not in seen,
                    f"Invalid or repeated archive member: {leaf}")
            with handle.extractfile(member) as source, (destination / leaf).open("xb") as target:
                shutil.copyfileobj(source, target, COPY_BLOCK)
            seen.add(leaf)
    require(ADAPTER_FILES - {"chat_template.jinja"} <= seen, "Checkpoint lacks required LoRA/tokenizer files")
    template = "archived file"
    if "chat_template.jinja" not in seen:
        inline = load(destination / "tokenizer_config.json").get("chat_template")
        require(isinstance(inline, str) and inline.strip(), "No unambiguous Jinja template in checkpoint")
        (destination / "chat_template.jinja").write_bytes(inline.encode("utf-8"))
        template = "archived tokenizer_config.json chat_template"
    return {"template_origin": template, "files_sha256": {n: checksum(destination / n) for n in sorted(ADAPTER_FILES)}}


def tensor_header(file):
    with file.open("rb") as stream:
        data = stream.read(8)
        require(len(data) == 8, f"Invalid safetensors header in {file.name}")
        size, = struct.unpack("<Q", data)
        require(2 <= size <= 16 * 1024**2, f"Unexpected safetensors header length in {file.name}")
        raw = stream.read(size)
    tensors = json.loads(raw)
    tensors.pop("__metadata__", None)
    total = file.stat().st_size - size - 8
    end = 0
    for name, desc in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"]):
        start, stop = desc["data_offsets"]
        width = DTYPE_BYTES.get(desc["dtype"])
        shape = desc["shape"]
        require(width and all(type(dim) is int and dim >= 0 for dim in shape)
                and start == end and start <= stop <= total and stop - start == math.prod(shape) * width,
                f"Invalid tensor layout in {file.name}: {name}")
        end = stop
    require(end == total, f"Extra tensor data in {file.name}")
    return data + raw, tensors


def adapter_settings(config, model, revision):
    require(config["base_model_name_or_path"] == model, "The Distil adapter names a different base model")
    require(config.get("revision") in (None, revision), "The adapter specifies a different base revision")
    require(config["peft_type"] == "LORA" and config.get("bias") == "none", "Expected a bias-free LoRA")
    unsupported = ("use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save",
                   "rank_pattern", "alpha_pattern", "lora_bias", "use_qalora", "use_bdlora",
                   "trainable_token_indices", "layer_replication", "target_parameters",
                   "alora_invocation_tokens", "arrow_config", "velora_config", "monteclora_config")
    require(not any(config.get(field) for field in unsupported), "Unsupported LoRA variant")
    rank, alpha = config["r"], config["lora_alpha"]
    require(type(rank) is int and 1 <= rank <= 512 and type(alpha) in {int, float} and
            math.isfinite(alpha) and alpha > 0, "Invalid LoRA rank or alpha")
    return rank, alpha / rank


def target_pairs(tensors):
    targets = {}
    for name, tensor in tensors.items():
        match = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", name)
        require(match and tensor["dtype"] in FLOAT_DTYPES and len(tensor["shape"]) == 2,
                f"Unsupported adapter tensor: {name}")
        target, half = match.groups()
        targets.setdefault(target + ".weight", {})[half] = tensor
    require(targets and all(set(pair) == {"A", "B"} for pair in targets.values()), "Incomplete LoRA matrix pair")
    return targets


def decode(data, dtype):
    import numpy as np

    if dtype == "BF16":
        return (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).view("<f4")
    return np.frombuffer(data, dtype={"F16": "<f2", "F32": "<f4"}[dtype]).astype("<f4", copy=False)


def encode(data, dtype):
    if dtype == "BF16":
        bits = data.astype("<f4", copy=False).view("<u4")
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()
    return data.astype({"F16": "<f2", "F32": "<f4"}[dtype], copy=False).tobytes()


def read_exact(stream, size):
    data = stream.read(size)
    require(len(data) == size, "Truncated tensor data")
    return data


def read_tensor(stream, header_length, info):
    start, stop = info["data_offsets"]
    stream.seek(header_length + start)
    return decode(read_exact(stream, stop - start), info["dtype"]).reshape(info["shape"])


def merge_matrix(incoming, outgoing, input_hash, info, a, b, scale):
    import numpy as np

    dtype = info["dtype"]
    rows, width = info["shape"]
    row_bytes = width * DTYPE_BYTES[dtype]
    changed = 0
    for first in range(0, rows, 96):
        last = min(first + 96, rows)
        raw = read_exact(incoming, (last - first) * row_bytes)
        input_hash.update(raw)
        initial = decode(raw, dtype).reshape(last - first, width)
        delta = (b[first:last] @ a) * np.float32(scale)
        merged = initial + delta
        packed = encode(merged, dtype)
        stored = decode(packed, dtype).reshape(last - first, width)
        require(np.isfinite(stored).all(), "Non-finite merged LoRA weights")
        changed += int(np.count_nonzero(stored != initial))
        for row in (i for i in {0, rows // 2, rows - 1} if first <= i < last):
            column = row * 997 % width
            product = math.fsum(float(x) * float(y) for x, y in zip(b[row], a[:, column], strict=True))
            actual = float(delta[row - first, column])
            magnitude = sum(abs(float(x) * float(y)) for x, y in zip(b[row], a[:, column], strict=True))
            require(abs(actual - product * scale) <= max(1e-7, magnitude * abs(scale) * 3e-6),
                    "Independent LoRA dot product did not agree with the matrix merge")
        outgoing.write(packed)
    return changed


def merge_shards(base, merged, weight_lock, adapter, rank, scale):
    header, adapter_tensors = tensor_header(adapter / ADAPTER_WEIGHTS)
    pairs = target_pairs(adapter_tensors)
    headers = {name: tensor_header(base / name) for name in weight_lock}
    tensor_to_shard = {
        tensor: shard for shard, (_, tensors) in headers.items() for tensor in tensors
    }
    require(sum(len(tensors) for _, tensors in headers.values()) == len(tensor_to_shard),
            "A base tensor appears in more than one shard")
    index = base / "model.safetensors.index.json"
    if index.exists():
        require(load(index)["weight_map"] == tensor_to_shard, "Base index disagrees with its shard headers")
    require(pairs.keys() <= tensor_to_shard.keys(), "The base is missing one or more named LoRA targets")
    records = {}
    with (adapter / ADAPTER_WEIGHTS).open("rb") as source_adapter:
        for name, (raw_header, tensors) in headers.items():
            result = merged / name
            partial = result.with_suffix(".partial")
            changed, merged_count = 0, 0
            expected_size, expected_sha = weight_lock[name]
            require((base / name).stat().st_size == expected_size, f"Wrong size for pinned base file: {name}")
            input_hash = hashlib.sha256(raw_header)
            with (base / name).open("rb") as incoming, partial.open("xb") as outgoing:
                require(read_exact(incoming, len(raw_header)) == raw_header, "Base header changed during export")
                outgoing.write(raw_header)
                for tensor, info in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"]):
                    if tensor not in pairs:
                        count = info["data_offsets"][1] - info["data_offsets"][0]
                        while count:
                            data = read_exact(incoming, min(count, COPY_BLOCK))
                            input_hash.update(data)
                            outgoing.write(data)
                            count -= len(data)
                        continue
                    a, b = (read_tensor(source_adapter, len(header), pairs[tensor][half]) for half in "AB")
                    require(info["dtype"] in FLOAT_DTYPES and info["shape"] == [b.shape[0], a.shape[1]]
                            and a.shape[0] == b.shape[1] == rank, f"Incompatible LoRA shape: {tensor}")
                    changed += merge_matrix(incoming, outgoing, input_hash, info, a, b, scale)
                    merged_count += 1
                require(incoming.read(1) == b"", "Unconsumed base tensor data")
            require(input_hash.hexdigest() == expected_sha, f"Unexpected official base hash: {name}")
            require(partial.stat().st_size == expected_size, "Bad merged shard size")
            partial.rename(result)
            records[name] = {"sha256": checksum(result), "source_sha256": expected_sha, "bytes": expected_size,
                             "merged_matrices": merged_count, "changed_storage_values": changed}
            print(f"Merged {name}: {merged_count} adapted matrices", flush=True)
    require(sum(item["merged_matrices"] for item in records.values()) == len(pairs),
            "Incomplete adapter merge")
    require(any(item["changed_storage_values"] for item in records.values()), "The adapter changed no stored weight")
    return records


def run(command, log, env):
    with log.open("xb") as stream:
        result = subprocess.run([str(arg) for arg in command], stdout=stream, stderr=subprocess.STDOUT, env=env)
    require(result.returncode == 0, f"{command[0]} exited {result.returncode}. See {log.name}.")


def scratch_bytes(weight_bytes, *, linux):
    # The Linux path streams directly to F16. Windows also reserves a converter temp file.
    return int(weight_bytes * (2.25 if linux else 3.1)) + 2 * 1024**3


def export(args):
    lock = load(HERE / "qwen-bases.json")[args.model]
    weights = {name: metadata for name, metadata in lock["files"].items() if name.endswith(".safetensors")}
    source = args.llama_source
    archive = getattr(args, "linux_archive", None)
    destination = args.out
    require(not destination.exists() and not destination.is_relative_to(HERE.parents[3]),
            "Use a new output folder outside the checkout")
    for original in [args.base, args.llama_source, archive or args.runtime_dir]:
        require(not destination.is_relative_to(original) and not original.is_relative_to(destination),
                "Keep build output separate from the original base, runtime and source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not args.preflight:
        needed = scratch_bytes(sum(lock["files"][n][0] for n in weights), linux=bool(archive))
        require(shutil.disk_usage(destination.parent).free >= needed,
                f"The export needs about {needed / (1024**3):.1f} GiB of separate scratch space")
    commit = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    require(commit == load(CPU_RELEASE)["runtime"]["commit"], "llama.cpp source is not the pinned runtime commit")
    require(not subprocess.check_output(["git", "-C", source, "status", "--porcelain"], text=True).strip(),
            "Use a clean pinned llama.cpp source checkout")
    descriptor = args.descriptor.read_bytes()
    require(isinstance(json.loads(descriptor)["task_description"], str), "Missing frozen Distil task description")
    job_id = str(UUID(args.job_id))
    if not archive:
        runtime_dir = args.runtime_dir
        runtime = verify_runtime(runtime_dir)
    destination.mkdir()
    if archive:
        runtime_dir, runtime = extract_linux_runtime(archive, destination / "runtime")
    suffix = "" if archive else ".exe"
    adapter = destination / "adapter"
    converted = destination / "merged-hf"
    converted.mkdir()
    temporary = destination / "temp"
    temporary.mkdir()
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "LLAMA_ARG_OFFLINE": "1",
           "HF_HOME": str(temporary / "hf"), "TORCH_HOME": str(temporary / "torch"), "PYTHONUTF8": "1",
           "TEMP": str(temporary), "TMP": str(temporary), "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    os.environ.update({key: env[key] for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    adapter_meta = extract_adapter(args.checkpoint, args.checkpoint_sha256, adapter)
    rank, scale = adapter_settings(load(adapter / "adapter_config.json"), args.model, lock["revision"])
    selected_pre = pre_tokenizer(load(adapter / "tokenizer.json"))
    verified_base = {}
    for name, (size, fingerprint) in lock["files"].items():
        if name in weights:
            continue
        verified_base[name] = verify_file(args.base / name, size, fingerprint)
        if not name.endswith(".index.json"):
            shutil.copyfile(args.base / name, converted / name)
    for name in TOKENIZER_FILES:
        shutil.copyfile(adapter / name, converted / name)
    descriptor_path = destination / "job_description.json"
    descriptor_path.write_bytes(descriptor)
    converter = [sys.executable, HERE / "convert.py", source, selected_pre, converted]
    options = ["--no-mtp"] if lock["architecture"] == "qwen35" else []
    vocab = destination / "vocab-preflight.gguf"
    run([*converter, "--vocab-only", "--outfile", vocab, *options], destination / "vocab.log", env)
    tokenizer_command = [sys.executable, HERE / "tokenizer_check.py", "--adapter", adapter, "--native",
                         runtime_dir / ("llama-tokenize" + suffix), "--llama-source", source, "--descriptor", descriptor_path,
                         "--expected-architecture", lock["architecture"]]
    if args.probe_cases:
        tokenizer_command.extend(["--probes-file", args.probe_cases])
    vocab_proof = destination / "vocab-proof.json"
    run([*tokenizer_command, "--gguf", vocab, "--out", vocab_proof], destination / "vocab-proof.log", env)
    proof = load(vocab_proof)
    record = {
        "schema_version": 1, "distil_job_id": job_id, "base_repo": args.model, "base_revision": lock["revision"],
        "base_license": lock["license"], "base_files": verified_base,
        "base_revision_source": "pinned official release files; Distil checkpoint may identify only the repository",
        "checkpoint_archive_sha256": args.checkpoint_sha256, **adapter_meta, "lora_rank": rank, "lora_scale": scale,
        "job_description_sha256": hashlib.sha256(descriptor).hexdigest(), "runtime": runtime, "tokenizer_preflight": proof,
    }
    write_json(destination / "preflight.json", record)
    print(f"Checkpoint tokenizer passed {proof['required_probe_count']} required native probes", flush=True)
    if args.preflight:
        return
    record["merged_shards"] = merge_shards(args.base, converted, weights, adapter, rank, scale)
    for name, shard in record["merged_shards"].items():
        verified_base[name] = {"bytes": shard["bytes"], "verified_fingerprint": shard["source_sha256"],
                               "sha256": shard["source_sha256"]}
    if (args.base / "model.safetensors.index.json").exists():
        shutil.copyfile(args.base / "model.safetensors.index.json", converted / "model.safetensors.index.json")
    high = destination / "narrative-f16.gguf"
    temp_options = [] if archive else ["--use-temp-file"]
    run([*converter, "--outtype", "f16", *temp_options, "--outfile", high, *options],
        destination / "convert.log", env)
    pending = destination / "narrative-Q4_K_M.partial.gguf"
    run([runtime_dir / ("llama-quantize" + suffix), "--max-buffer-size", "256", high, pending, "Q4_K_M", 4],
        destination / "quantize.log", env)
    final_proof = destination / "quantized-proof.json"
    run([*tokenizer_command, "--gguf", pending, "--out", final_proof, "--quantized"],
        destination / "quantized-proof.log", env)
    record["tokenizer_final"] = load(final_proof)
    require(record["tokenizer_preflight"]["probes"] == record["tokenizer_final"]["probes"],
            "The conversion or quantization changed tokenizer probe results")
    final = destination / "narrative-Q4_K_M.gguf"
    record["model"] = {"filename": final.name, "bytes": pending.stat().st_size, "sha256": checksum(pending),
                       "quantization": "Q4_K_M"}
    pending.rename(final)
    write_json(destination / "export-manifest.json", record)
    print(f"Verified {final.name} ({record['model']['bytes']} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=load(HERE / "qwen-bases.json"))
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    for name in ("checkpoint", "descriptor", "base", "llama-source", "out"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    runtime = parser.add_mutually_exclusive_group(required=True)
    runtime.add_argument("--runtime-dir", type=lambda p: Path(p).resolve(), help="Extracted Windows CPU runtime")
    runtime.add_argument("--linux-archive", type=lambda p: Path(p).resolve(), help=LINUX_ARCHIVE["name"])
    parser.add_argument("--probe-cases", type=lambda path: Path(path).resolve(),
                        help="Frozen benchmark chat JSONL or user-only case JSONL")
    parser.add_argument("--preflight", action="store_true", help="Verify the checkpoint tokenizer without merging weights")
    args = parser.parse_args()
    try:
        export(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Export failed. {error}\n")


if __name__ == "__main__":
    main()
