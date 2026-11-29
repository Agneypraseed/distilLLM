"""Verify a Distil Qwen adapter against its dataset, training and download receipts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import struct
import tarfile
from uuid import UUID

from prepare import unique_keys, write_json


MODEL = "Qwen3.5-4B"
CONFIG = "model-adapter/adapter_config.json"
WEIGHTS = "model-adapter/adapter_model.safetensors"
BLOCK = 1024 * 1024
DTYPE_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "I64": 8, "U64": 8,
               "I32": 4, "U32": 4, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1}
LORA_MATRIX = re.compile(r"(.+)\.lora_([AB])(?:\.([^.]+))?\.weight")


class HashReader:
    def __init__(self, source):
        self.source = source
        self.digest = sha256()
        self.size = 0

    def read(self, n):
        data = self.source.read(n)
        self.digest.update(data)
        self.size += len(data)
        return data

    def fingerprint(self):
        return {"bytes": self.size, "sha256": self.digest.hexdigest()}


def document(data):
    value = json.loads(data, object_pairs_hook=unique_keys)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def check_model(value, model=MODEL):
    if value not in (model, "Qwen/" + model):
        raise ValueError(f"Model descriptor differs from the expected {model}")


def check_training_config(data, model=MODEL):
    names = re.findall(r"(?m)^\s*student_model_name\s*:\s*([^#\r\n]+)", data.decode("utf-8-sig"))
    if len(names) != 1:
        raise ValueError("Expected one explicit student_model_name in the native training configuration")
    check_model(names[0].strip().strip("\"'"), model)


def check_ids(metadata, job, dataset, model=MODEL):
    checked = set()
    for label, expected, fields in (("slm_id", job, ("slm_id", "job_id", "training_job_id")),
                                    ("dataset_id", dataset, ("dataset_id", "training_dataset_id"))):
        for field in fields:
            if metadata.get(field) is not None:
                if str(UUID(metadata[field])) != expected:
                    raise ValueError(f"{field} differs from the Distil training receipts")
                checked.add(label)
    if "student_model_name" in metadata:
        check_model(metadata["student_model_name"], model)
    return checked


def adapter_settings(config, checksum, model=MODEL):
    check_model(config["base_model_name_or_path"], model)
    rank, alpha = config["r"], config["lora_alpha"]
    if (config["peft_type"] != "LORA" or type(rank) is not int or rank < 1
        or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("Expected a PEFT LoRA configuration with positive rank and alpha")
    pattern = config.get("rank_pattern") or {}
    if not isinstance(pattern, dict) or any(type(v) is not int or v < 1 for v in pattern.values()):
        raise ValueError("Invalid PEFT LoRA rank pattern")
    return {"sha256": checksum, "peft_type": "LORA", "r": rank, "lora_alpha": alpha,
            "configured_ranks": sorted({rank, *pattern.values()})}


def inspect_weights(source, size):
    reader = HashReader(source)
    prefix = reader.read(8)
    if len(prefix) != 8:
        raise ValueError("Missing safetensors header length")
    header_size = struct.unpack("<Q", prefix)[0]
    if not 2 <= header_size <= min(size - 8, 100_000_000):
        raise ValueError("Invalid safetensors header length")
    header_bytes = reader.read(header_size)
    if len(header_bytes) != header_size or not header_bytes.startswith(b"{"):
        raise ValueError("Missing UTF-8 safetensors header object")
    header = document(header_bytes.decode("utf-8"))
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("Invalid safetensors metadata")
    payload_size = size - 8 - header_size
    spans, pairs, dtypes = [], defaultdict(dict), Counter()
    lora_parameters = 0
    for name, tensor in header.items():
        dtype, shape, offsets = tensor["dtype"], tensor["shape"], tensor["data_offsets"]
        if (dtype not in DTYPE_BYTES or not isinstance(shape, list) or any(type(v) is not int or v < 0 for v in shape)
            or not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int for v in offsets)):
            raise ValueError("Invalid safetensors descriptor")
        start, end = offsets
        if not 0 <= start <= end <= payload_size or end - start != math.prod(shape) * DTYPE_BYTES[dtype]:
            raise ValueError("A tensor byte extent disagrees with its shape or dtype")
        dtypes[dtype] += 1
        match = LORA_MATRIX.fullmatch(name)
        if match:
            layer, side, namespace = match.groups()
            if dtype not in {"F16", "BF16", "F32", "F64"} or len(shape) != 2 or min(shape) < 1:
                raise ValueError("Expected nonempty floating-point LoRA matrices")
            pairs[layer, namespace][side] = shape
            lora_parameters += math.prod(shape)
        spans.append((start, end, bool(match and match.group(2) == "B")))
    cursor = 0
    spans.sort()
    for start, end, _ in spans:
        if start != cursor:
            raise ValueError("Safetensors data offsets overlap or leave an unclaimed gap")
        cursor = end
    if cursor != payload_size or not pairs:
        raise ValueError("Expected complete safetensors payload and at least one LoRA A/B pair")
    ranks = set()
    for matrices in pairs.values():
        if set(matrices) != {"A", "B"} or matrices["A"][0] != matrices["B"][1]:
            raise ValueError("Unpaired or rank-incompatible LoRA matrices")
        ranks.add(matrices["A"][0])
    b_has_data = False
    for start, end, is_b in spans:
        remaining = end - start
        while remaining:
            chunk = reader.read(min(remaining, BLOCK))
            if not chunk:
                raise ValueError("Truncated adapter weights")
            if is_b and not b_has_data:
                b_has_data = chunk.count(0) != len(chunk)
            remaining -= len(chunk)
    if reader.size != size:
        raise ValueError("Truncated adapter weights")
    info = {**reader.fingerprint(), "tensor_data_bytes": payload_size, "tensor_count": len(header),
            "lora_matrix_pairs": len(pairs), "lora_matrix_parameters": lora_parameters,
            "lora_b_nonzero_bytes_observed": b_has_data,
            "matrix_ranks": sorted(ranks), "tensor_dtypes": dict(sorted(dtypes.items()))}
    return info, metadata


def inspect_archive(path, job, dataset, model=MODEL):
    found, embedded = {}, set()
    with path.open("rb") as raw:
        reader = HashReader(raw)
        with tarfile.open(fileobj=reader, mode="r|*", ignore_zeros=True) as archive:
            for item in archive:
                name = PurePosixPath(item.name)
                if name.is_absolute() or ".." in name.parts or "\\" in item.name:
                    raise ValueError("Unexpected archive member path")
                key = str(name)
                if key not in (CONFIG, WEIGHTS, "config.yaml"):
                    if name.name == "adapter_config.json" or name.name.startswith(("adapter_model.", "adapter_model-")) or (
                        "model-adapter" in name.parts and name.suffix == ".safetensors"
                    ):
                        raise ValueError("Unexpected additional or sharded adapter artifact")
                    continue
                if key in found or item.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or item.sparse is not None:
                    raise ValueError("Expected one regular file for each research adapter component")
                with archive.extractfile(item) as source:
                    if key == WEIGHTS:
                        found[key], meta = inspect_weights(source, item.size)
                        embedded.update(check_ids(meta, job, dataset, model))
                    else:
                        if not 0 < item.size <= 4 * BLOCK:
                            raise ValueError("Unexpected adapter configuration size")
                        data = source.read()
                        if key == CONFIG:
                            config = document(data)
                            embedded.update(check_ids(config, job, dataset, model))
                            found[key] = adapter_settings(config, sha256(data).hexdigest(), model)
                        else:
                            check_training_config(data, model)
                            found[key] = sha256(data).hexdigest()
        # Include any physical tar padding that the parser did not need to consume.
        while reader.read(BLOCK):
            pass
    if CONFIG not in found or WEIGHTS not in found:
        raise ValueError("Missing model-adapter/adapter_config.json or model-adapter/adapter_model.safetensors")
    if not set(found[WEIGHTS]["matrix_ranks"]).issubset(found[CONFIG]["configured_ranks"]):
        raise ValueError("LoRA matrix ranks do not agree with the adapter configuration")
    result = {"archive": reader.fingerprint(), "adapter_config": found[CONFIG], "adapter_weights": found[WEIGHTS],
              "ids_verified_inside_archive": sorted(embedded)}
    if "config.yaml" in found:
        result["archived_training_config_sha256"] = found["config.yaml"]
    return result


def receipt_path(value):
    """Compare absolute paths reported by either the Windows or the WSL CLI."""
    if not isinstance(value, str):
        raise ValueError("Expected an absolute filename in the Distil download receipt")
    path = value.replace("\\", "/")
    drive = re.fullmatch(r"/mnt/([A-Za-z])(/.*)", path)
    if drive:
        path = drive[1] + ":" + drive[2]
    result = PureWindowsPath(path) if re.match(r"^[A-Za-z]:/", path) else PurePosixPath(path)
    if not result.is_absolute() or ".." in result.parts:
        raise ValueError("Unexpected path in the Distil download receipt")
    return result


def verify_download(archive, receipt, job, model=MODEL):
    directory = archive.parent.resolve(strict=True)
    files = receipt.get("files")
    if directory.name != job or not isinstance(files, list):
        raise ValueError("Expected the native download file list and a destination named for the submitted SLM")
    names = ("model.tar", "config.yaml")
    expected = {receipt_path((directory / name).as_posix()) for name in names}
    listed = [receipt_path(path) for path in files]
    if len(listed) != len(expected) or set(listed) != expected:
        raise ValueError("Distil's listed files do not match the archive and configuration in this SLM directory")
    for name in names:
        path = directory / name
        if not path.is_file() or path.resolve(strict=True) != path:
            raise ValueError("A listed checkpoint file is missing or redirects to a different file")
    data = (directory / "config.yaml").read_bytes()
    check_training_config(data, model)
    return data, {"listed_files": list(names), "slm_uuid_directory_verified": True,
                  "sibling_training_config_sha256": sha256(data).hexdigest()}


def collection_config(collected, receipt_file):
    if "files" in collected:
        path = receipt_file.with_name("config.yaml")
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != collected["files"].get("config.yaml"):
            raise ValueError("The training config differs from its native export manifest")
        return path
    output = collected.get("output")
    if not output:
        return None
    prediction = PurePosixPath(output.replace("\\", "/"))
    if (prediction.is_absolute() or ".." in prediction.parts
        or prediction.parts != ("results", collected.get("name"), "predictions.jsonl")):
        raise ValueError("Expected the terminal SLM receipt to identify its run-specific prediction export")
    return receipt_file.parent.parent.joinpath(*prediction.parts).with_name("config.yaml")


def verify(args):
    model = getattr(args, "model", MODEL)
    paths = {"submission": args.submission, "collection": args.collected, "dataset_upload": args.dataset_receipt}
    inputs = [args.archive, *paths.values()]
    download_path = getattr(args, "download_receipt", None)
    if download_path:
        paths["download"] = download_path
        inputs.extend((download_path, args.archive.with_name("config.yaml")))
    if args.trained_config:
        inputs.append(args.trained_config)
    if args.archive.name != "model.tar" or args.out.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("Expected a model.tar input and a separate manifest output")
    data = {key: path.read_bytes() for key, path in paths.items()}
    submission, collected, upload = (document(data[key]) for key in ("submission", "collection", "dataset_upload"))
    job, dataset = str(UUID(submission["id"])), str(UUID(upload["id"]))
    if (submission.get("source") != "dataset" or str(UUID(submission["dataset_id"])) != dataset
        or upload.get("operation") != "direct_upload" or upload.get("status") != "JOB_SUCCESS"
        or collected.get("kind") != "slm" or collected.get("status") != "JOB_SUCCESS"
        or str(UUID(collected["job_id"])) != job):
        raise ValueError("Expected a successful SLM collection for the submitted job and training dataset upload")
    check_ids(submission, job, dataset, model)
    check_ids(collected, job, dataset, model)
    receipts = [submission, collected]
    trained_config = args.trained_config
    download_provenance = None
    if download_path:
        downloaded = document(data["download"])
        receipts.append(downloaded)
        check_ids(downloaded, job, dataset, model)
        sibling, download_provenance = verify_download(args.archive, downloaded, job, model)
        native_path = collection_config(collected, args.collected)
        if native_path:
            if trained_config and trained_config.resolve() != native_path.resolve():
                raise ValueError("The supplied training config is outside the collected SLM's prediction export")
            if native_path.is_file():
                trained_config = native_path
        if trained_config:
            if trained_config.resolve() == args.out.resolve() or trained_config.samefile(args.archive.with_name("config.yaml")):
                raise ValueError("Expected a separate training configuration from the native results collection")
            download_provenance["collection_config_path_verified"] = native_path is not None
    result = inspect_archive(args.archive, job, dataset, model)
    result["archive_sha256_matched_to_receipt"] = False
    for receipt in receipts:
        for key in ("archive_sha256", "model_tar_sha256"):
            if key in receipt:
                if receipt[key] != result["archive"]["sha256"]:
                    raise ValueError("Archive checksum differs from the recorded model artifact digest")
                result["archive_sha256_matched_to_receipt"] = True
    result.update(base_model="Qwen/" + model, slm_id=job, training_dataset_id=dataset, collected_status="JOB_SUCCESS",
                  receipt_sha256={key: sha256(value).hexdigest() for key, value in data.items()})
    if trained_config:
        native = trained_config.read_bytes()
        check_training_config(native, model)
        result["collected_training_config_sha256"] = sha256(native).hexdigest()
        if download_provenance:
            download_provenance["sibling_config_matches_collected_bytes"] = sibling == native
    if download_provenance:
        result["download_provenance"] = download_provenance
    write_json(args.out, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="model.tar from distil slm download")
    parser.add_argument("--model", default=MODEL, help="Expected Distil student name, for example Qwen3.5-2B")
    parser.add_argument("--submission", type=Path, required=True, help="Distil create-from-dataset submission receipt")
    parser.add_argument("--collected", type=Path, required=True, help="terminal SLM collection receipt")
    parser.add_argument("--dataset-receipt", type=Path, required=True, help="training input direct-upload receipt")
    parser.add_argument("--download-receipt", type=Path, help="Distil file-list response for download into the SLM UUID directory")
    parser.add_argument("--trained-config", type=Path, help="native config.yaml collected with the SLM results")
    parser.add_argument("--out", type=Path, required=True, help="destination for the aggregate verification manifest")
    print(json.dumps(verify(parser.parse_args()), indent=2))
