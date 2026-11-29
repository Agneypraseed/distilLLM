"""Install an authorized local Clinical Handover GGUF and its pinned Windows CPU runtime."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from zipfile import BadZipFile, ZipFile

HERE = Path(__file__).resolve().parent
BUFFER = 4 * 1024 * 1024


class SetupError(Exception):
    pass


def verify_file(path, expected):
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(BUFFER), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected["sha256"]


def runtime_issues(folder, members):
    if not folder.exists():
        return ["runtime/"]
    if not folder.is_dir():
        raise SetupError(f"Expected a runtime directory at {folder}")
    unexpected = sorted(path.name for path in folder.iterdir() if path.name not in members)
    if unexpected:
        raise SetupError(f"The runtime directory contains unexpected files: {', '.join(unexpected)}. "
                         "Use a clean --assets-dir or move those files out of runtime/.")
    return [f"runtime/{name}" for name, desc in members.items() if not verify_file(folder / name, desc)]


def installed_issues(assets, spec):
    issues = []
    for name, entry in (("model.gguf", "model"), ("chat_template.jinja", "template")):
        if not verify_file(assets / name, spec[entry]):
            issues.append(name)
    issues.extend(runtime_issues(assets / "runtime", spec["runtime"]["members"]))
    return issues


@contextmanager
def install_lock(assets):
    # Both implementations release the lock automatically when a stopped installer exits.
    with (assets / ".setup.lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SetupError(f"Another setup process is using {assets}. Retry after it exits.") from exc
        yield


def stage_model(source, target, expected):
    if verify_file(target, expected):
        return "recovered a previously verified staged model"
    if source is None:
        raise SetupError("Supply your authorized local GGUF using --model PATH.")
    if not source.is_file() or source.stat().st_size != expected["bytes"]:
        raise SetupError(f"The GGUF must be exactly {expected['bytes']:,} bytes: {source}")
    # A previous staged file could itself be a link to the authorized source.
    # Unlink only the staging name, and always open a brand new file before copying.
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
        result = "installed the model using a hard link"
    except OSError:
        with source.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out, BUFFER)
        result = "copied the model"
    if not verify_file(target, expected):
        target.unlink()
        raise SetupError(f"GGUF SHA-256 does not match the selected checkpoint. Expected {expected['sha256']}.")
    return result


# GGUF v3 scalar metadata widths (the remaining kinds are 8=string and 9=array).
SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_number(stream, fmt):
    return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))[0]


def skip_value(stream, kind):
    if kind == 8:
        stream.seek(read_number(stream, "<Q"), os.SEEK_CUR)
    elif kind == 9:
        item = read_number(stream, "<I")
        count = read_number(stream, "<Q")
        if item == 8:
            for _ in range(count):
                stream.seek(read_number(stream, "<Q"), os.SEEK_CUR)
        else:
            stream.seek(count * SCALAR_BYTES[item], os.SEEK_CUR)
    else:
        stream.seek(SCALAR_BYTES[kind], os.SEEK_CUR)


def stage_template(model, target, expected):
    with model.open("rb") as src:
        if src.read(4) != b"GGUF" or read_number(src, "<I") != 3:
            raise SetupError("The verified model must contain a GGUF v3 header.")
        read_number(src, "<Q")  # tensor count
        for _ in range(read_number(src, "<Q")):
            key = src.read(read_number(src, "<Q")).decode("utf-8")
            kind = read_number(src, "<I")
            if key == expected["gguf_field"]:
                if kind != 8 or read_number(src, "<Q") != expected["bytes"]:
                    raise SetupError("Unexpected GGUF chat template type or length.")
                data = src.read(expected["bytes"])
                if hashlib.sha256(data).hexdigest() != expected["sha256"]:
                    raise SetupError("The embedded chat template has an unexpected SHA-256.")
                target.unlink(missing_ok=True)
                with target.open("xb") as out:
                    out.write(data)
                return
            skip_value(src, kind)
    raise SetupError(f"Missing GGUF metadata field {expected['gguf_field']}.")


def stage_runtime(archive, target, spec, needed):
    members = spec["members"]
    if target.is_dir():
        unexpected = [path.name for path in target.iterdir() if path.name not in members]
        if unexpected:
            raise SetupError("Unexpected files in the runtime staging directory.")
    if all(verify_file(target / name, members[name]) for name in needed):
        return
    if archive is None:
        raise SetupError(f"Supply the official Windows CPU ZIP {spec['archive']['name']} using --runtime-zip PATH.")
    if not verify_file(archive, spec["archive"]):
        raise SetupError(f"The runtime ZIP does not match its expected size and SHA-256: {spec['archive']['sha256']}.")
    target.mkdir(exist_ok=True)
    with ZipFile(archive) as source:
        names = source.namelist()
        if len(names) != len(members) or set(names) != set(members):
            raise SetupError("The runtime ZIP member list differs from the pinned manifest.")
        for name in needed:
            expected = members[name]
            if Path(name).name != name or "/" in name or "\\" in name or ":" in name or name in (".", ".."):
                raise SetupError("Invalid runtime member name.")
            path = target / name
            # Resume interrupted extraction using members that already match the manifest.
            if verify_file(path, expected):
                continue
            path.unlink(missing_ok=True)
            with source.open(name) as inp, path.open("xb") as out:
                shutil.copyfileobj(inp, out, BUFFER)
            if not verify_file(path, expected):
                raise SetupError(f"Runtime member checksum failed: {name}")


def install(args, spec):
    assets = args.assets_dir.resolve()
    assets.mkdir(parents=True, exist_ok=True)
    with install_lock(assets):
        issues = installed_issues(assets, spec)
        if not issues:
            print(f"Verified existing installation in {assets}")
            return
        staging = assets / ".setup"
        staging.mkdir(exist_ok=True)
        model = assets / "model.gguf"
        model_stage = staging / "model.gguf"
        template_stage = staging / "chat_template.jinja"
        runtime_stage = staging / "runtime"
        need_model = "model.gguf" in issues
        need_template = "chat_template.jinja" in issues
        need_runtime = any(path.startswith("runtime/") for path in issues)
        if need_model:
            method = stage_model(args.model, model_stage, spec["model"])
        if need_template:
            stage_template(model_stage if need_model else model, template_stage, spec["template"])
        if need_runtime:
            members = spec["runtime"]["members"]
            needed = list(members) if "runtime/" in issues else [n for n in members if f"runtime/{n}" in issues]
            stage_runtime(args.runtime_zip, runtime_stage, spec["runtime"], needed)
        # Each public path is replaced only after its source has passed checksum validation.
        # A retry after an interrupted install reuses every completed component.
        if need_model:
            model_stage.replace(model)
            print(method.capitalize() + ".")
        if need_template:
            template_stage.replace(assets / "chat_template.jinja")
        if need_runtime:
            final = assets / "runtime"
            if not final.exists():
                runtime_stage.replace(final)
            else:
                for name in needed:
                    (runtime_stage / name).replace(final / name)
                # Other staged entries may be left by an earlier interrupted installation.
                for path in runtime_stage.iterdir():
                    path.unlink()
                runtime_stage.rmdir()
        if not any(staging.iterdir()):
            staging.rmdir()
        print(f"Verified model, embedded chat template, and Windows CPU runtime in {assets}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="authorized single GGUF file to use if the installed copy is missing or invalid")
    parser.add_argument("--runtime-zip", type=Path, help="official local llama.cpp b11669 Windows CPU x64 ZIP")
    parser.add_argument("--assets-dir", type=Path, default=HERE / "assets", help="installation directory (default: assets next to this script)")
    parser.add_argument("--verify", action="store_true", help="check installed hashes without installing or changing files")
    args = parser.parse_args()
    if args.verify and (args.model or args.runtime_zip):
        parser.error("--verify checks installed files; omit --model and --runtime-zip")
    spec = json.loads((HERE / "release-manifest.json").read_bytes())
    try:
        if args.verify:
            issues = installed_issues(args.assets_dir.resolve(), spec)
            if issues:
                raise SetupError("Missing or checksum-mismatched assets: " + ", ".join(issues))
            print(f"Verified model, embedded chat template, and Windows CPU runtime in {args.assets_dir.resolve()}")
        else:
            install(args, spec)
    except (SetupError, OSError, BadZipFile, struct.error) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
