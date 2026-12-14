"""Fetch the pinned public inputs and build the narrative model on Ubuntu x86-64."""

import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT.parent / "study" / "narrative" / "offline"
sys.path.insert(0, str(TOOLS))
import export  # noqa: E402


def fetch(url, path, size, fingerprint):
    """Reuse only verified files. A failed transfer never replaces an existing input."""
    if path.exists():
        export.verify_file(path, size, fingerprint)
        return
    print(f"Downloading {path.name} ({size:,} bytes)", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        subprocess.run(["curl", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
                        "--retry", "3", "--retry-all-errors", "--connect-timeout", "30",
                        "--output", pending, url], check=True)
        export.verify_file(pending, size, fingerprint)
        path.hardlink_to(pending)


def prepare(work, preflight):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError("This helper uses the official Ubuntu x86-64 CPU build.")
    if work.is_relative_to(ROOT.parents[1]):
        raise ValueError("Use a scratch directory outside the repository.")
    release = export.load(export.CPU_RELEASE)["runtime"]
    receipt = export.load(ROOT.parent / "research-writeup/narrative-study/results/scale-checkpoint.json")
    model = receipt["base_model"]
    base = export.load(TOOLS / "qwen-bases.json")[model]
    destination = work / ("preflight" if preflight else "artifact")
    if destination.exists():
        raise ValueError(f"{destination} already exists. Use a new destination or keep the existing build.")
    inputs = work / "base"
    inputs.mkdir(parents=True, exist_ok=True)
    if not preflight:
        weights = {k: v[0] for k, v in base["files"].items() if k.endswith(".safetensors")}
        missing = sum(size for name, size in weights.items() if not (inputs / name).exists())
        if shutil.disk_usage(work).free < missing + export.scratch_bytes(sum(weights.values()), linux=True):
            raise ValueError("Allow 32 GiB of free space for the public inputs and build.")
    repo = "https://github.com/" + release["project"]
    tag = "b" + str(release["build"])
    source = work / "llama"
    if not source.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", tag, repo + ".git", source], check=True)
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if revision != release["commit"]:
        raise ValueError("The llama.cpp source differs from the pinned revision.")
    archive = export.LINUX_ARCHIVE
    fetch(f"{repo}/releases/download/{tag}/{archive['name']}", work / "runtime.tgz",
          archive["bytes"], archive["sha256"])
    checkpoint = receipt["archive"]
    fetch("https://github.com/Agneypraseed/distilLLM/releases/download/narrative-qwen35-4b-v1/"
          "clinical-handover-qwen3.5-4b-3000-lora.tar", work / "model.tar", checkpoint["bytes"], checkpoint["sha256"])
    for name, (size, fingerprint) in base["files"].items():
        if preflight and name.endswith(".safetensors"):
            continue
        fetch(f"https://huggingface.co/{model}/resolve/{base['revision']}/{name}",
              inputs / name, size, fingerprint)
    subprocess.run([
        sys.executable, TOOLS / "export.py", "--model", model, "--job-id", receipt["distil_job"],
        "--checkpoint", work / "model.tar", "--checkpoint-sha256", checkpoint["sha256"],
        "--base", inputs, "--descriptor", TOOLS.parent / "job_description.json", "--llama-source", source,
        "--linux-archive", work / "runtime.tgz", "--out", destination, *(["--preflight"] if preflight else []),
    ], check=True)
    if not preflight:
        print(f'Use this folder with the evaluator: --artifact "{destination}"')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Local scratch directory outside the repository")
    parser.add_argument("--preflight", action="store_true", help="Check the tokenizer without fetching the base weights")
    args = parser.parse_args()
    try:
        prepare(args.work.resolve(), args.preflight)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
