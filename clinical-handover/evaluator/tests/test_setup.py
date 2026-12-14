from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prepare_linux as build
import verifier


def checksum(data):
    return hashlib.sha256(data).hexdigest()


class BuildTests(unittest.TestCase):
    def test_only_verified_downloads_are_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input"
            data = b"official file"
            url = "https://example.invalid/input"

            def copy(command, check):
                self.assertIn("--fail", command)
                self.assertTrue(check)
                command[-2].write_bytes(data)

            with patch.object(build.subprocess, "run", side_effect=copy) as download:
                with self.assertRaises(ValueError):
                    build.fetch(url, path, len(data), "0" * 64)
                self.assertFalse(path.exists())
                build.fetch(url, path, len(data), checksum(data))
                build.fetch(url, path, len(data), checksum(data))
                self.assertEqual(download.call_count, 2)
                path.write_bytes(b"modified file")
                with self.assertRaises(ValueError):
                    build.fetch(url, path, len(data), checksum(data))
                self.assertEqual(path.read_bytes(), b"modified file")
                self.assertEqual(download.call_count, 2)

    def test_linux_build_rejects_unverified_runtime_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "runtime.tgz"
            archive.write_bytes(b"untrusted")
            target = Path(tmp) / "output"
            with self.assertRaises(ValueError):
                build.export.extract_linux_runtime(archive, target)
            self.assertFalse(target.exists())

    def test_windows_space_check_is_unchanged(self):
        size = 9_319_828_096
        self.assertEqual(build.export.scratch_bytes(size, linux=False), int(size * 3.1) + 2 * 1024**3)
        self.assertGreater(build.export.scratch_bytes(size, linux=True), 20 * 1024**3)


class ConfigureTests(unittest.TestCase):
    def args(self, *values):
        parser = ArgumentParser()
        verifier.model_args(parser)
        return parser.parse_args(values)

    def test_replay_does_not_silently_replace_a_live_request(self):
        replay = self.args()
        verifier.configure_model(replay)
        self.assertIsNone(replay.model)
        for option in ("--runtime", "--alias", "--chat-template"):
            with self.assertRaises(ValueError):
                verifier.configure_model(self.args(option, "example"))

    def test_pinned_export_is_checked_before_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = folder / "narrative-Q4_K_M.gguf"
            template = folder / "adapter" / "chat_template.jinja"
            template.parent.mkdir()
            task = folder / "job_description.json"
            runtime = folder / "runtime/llama-b11669/llama-server"
            runtime.parent.mkdir(parents=True)
            model.write_bytes(b"test gguf")
            template.write_bytes(b"test template")
            task.write_bytes(verifier.narrative.DESCRIPTOR.read_bytes())
            runtime.write_bytes(b"test binary")
            receipt = json.loads((build.ROOT.parent / "research-writeup/narrative-study/results/scale-checkpoint.json").read_bytes())
            manifest = {
                "model": {"filename": model.name, "bytes": model.stat().st_size, "sha256": checksum(model.read_bytes()),
                          "quantization": "Q4_K_M"},
                "runtime": {"files": {"llama-server": {"sha256": checksum(runtime.read_bytes())}}},
                "tokenizer_final": {"template_sha256": checksum(template.read_bytes())},
                "job_description_sha256": checksum(task.read_bytes()),
                "distil_job_id": receipt["distil_job"],
                "checkpoint_archive_sha256": receipt["archive"]["sha256"],
            }
            (folder / "export-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            args = self.args("--artifact", str(folder))
            verifier.configure_model(args)
            self.assertEqual(args.model, model.resolve())
            self.assertEqual(args.chat_template, template.resolve())
            self.assertEqual(args.alias, "Qwen3.5-4B-3000-Q4_K_M")
            with self.assertRaises(ValueError):
                verifier.configure_model(self.args("--artifact", str(folder), "--chat-template", "other"))
            for path in (model, task, template):
                original = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    verifier.configure_model(self.args("--artifact", str(folder)))
                path.write_bytes(original)
