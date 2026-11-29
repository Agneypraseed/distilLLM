"""Exercise the selected model's local handover contract with stubbed inference."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from handover import generate, printable, read_batch, run_batch


def response(text, sources, finish="stop"):
    content = json.dumps({"paragraphs": [{"text": text, "sources": sources}]})
    return {"choices": [{"finish_reason": finish, "message": {"content": content}}]}


class Server:
    def __init__(self, *outputs, tokens=370):
        self.outputs = iter(outputs)
        self.tokens = tokens
        self.completions = []

    def json(self, path, timeout, data, **_):
        if path.endswith("/input_tokens"):
            return 200, {"input_tokens": self.tokens}
        self.completions.append(deepcopy(data))
        return 200, next(self.outputs)


class HandoverTests(TestCase):
    def generate(self, server, note, *, nfc=False):
        return generate(server, "verified-local", "Frozen task prompt", note, 4096, 10, normalize_nfc=nfc)

    def test_outputs_cited_paragraph_using_frozen_task_and_preserving_evidence(self):
        note = "Dizziness after cafe\u0301."
        server = Server(response("The patient described dizziness after café.", [1]))
        result = self.generate(server, note, nfc=True)
        self.assertEqual(result["report"]["paragraphs"][0]["evidence"], [note])
        self.assertIn(note, printable(result["report"]))
        self.assertTrue(result["normalized_for_inference"])
        sent = server.completions[0]
        self.assertEqual(sent["messages"][0]["content"], "Frozen task prompt")
        self.assertEqual(sent["messages"][1]["content"], "[1] Dizziness after café.")
        self.assertEqual(sent["model"], "verified-local")
        self.assertEqual(sent["tools"], [])
        self.assertEqual(result["attempts"][0]["system_content_sha256"],
                         sha256(sent["messages"][0]["content"].encode("utf-8")).hexdigest())
        self.assertEqual(result["attempts"][0]["user_content_sha256"],
                         sha256(sent["messages"][1]["content"].encode("utf-8")).hexdigest())

    def test_one_revision_preserves_source_and_shows_review_when_needed(self):
        note = "Patient remembers taking the dose. Nurse says the medication was not given."
        phrasing = response("The accounts conflict about the dose.", [1, 2])
        server = Server(phrasing, phrasing)
        result = self.generate(server, note)
        self.assertEqual(len(result["attempts"]), 2)
        first, second = server.completions
        self.assertEqual(first["messages"][1], second["messages"][1])
        self.assertIn("App review note", printable(result["report"]))
        self.assertNotEqual(first["messages"][0], second["messages"][0])
        first_evidence, revised_evidence = result["attempts"]
        self.assertEqual(first_evidence["user_content_sha256"], revised_evidence["user_content_sha256"])
        self.assertNotEqual(first_evidence["system_content_sha256"], revised_evidence["system_content_sha256"])

    def test_length_bad_citation_and_wrong_value_are_reported_without_retry(self):
        note = "Pulse 96/min, recorded by the nurse."
        examples = (
            (response("Pulse 96/min.", [1], finish="length"), "output limit"),
            (response("Pulse 96/min.", [2]), "Invalid evidence reference"),
            (response("Pulse 98/min.", [1]), "Unmatched numerical finding"),
        )
        for raw, message in examples:
            with self.subTest(reason=message):
                server = Server(raw)
                result = self.generate(server, note)
                self.assertIsNone(result["report"])
                self.assertIn(message, result["error"])
                self.assertEqual(len(server.completions), 1)

    def test_context_overflow_never_requests_completion(self):
        server = Server(tokens=3500)
        result = self.generate(server, "Isolated trial note.")
        self.assertIn("context", result["error"])
        self.assertEqual(server.completions, [])

    def test_external_batch_is_hash_bound_and_retains_failure_rows(self):
        source = {"case_id": "fictional-01", "source_type": "fixture", "note": "Recorded pulse 96/min."}
        digest = sha256(source["note"].encode()).hexdigest()
        data = (json.dumps({**source, "note_sha256": digest, "provenance": "private-source"}) + "\n").encode()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cases, output = root / "cases.jsonl", root / "predictions.jsonl"
            cases.write_bytes(data)
            batch_sha = sha256(data).hexdigest()
            rows, actual_sha = read_batch(cases, batch_sha)
            with self.assertRaisesRegex(ValueError, "frozen checksum"):
                read_batch(cases, "0" * 64)
            manifest = {"distil_job_id": "stub", "model": {"sha256": "weights"}, "job_description_sha256": "prompt"}
            server = Server(response("Pulse 98/min.", [1]))
            self.assertEqual(run_batch(output, manifest, actual_sha, rows, lambda note: self.generate(server, note)), 1)
            row = json.loads(output.read_bytes())
            self.assertEqual(row["status"], "failed")
            self.assertEqual(row["note_sha256"], digest)
            self.assertNotIn("note", row)
            self.assertNotIn("provenance", row)
            self.assertIn("98", row["attempts"][0]["content"])
            summary = json.loads(output.with_suffix(".jsonl.summary.json").read_bytes())
            self.assertEqual(summary["input_sha256"], batch_sha)
            self.assertEqual(summary["output_sha256"], sha256(output.read_bytes()).hexdigest())
