import importlib.util
import json
from pathlib import Path
import unittest


MODULE = Path(__file__).resolve().parents[1] / "narrative.py"
spec = importlib.util.spec_from_file_location("narrative_under_test", MODULE)
narrative = importlib.util.module_from_spec(spec)
spec.loader.exec_module(narrative)


def completion(text, refs):
    content = json.dumps({"paragraphs": [{"text": text, "sources": refs}]})
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


class NarrativeTests(unittest.TestCase):
    def test_preserves_model_prose_and_verbatim_source_excerpts(self):
        note = "Temperature 38.1 C. BP 108/68. Report pending."
        payload, spans = narrative.request_for_note(note)
        self.assertEqual(spans, ["Temperature 38.1 C.", "BP 108/68.", "Report pending."])
        self.assertEqual(payload["tools"], [])
        self.assertIn("[2] BP 108/68.", payload["messages"][1]["content"])
        prose = "Blood pressure was 108/68 and the temperature was 38.1 C."
        result = narrative.format_response(completion(prose, [2, 1]), spans)
        self.assertEqual(result["text"], prose)
        self.assertEqual(result["paragraphs"][0]["evidence"], [spans[1], spans[0]])

    def test_missing_evidence_or_changed_measurement_fails(self):
        for text, refs in [("A result is pending.", []), ("A result is pending.", [0]),
                           ("A result is pending.", [True]), ("The pulse was 114.", [1])]:
            with self.subTest(text=text, refs=refs), self.assertRaises(ValueError):
                narrative.format_response(completion(text, refs), ["Pulse 104."])

    def test_denies_a_partial_generation(self):
        reply = completion("The investigation is pending.", [1])
        reply["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            narrative.format_response(reply, ["Investigation pending."])

    def test_ambiguous_source_relationship_requests_one_reviewed_draft(self):
        note = ["The summary lists the dose as given.", "The administration record lists the dose as held."]
        result = completion("The two records disagree about the dose.", [1, 2])
        with self.assertRaises(narrative.NeedsRevision):
            narrative.format_response(result, note)
        checked = narrative.format_response(result, note, review_relationships=True)
        self.assertIn("review", checked["paragraphs"][0])
        self.assertEqual(checked["text"], "The two records disagree about the dose.")
        with self.assertRaises(ValueError):
            narrative.format_response(completion("The dose was 30 mg.", [1, 2]), note, review_relationships=True)

    def test_new_training_seeds_match_the_runtime_envelope(self):
        path = narrative.DESCRIPTOR.parent / "train.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            source, target = row["messages"]
            self.assertEqual([source["role"], target["role"]], ["user", "assistant"])
            spans = [line.split("] ", 1)[1] for line in source["content"].splitlines()]
            result = narrative.format_response(
                {"choices": [{"finish_reason": "stop", "message": target}]}, spans)
            self.assertTrue(result["text"])
