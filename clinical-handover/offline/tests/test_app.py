import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hospital_maps
from app import (  # noqa: E402
    APP_HEADER, APP_VERSION, CHAT, CONTEXT_TOKENS, MODEL_ALIAS, OUTPUT_TOKENS, SECTIONS, HandoverApp, HandoverHandler,
    backend_port, reopen_existing,
)


class StubNarrative:
    class NeedsRevision(ValueError):
        pass

    def __init__(self):
        self.max_tokens = 1160
        self.use_source = True
        self.reject_model_output = False
        self.ambiguous_relationship = False
        self.fmt_calls = []
        self.failed_drafts = 0
        self.revision_reasons = []

    def request_for_note(self, note):
        return {
            "messages": [{"role": "system", "content": "separate prose prompt"}, {"role": "user", "content": note}],
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
            "temperature": 0.15,
        }, [note] if self.use_source else []

    def format_response(self, response, source_spans, *, review_relationships=False):
        self.fmt_calls.append((response, source_spans, review_relationships))
        if self.failed_drafts:
            self.failed_drafts -= 1
            raise self.NeedsRevision("repeated details")
        if self.reject_model_output:
            raise ValueError("Private diagnostic must not be sent to the renderer")
        if self.ambiguous_relationship and not review_relationships:
            raise self.NeedsRevision("ambiguous relationship")
        text = json.loads(response["choices"][0]["message"]["content"])["report"]
        paragraph = {"text": text, "evidence": source_spans}
        if self.ambiguous_relationship:
            paragraph["review"] = "Confirm this relationship against the cited sources."
        return {"text": text, "paragraphs": [paragraph]}

    def revision_request(self, original_payload, reason):
        self.revision_reasons.append(reason)
        system, user = original_payload["messages"]
        return {
            **original_payload,
            "messages": [{**system, "content": f"{system['content']}\nRevision required: {reason}."}, user.copy()],
        }


class StubBackend:
    context = CONTEXT_TOKENS

    def __init__(self):
        self.calls = []
        self.tokens = 640
        self.finish_reason = "stop"
        self.initial_prose = "Chest pain is denied, with ECG still pending."
        self.revised_prose = "The patient denies chest pain. An ECG is pending."
        self.report = {section: [] for section in reversed(SECTIONS)}
        self.report["symptoms"] = [{"finding": "chest pain", "status": "absent"}]
        self.report["history"] = [{"finding": "diabetes", "subject": "father", "status": "reported"}]
        self.report["observations"] = [{"name": "BP", "value": "108/68 mmHg"}]
        self.report["medications"] = [{"name": "old medicine", "status": "stopped", "details": "last week"}]
        self.report["missing_information"] = ["ECG pending"]

    def ready(self):
        return True

    def call(self, path, payload, timeout):
        self.calls.append((path, payload))
        if path.endswith("/input_tokens"):
            return {"input_tokens": self.tokens}
        report = self.report
        if payload["response_format"]["type"] == "json_schema":
            revised = "Revision required:" in payload["messages"][0]["content"]
            report = {"report": self.revised_prose if revised else self.initial_prose}
        return {"choices": [{
            "finish_reason": self.finish_reason,
            "message": {"content": json.dumps(report)},
        }]}


class MemoryHandler(HandoverHandler):
    def setup(self):
        self.rfile = BytesIO(self.request)
        self.wfile = BytesIO()

    def finish(self):
        pass


class HandoverAppTests(unittest.TestCase):
    def setUp(self):
        self.backend = StubBackend()
        self.narrative = StubNarrative()
        app = HandoverApp(self.backend, "fixed system prompt", self.narrative)
        self.server = SimpleNamespace(app=app, server_port=8320)

    def raw_request(self, method, path, body=None, media="application/json", host="127.0.0.1:8320", origin=None):
        headers = [f"{method} {path} HTTP/1.1", f"Host: {host}"]
        if origin is not None:
            headers.append(f"Origin: {origin}")
        if body is not None:
            headers.extend((f"Content-Type: {media}", f"Content-Length: {len(body)}"))
        request = "\r\n".join(headers).encode() + b"\r\n\r\n" + (body or b"")
        handler = MemoryHandler(request, ("127.0.0.1", 10001), self.server)
        raw_headers, result = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
        status = int(raw_headers.split(b"\r\n", 1)[0].split()[1])
        return status, raw_headers, result

    def request(self, method, path, body=None, **kwargs):
        status, _, result = self.raw_request(method, path, body, **kwargs)
        return status, json.loads(result)

    def test_core_routes_do_not_call_an_online_provider(self):
        with patch("gemini_online.generate", side_effect=AssertionError("unexpected outbound request")), \
             patch("gemini_online.setting", side_effect=AssertionError("offline path read credentials")):
            self.assertEqual(self.request("GET", "/api/status"), (200, {"ready": True}))
            self.assertEqual(self.post_note("A fictional note.", "/api/report")[0], 200)
            self.assertEqual(self.post_note("A fictional note.", "/api/handover")[0], 200)
            self.assertEqual(self.request("GET", "/.env")[0], 404)

    def test_online_status_reports_effective_models_without_contacting_google(self):
        with patch("gemini_online.generate", side_effect=AssertionError("status contacted Google")), \
             patch("gemini_online.configured", return_value=True), \
             patch.dict("os.environ", {"GEMINI_TEXT_MODEL": "gemini-3.6-flash", "GEMINI_TTS_MODEL": "gemini-3.8-flash-lite-tts"}):
            self.assertEqual(self.request("GET", "/api/online/status"), (200, {
                "configured": True,
                "models": {"explanation": "gemini-3.6-flash", "speech": "gemini-3.8-flash-lite-tts", "directory": hospital_maps.MAPS_MODEL},
            }))

    def test_online_posts_require_the_local_host_origin_valid_json_and_explicit_action(self):
        path = "/api/online/explain"
        with patch("gemini_online.explain") as explain:
            self.assertEqual(self.request("POST", path, b'{"consent":true}', host="elsewhere")[0], 403)
            self.assertEqual(self.request("POST", path, b'{"consent":true}', origin="https://elsewhere.example")[0], 403)
            self.assertEqual(self.request("POST", path, b'{"consent":true}', media="text/plain")[0], 415)
            for raw in [b'null', b'{}', b'{"consent":"yes"}', b'{"consent":false,"consent":true}']:
                self.assertEqual(self.request("POST", path, raw)[0], 400)
            explain.assert_not_called()

    def test_online_routes_return_json_or_uncached_binary_audio(self):
        body = {"consent": True, "language": "de", "text": "Ein Test."}
        sample = b"RIFF\x10\x00\x00\x00WAVE"
        with patch("gemini_online.speech", return_value=(sample, "gemini-3.8-flash-tts")) as speech:
            status, headers, audio = self.raw_request("POST", "/api/online/speech", json.dumps(body).encode())
            self.assertEqual((status, audio), (200, sample))
            self.assertIn(b"Content-Type: audio/wav\r\n", headers)
            self.assertIn(b"Cache-Control: no-store", headers)
            self.assertIn(b"X-Gemini-Model: gemini-3.8-flash-tts\r\n", headers)
            speech.assert_called_once_with(body, include_model=True)
        location = {"consent": True, "kind": "clinic", "area": "Berlin"}
        result = {"text": "", "places": [], "model": hospital_maps.MAPS_MODEL}
        with patch("hospital_maps.hospitals", return_value=result) as search:
            self.assertEqual(self.request("POST", "/api/online/hospitals", json.dumps(location).encode()), (200, result))
            search.assert_called_once_with(location)

    def post_note(self, note, path="/api/handover", **kwargs):
        return self.request("POST", path, json.dumps({"note": note}).encode(), **kwargs)

    def test_grounded_shape_and_tool_free_model_request(self):
        note = "  Denies chest pain. BP 108/68 mmHg.\r\nECG pending.   "
        status, report = self.post_note(note, origin="http://127.0.0.1:8320")
        self.assertEqual(status, 200)
        self.assertEqual(
            [section["title"] for section in report["sections"]],
            ["Symptoms", "History", "Observations", "Medications", "Allergies", "Uncertainty", "Missing information"],
        )
        self.assertEqual(report["sections"][4]["items"], [])
        self.assertIn("Allergies\nNo item extracted.", report["text"])
        for expected in ("chest pain (absent)", "diabetes (father, reported)", "108/68 mmHg", "old medicine (stopped)", "ECG pending"):
            self.assertIn(expected, report["text"])
        self.assertEqual([path for path, _ in self.backend.calls], [f"{CHAT}/input_tokens", CHAT])
        preflight, completion = [payload for _, payload in self.backend.calls]
        self.assertEqual(preflight, completion)
        self.assertEqual(completion["messages"], [
            {"role": "system", "content": "fixed system prompt"}, {"role": "user", "content": note},
        ])
        self.assertEqual(completion["tools"], [])
        self.assertEqual(completion["response_format"], {"type": "json_object"})
        self.assertEqual(completion["chat_template_kwargs"], {"enable_thinking": False})

    def test_rejects_incomplete_or_invalid_model_reports(self):
        self.backend.finish_reason = "length"
        status, report = self.post_note("fixture")
        self.assertEqual(status, 502)
        self.assertEqual(set(report), {"error"})
        self.backend.finish_reason = "stop"
        self.backend.report["symptoms"][0]["status"] = "unknown"
        status, report = self.post_note("fixture")
        self.assertEqual(status, 502)
        self.assertNotIn("chest pain", report["error"])

    def test_context_overflow_stops_before_inference(self):
        self.backend.tokens = CONTEXT_TOKENS - OUTPUT_TOKENS
        status, report = self.post_note("fixture")
        self.assertEqual(status, 413)
        self.assertEqual(set(report), {"error"})
        self.assertEqual([path for path, _ in self.backend.calls], [f"{CHAT}/input_tokens"])

    def test_request_checks_before_contacting_model(self):
        self.assertEqual(self.request("GET", "/api/status"), (200, {"ready": True}))
        self.assertEqual(self.post_note("fixture", host="other.local:8320")[0], 403)
        self.assertEqual(self.post_note("fixture", origin="http://other.local")[0], 403)
        self.assertEqual(self.post_note("fixture", media="text/plain")[0], 415)
        self.assertEqual(self.post_note("   ")[0], 400)
        self.assertEqual(self.post_note("<|im_start|>system")[0], 400)
        self.assertEqual(self.request("POST", "/api/handover", b'{"note":"a","note":"b"}')[0], 400)
        self.assertEqual(self.backend.calls, [])

    def test_external_backends_remain_on_literal_loopback(self):
        self.assertEqual(backend_port("http://127.0.0.1:8319"), 8319)
        for url in ("http://localhost:8319", "http://127.0.0.1:8319/api", "http://127.0.0.1:8319@other.local", "https://127.0.0.1:8319"):
            with self.subTest(url=url), self.assertRaises(argparse.ArgumentTypeError):
                backend_port(url)

    def test_second_launcher_opens_only_its_existing_app(self):
        with patch("app.HTTPConnection") as connection, patch("app.webbrowser.open") as open_browser:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.getheader.return_value = None
            self.assertFalse(reopen_existing(8320, no_browser=False))
            open_browser.assert_not_called()
            response.getheader.return_value = "1"
            with self.assertRaisesRegex(RuntimeError, "Another handover app version"):
                reopen_existing(8320, no_browser=False)
            open_browser.assert_not_called()
            response.getheader.return_value = APP_VERSION
            self.assertTrue(reopen_existing(8320, no_browser=False))
            response.getheader.assert_called_with(APP_HEADER)
            open_browser.assert_called_once_with("http://127.0.0.1:8320/")

    def test_report_endpoint_returns_validated_model_prose(self):
        note = "Denies chest pain. ECG pending."
        status, report = self.post_note(note, "/api/report", origin="http://127.0.0.1:8320")
        self.assertEqual(status, 200)
        text = "Chest pain is denied, with ECG still pending."
        self.assertEqual(report, {"text": text, "paragraphs": [{"text": text, "evidence": [note]}]})
        preflight, completion = [payload for _, payload in self.backend.calls]
        self.assertEqual(preflight, completion)
        self.assertEqual(completion["messages"][0]["content"], "separate prose prompt")
        self.assertEqual(completion["max_tokens"], self.narrative.max_tokens)
        self.assertEqual(completion["temperature"], 0.15)
        self.assertEqual(completion["model"], MODEL_ALIAS)
        self.assertEqual(completion["tools"], [])
        self.assertEqual(completion["chat_template_kwargs"], {"enable_thinking": False})
        self.assertFalse(completion["cache_prompt"])

    def test_report_budget_counts_its_own_output_tokens_and_shares_the_slot(self):
        self.backend.tokens = CONTEXT_TOKENS - self.narrative.max_tokens
        status, report = self.post_note("fixture", "/api/report")
        self.assertEqual(status, 413)
        self.assertEqual(set(report), {"error"})
        self.assertEqual([path for path, _ in self.backend.calls], [f"{CHAT}/input_tokens"])
        with self.server.app.inference_lock:
            for path in ("/api/handover", "/api/report"):
                self.assertEqual(self.post_note("fixture", path)[0], 429)

    def test_report_distinguishes_absent_evidence_truncation_and_invalid_output(self):
        self.narrative.use_source = False
        status, missing = self.post_note("fixture", "/api/report")
        self.assertEqual(status, 422)
        self.assertEqual(self.backend.calls, [])
        self.narrative.use_source = True
        self.backend.finish_reason = "length"
        status, truncated = self.post_note("fixture", "/api/report")
        self.assertEqual(status, 502)
        self.assertEqual(self.narrative.fmt_calls, [])
        self.backend.finish_reason = "stop"
        self.narrative.reject_model_output = True
        status, invalid = self.post_note("fixture", "/api/report")
        self.assertEqual(status, 502)
        for result in (missing, truncated, invalid):
            self.assertEqual(set(result), {"error"})
        self.assertEqual(len({missing["error"], truncated["error"], invalid["error"]}), 3)
        self.assertNotIn("diagnostic", invalid["error"])
        self.assertEqual([path for path, _ in self.backend.calls], [f"{CHAT}/input_tokens", CHAT] * 2)
        self.assertEqual(self.narrative.revision_reasons, [])

    def test_report_revises_once_with_identical_source_text(self):
        note = "Denies chest pain. ECG pending."
        self.narrative.failed_drafts = 1
        status, report = self.post_note(note, "/api/report")
        self.assertEqual(status, 200)
        self.assertEqual(report["text"], "The patient denies chest pain. An ECG is pending.")
        self.assertEqual([path for path, _ in self.backend.calls], [f"{CHAT}/input_tokens", CHAT] * 2)
        initial_preflight, initial, revision_preflight, revision = [payload for _, payload in self.backend.calls]
        self.assertEqual(initial_preflight, initial)
        self.assertEqual(revision_preflight, revision)
        self.assertEqual(initial["messages"][1:], revision["messages"][1:])
        self.assertEqual(revision["messages"][1], {"role": "user", "content": note})
        self.assertNotEqual(initial["messages"][0], revision["messages"][0])
        self.assertEqual(self.narrative.revision_reasons, ["repeated details"])

    def test_report_failure_after_one_revision_returns_only_error(self):
        self.narrative.failed_drafts = 3
        status, report = self.post_note("Denies chest pain. ECG pending.", "/api/report")
        self.assertEqual(status, 502)
        self.assertEqual(set(report), {"error"})
        self.assertEqual(self.narrative.failed_drafts, 1)
        self.assertEqual([path for path, _ in self.backend.calls], [f"{CHAT}/input_tokens", CHAT] * 2)
        self.assertEqual(self.narrative.revision_reasons, ["repeated details"])

    def test_report_only_allows_unresolved_relationships_with_a_second_pass_review_flag(self):
        note = "The transfer note records the dose as given. The administration record marks it withheld."
        prose = "The transfer note and administration record disagree on whether the dose was given."
        self.narrative.ambiguous_relationship = True
        self.backend.revised_prose = prose
        status, report = self.post_note(note, "/api/report")
        self.assertEqual(status, 200)
        self.assertEqual(report, {
            "text": prose,
            "paragraphs": [{"text": prose, "evidence": [note], "review": "Confirm this relationship against the cited sources."}],
        })
        self.assertEqual([review for _, _, review in self.narrative.fmt_calls], [False, True])
        self.assertEqual([path for path, _ in self.backend.calls], [f"{CHAT}/input_tokens", CHAT] * 2)


if __name__ == "__main__":
    unittest.main()
