import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import (  # noqa: E402
    APP_HEADER, CHAT, CONTEXT_TOKENS, OUTPUT_TOKENS, SECTIONS, HandoverApp, HandoverHandler, backend_port,
    reopen_existing,
)


class StubBackend:
    context = CONTEXT_TOKENS

    def __init__(self):
        self.calls = []
        self.tokens = 640
        self.finish_reason = "stop"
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
        return {"choices": [{
            "finish_reason": self.finish_reason,
            "message": {"content": json.dumps(self.report)},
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
        self.server = SimpleNamespace(app=HandoverApp(self.backend, "fixed system prompt"), server_port=8320)

    def request(self, method, path, body=None, media="application/json", host="127.0.0.1:8320", origin=None):
        headers = [f"{method} {path} HTTP/1.1", f"Host: {host}"]
        if origin is not None:
            headers.append(f"Origin: {origin}")
        if body is not None:
            headers.extend((f"Content-Type: {media}", f"Content-Length: {len(body)}"))
        request = "\r\n".join(headers).encode() + b"\r\n\r\n" + (body or b"")
        handler = MemoryHandler(request, ("127.0.0.1", 10001), self.server)
        raw_headers, result = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
        status = int(raw_headers.split(b"\r\n", 1)[0].split()[1])
        return status, json.loads(result)

    def post_note(self, note, **kwargs):
        return self.request("POST", "/api/handover", json.dumps({"note": note}).encode(), **kwargs)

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
            self.assertTrue(reopen_existing(8320, no_browser=False))
            response.getheader.assert_called_with(APP_HEADER)
            open_browser.assert_called_once_with("http://127.0.0.1:8320/")


if __name__ == "__main__":
    unittest.main()
