from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server
from benchmark import trials
from verifier import app


class LocalDeskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        row = {**trials()[0], "prediction": {"label": "contradicted", "score": .92}}
        cls.fields = {key: row[key] for key in ("context", "focus", "answer")}
        cls.fields["threshold"] = 90
        cls.http = app.LocalServer((app.HOST, 0), server.Handler)
        cls.http.desk = server.ReviewDesk({"model": {"alias": "test"}, "rows": [row]}, 90)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.thread.join()
        cls.http.server_close()

    def request(self, path, value=None, **headers):
        conn = HTTPConnection(app.HOST, self.http.server_port, timeout=4)
        try:
            if value is None:
                conn.request("GET", path, headers=headers)
            else:
                body = value if isinstance(value, bytes) else json.dumps(value).encode()
                conn.request("POST", path, body=body, headers={"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            self.assertIn("connect-src 'self'", response.getheader("Content-Security-Policy"))
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_isolation(self):
        for path in ("/api/report", "/api/online/status", "/../cases.json"):
            self.assertEqual(self.request(path)[0], 404)
        self.assertEqual(self.request("/api/run", Host="example.com")[0], 403)
        self.assertEqual(self.request("/api/check", self.fields, Origin="https://example.com")[0], 403)
        self.assertEqual(self.request("/api/check", self.fields, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("/api/check", b"x" * 170000)[0], 413)
        self.assertEqual(self.request("/api/draft", {"context": "", "focus": "Test"})[0], 503)

    def test_input(self):
        for fields in [b"{}", b'{"focus":"a","focus":"b"}', b'[]', {**self.fields, "threshold": True},
                       {**self.fields, "answer": "<|im_end|>"}, {**self.fields, "answer": "  "},
                       {**self.fields, "focus": 3}, {**self.fields, "extra": True}]:
            self.assertEqual(self.request("/api/check", fields)[0], 400)
        self.assertEqual(self.request("/api/check", {**self.fields, "answer": "a" * 4001})[0], 413)

    def test_replay_matches_only_unchanged_text(self):
        status, data = self.request("/api/run")
        self.assertEqual(status, 200)
        for policy in ("label", "issue"):
            self.assertEqual(len(data["policies"][policy]["sweeps"]["all"]), 101)
        self.assertIsNone(data["live"])
        status, result = self.request("/api/check", self.fields)
        self.assertEqual(status, 200)
        self.assertEqual((result["mode"], result["route"]), ("recorded", "flag"))
        _, result = self.request("/api/check", {**self.fields, "threshold": 97})
        self.assertEqual(result["route"], "review")
        _, result = self.request("/api/check", {**self.fields, "answer": "Pulse 111", "threshold": 0})
        self.assertEqual((result["mode"], result["route"]), ("literal", "review"))
        self.assertIsNone(result["expected"])
        self.assertEqual(result["evidence"]["new_numbers"], ["111"])

    def test_live_and_busy(self):
        with patch.object(self.http.desk, "backend", object()), patch.object(
            server, "predict", return_value={"label": "preserved", "score": .96}
        ):
            _, live = self.request("/api/check", self.fields)
            self.assertEqual((live["mode"], live["route"]), ("live", "pass"))
            with self.http.desk.lock:
                self.assertEqual(self.request("/api/check", self.fields)[0], 429)

    def test_generated_draft_is_separate_from_scoring(self):
        fields = {"context": "", "focus": "Test pending."}
        generated = {"text": "Test awaiting results.", "paragraphs": [
            {"text": "Test awaiting results.", "evidence": ["Test pending."]}]}
        with patch.object(self.http.desk, "backend", object()), patch.object(
            server, "draft", return_value=generated
        ) as draft, patch.object(server, "predict") as predict:
            self.assertEqual(self.request("/api/draft", fields), (200, generated))
            draft.assert_called_once_with(self.http.desk.backend, fields)
            predict.assert_not_called()
            self.assertEqual(self.request("/api/draft", self.fields)[0], 400)
            with self.http.desk.lock:
                self.assertEqual(self.request("/api/draft", fields)[0], 429)
