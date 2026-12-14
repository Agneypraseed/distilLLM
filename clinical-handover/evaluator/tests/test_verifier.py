from argparse import Namespace
from contextlib import nullcontext
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run
import verifier as v


def completion():
    # The sampled token need not win. Decisions use the largest constrained probability.
    top = [{"token": t, "prob": p} for t, p in zip(v.CODES, [.02, .92, .01, .01, .04])]
    return {"choices": [{"message": {"content": "extra"}, "finish_reason": "length",
                         "logprobs": {"content": [{"token": "extra", "top_probs": top}]}}]}


class Backend:
    alias = "stub"
    context = 4096

    def call(self, endpoint, payload, timeout):
        if endpoint.endswith("/input_tokens"):
            return {"input_tokens": 130}
        return completion()


class VerifierTests(unittest.TestCase):
    def test_blind_request(self):
        row = dict(context="Case", focus="Pulse 74", answer="Pulse 75", expected="contradicted", id="secret")
        request = v.request_for(row, "stub")
        data = json.loads(request["messages"][-1]["content"])
        self.assertEqual(data, {"context": "Case", "focus": "Pulse 74", "answer": "Pulse 75"})
        self.assertFalse(request["cache_prompt"])
        self.assertEqual(request["max_tokens"], 1)
        result = v.predict(Backend(), row)
        self.assertEqual((result["label"], result["score"]), ("contradicted", .92))
        self.assertEqual(result["scores"]["preserved"], .02)

    def test_examples_are_outside_the_entire_benchmark(self):
        examples = {(context, focus, answer) for context, focus, answer, _ in v.EXAMPLES}
        self.assertEqual(len(examples), 5)
        self.assertEqual({word for *_, word in v.EXAMPLES}, set(v.CODES))
        for row in run.selected("all"):
            self.assertFalse(any(row["focus"] == focus or row["answer"] == answer
                                 for _, focus, answer in examples))
            messages = v.request_for(row, "stub")["messages"]
            self.assertEqual(json.loads(messages[-1]["content"]),
                             {key: row[key] for key in ("context", "focus", "answer")})
            self.assertNotIn(row["id"], json.dumps(messages))

    def test_fail_closed(self):
        original = completion()
        for value in (None, {}, {"choices": []}, {"choices": [None]}, {"choices": [original, original]}):
            self.assertIn("error", v.decision(value))
        for kind in ("missing", "unknown", "bad_number", "duplicate", "bad_mass", "wrong_token",
                     "tie", "extra", "refused", "truncated"):
            result = deepcopy(original)
            choice = result["choices"][0]
            options = choice["logprobs"]["content"][0]["top_probs"]
            if kind == "missing":
                options.pop()
            if kind == "unknown":
                options[0]["token"] = "F"
            if kind == "bad_number":
                options[2]["prob"] = float("nan")
            if kind == "duplicate":
                options[0]["token"] = "wrong"
            if kind == "bad_mass":
                options[0]["prob"] = .9
            if kind == "wrong_token":
                choice["message"]["content"] = "missing"
            if kind == "tie":
                options[0]["prob"] = options[1]["prob"] = .47
            if kind == "extra":
                choice["logprobs"]["content"].append({})
            if kind == "refused":
                choice["message"]["refusal"] = "declined"
            if kind == "truncated":
                choice["finish_reason"] = "error"
            with self.subTest(kind=kind):
                self.assertIn("error", v.decision(result))

    def test_request_overflow(self):
        backend = Backend()
        backend.context = 128
        self.assertIn("error", v.predict(backend, dict(context="ctx", focus="f", answer="a")))


class ReplayTests(unittest.TestCase):
    def test_incomplete_distributions_are_not_replayed_as_results(self):
        run.validate_saved({"error": "failed"})
        with self.assertRaises(ValueError):
            run.validate_saved({"label": "preserved", "score": .99})

    def test_resume_rejects_an_extra_or_damaged_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.json"
            args = Namespace(resume=True, model=path, out=path, split="development")
            model = {"alias": "test"}
            rows = run.selected(args.split)
            meta = {"format": run.FORMAT, "model": model, "split": args.split, "trials_sha256": run.digest(rows)}
            records = [{"id": r["id"], "prediction": {"error": "failed"}} for r in rows]
            progress = path.with_suffix(".json.progress")
            with patch.object(run, "provenance", return_value=model), patch.object(run, "local_model") as start:
                for bad in ([{}], [records[1]], records + records[:1], ["broken"], [None]):
                    progress.write_text("".join(json.dumps(x) + "\n" for x in [meta, *bad]), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        run.measure(args)
                start.assert_not_called()
                self.assertFalse(path.exists())

    def test_run_resume_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.json"
            args = Namespace(resume=False, model=path, out=path, split="development")
            with (patch.object(run, "local_model", return_value=nullcontext(Backend())),
                  patch.object(run, "provenance", return_value={"alias": "test"}),
                  patch("sys.stdout", new=StringIO())):
                with patch.object(run, "predict", side_effect=[{"error": "failed"}, KeyboardInterrupt]):
                    with self.assertRaises(KeyboardInterrupt):
                        run.measure(args)
                self.assertFalse(path.exists())
                with self.assertRaises(ValueError):
                    run.measure(args)
                args.resume = True
                run.measure(args)
                with self.assertRaises(ValueError):
                    run.measure(args)
            data = run.load_run(path)
            self.assertEqual(len(data["rows"]), 100)
            self.assertEqual(data["rows"][0]["prediction"]["error"], "failed")
            self.assertEqual(data["rows"][1]["prediction"]["label"], "contradicted")
            obj = json.loads(path.read_bytes())
            for key, value in [("trials_sha256", "bad"), ("predictions", {}), ("model", {}), ("split", "all")]:
                path.write_text(json.dumps({**obj, key: value}))
                with self.assertRaises(ValueError):
                    run.load_run(path)
