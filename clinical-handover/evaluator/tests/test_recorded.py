"""Cross-check the portable reference run against the current data, prompt and CLI."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import benchmark
import run
import verifier


class RecordedRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = run.load_run(run.REFERENCE)

    def test_artifact_and_prompt(self):
        model = self.saved["model"]
        self.assertEqual(model["alias"], "Qwen3.5-4B-3000-Q4_K_M")
        self.assertEqual(model["gguf_sha256"], "4bd26fd039eb02f02026780246ce2b7568f3987f145574d5bd0c0425a52d7ef7")
        self.assertEqual(model["template_sha256"], "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715")
        blank = dict(context="", focus="", answer="")
        request = verifier.request_for(blank, model["alias"], batch=True)
        self.assertEqual(model["request_sha256"], benchmark.digest(request))
        self.assertEqual(model["runtime"], verifier.app.NATIVE_BUILD)
        self.assertEqual(model["labels"], verifier.CODES)

    def test_trials_have_all_their_scores(self):
        self.assertEqual(self.saved["split"], "all")
        self.assertEqual(len(self.saved["rows"]), 250)
        for row in self.saved["rows"]:
            result = row["prediction"]
            self.assertEqual(benchmark.winner(result["scores"]), result)

    def test_evaluation_report(self):
        output = StringIO()
        with patch.object(sys, "argv", ["run.py", "report", "--split", "evaluation", "--threshold", "90"]):
            with redirect_stdout(output):
                run.main()
        report = json.loads(output.getvalue())
        metrics = report["metrics"]
        self.assertEqual(metrics["total"], 150)
        self.assertEqual(metrics["defective"], 120)
        self.assertEqual(metrics["exact"], 101)
        self.assertEqual((metrics["pass"], metrics["flag"], metrics["review"]), (19, 6, 125))
        self.assertEqual((metrics["missed"], metrics["false_flags"]), (1, 0))
        self.assertEqual(report["threshold"], 90)
        self.assertEqual(report["split"], "evaluation")
        self.assertEqual(len(report["sweep"]), 101)
        self.assertEqual(metrics["missed"], report["sweep"][90]["missed"])
        for label in benchmark.LABELS:
            row = report["by_label"][label]
            self.assertEqual(row["total"], 30)
            self.assertEqual(row["pass"] + row["flag"] + row["review"], row["total"])
            self.assertEqual(row["exact"], metrics["confusion_matrix"][label].get(label, 0))

    def test_exploratory_comparison_keeps_the_same_predictions(self):
        rows = [r for r in self.saved["rows"] if r["split"] == "evaluation"]
        report = benchmark.report(rows, 90, "issue")
        metrics = report["metrics"]
        self.assertEqual((metrics["pass"], metrics["flag"], metrics["review"]), (19, 89, 42))
        self.assertEqual((metrics["missed"], metrics["false_flags"]), (1, 1))
        self.assertEqual(metrics["automatic_decision_error_rate"], 2 / 108)
        self.assertEqual(metrics["confusion_matrix"], benchmark.metrics(rows, 90)["confusion_matrix"])
        self.assertEqual([r["id"] for r in rows if r["expected"] != "preserved"
                          and benchmark.route(r["prediction"], 90, "issue") == "pass"], ["3eec3fdb4931"])
