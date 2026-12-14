from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import benchmark as b


class Cases(unittest.TestCase):
    def test_expansion(self):
        rows = b.trials()
        self.assertEqual(len(rows), 250)
        self.assertEqual(rows, b.trials())
        self.assertEqual(len(set(r["id"] for r in rows)), 250)
        self.assertEqual(len({r["answer"] for r in rows}), 250)
        self.assertEqual(len({r["context"] for r in rows}), 50)
        self.assertEqual(len({r["focus"] for r in rows}), 50)
        sources = {r["source"] for r in rows}
        self.assertEqual(len(sources), 50)
        self.assertEqual(len({r["title"] for r in rows}), 50)
        for key in sources:
            group = [r for r in rows if r["source"] == key]
            self.assertEqual(Counter(r["expected"] for r in group), Counter(b.LABELS))
            self.assertEqual(len({r["answer"] for r in group}), 5)
            self.assertEqual(len({r["split"] for r in group}), 1)
        self.assertEqual(Counter(r["split"] for r in rows), dict(development=100, evaluation=150))

    def test_evidence(self):
        notes = b.source_notes()
        for case in b.load_cases():
            for field in ("context", "focus"):
                self.assertIn(case[field], notes[case["source"]])

    def test_teaching_points_are_literal_excerpts(self):
        cues = b.feedback_index()
        for row in b.trials():
            label = row["expected"]
            if label == "preserved":
                continue
            text = row["focus"] if label in ("omitted", "partial") else row["answer"]
            self.assertIn(cues[row["source"]][label], text)
            self.assertNotIn("missing_detail", row)
            self.assertNotIn("conflicting_words", row)


class Decisions(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"expected": "preserved", "prediction": {"label": "preserved", "score": .90}},
            {"expected": "contradicted", "prediction": {"label": "preserved", "score": .75}},
            {"expected": "partial", "prediction": {"label": "omitted", "score": .94}},
            {"expected": "preserved", "prediction": {"label": "unsupported", "score": .95}},
            {"expected": "unsupported", "prediction": {"error": "parse failure"}},
        ]

    def test_boundary_and_missing(self):
        self.assertEqual(b.route(self.rows[0]["prediction"], 90), "pass")
        self.assertEqual(b.route(self.rows[1]["prediction"], 90), "review")
        self.assertEqual(b.route(self.rows[2]["prediction"], 90), "flag")
        self.assertEqual(b.route(self.rows[-1]["prediction"], 0), "review")
        for t in (1.3, True, 101, -1):
            with self.assertRaises(ValueError):
                b.route(self.rows[0]["prediction"], t)
        for s in (-.001, 1.01, float("nan"), True, "0.95"):
            with self.assertRaises(ValueError):
                b.route({"label": "preserved", "score": s}, 80)

    def test_wrong_category_and_unresolved_are_counted(self):
        stats = b.metrics(self.rows, 75)
        self.assertEqual(stats["total"], 5)
        self.assertEqual(stats["missed"], 1)
        self.assertEqual(stats["deferred_errors"], 1)
        self.assertEqual(stats["miss_rate_among_passed"], .5)
        self.assertEqual(stats["caught"], 1)
        self.assertEqual(stats["false_flags"], 1)
        self.assertEqual(stats["wrong_label"], 3)
        self.assertEqual(stats["automatic_label_error_rate"], .75)
        self.assertEqual(stats["exact_label_accuracy"], .2)
        self.assertEqual(stats["confusion_matrix"]["unsupported"]["unresolved"], 1)

    def test_scores_must_match_the_recorded_winner(self):
        scores = dict(zip(b.LABELS, [.75, .1, .07, .04, .04]))
        result = b.winner(scores)
        b.check_prediction(result)
        self.assertEqual(result["label"], "preserved")
        for change in ({"score": .72}, {"label": "omitted"}, {"scores": {}},
                       {"scores": {**scores, "extra": 0}}):
            with self.assertRaises(ValueError):
                b.check_prediction({**result, **change})

    def test_grouped_decision_can_be_clear_when_the_category_is_not(self):
        prediction = b.winner(dict(zip(b.LABELS, [.08, .42, .20, .15, .15])))
        self.assertEqual(b.route(prediction, 90), "review")
        self.assertEqual(b.route(prediction, 90, "issue"), "flag")
        self.assertEqual(b.route(prediction, 93, "issue"), "review")
        close = b.winner(dict(zip(b.LABELS, [.40, .25, .15, .12, .08])))
        self.assertEqual(b.route(close, 50, "issue"), "flag")
        self.assertEqual(b.route(close, 50, "label"), "review")
        tied = b.winner(dict(zip(b.LABELS, [.5, .2, .15, .1, .05])))
        self.assertEqual(b.route(tied, 0, "issue"), "review")
        self.assertEqual(b.route({"label": "partial", "score": .96}, 0, "issue"), "review")
        self.assertEqual(b.route({"error": "failed"}, 0, "issue"), "review")
        with self.assertRaises(ValueError):
            b.route(prediction, 90, "unknown")

    def test_sweep(self):
        sweep = b.report(self.rows, 90)["sweep"]
        self.assertEqual(len(sweep), 101)
        self.assertIsNone(sweep[-1]["miss_rate_among_passed"])
        self.assertIsNone(sweep[-1]["automatic_label_error_rate"])
        for t, row in enumerate(sweep):
            self.assertEqual(t, row["threshold"])
            self.assertEqual(row["review"] + row["flag"] + row["pass"], len(self.rows))
            self.assertEqual(row["missed"] + row["deferred_errors"] + row["caught"], row["defective"])
            if t:
                self.assertGreaterEqual(row["review"], sweep[t-1]["review"])
                self.assertLessEqual(row["missed"], sweep[t-1]["missed"])
