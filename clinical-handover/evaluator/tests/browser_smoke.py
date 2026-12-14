"""Optional browser test. The app and its unit tests use only the standard library."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import threading
import unittest

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run
import server
from benchmark import DEFAULT_THRESHOLD, metrics, report as summarize
from verifier import app


class BrowserSmoke(unittest.TestCase):
    def test_workspace(self):
        benchmark = run.load_run(snapshot)
        self.assertEqual(len(benchmark["rows"]), 250)
        http = app.LocalServer((app.HOST, 0), server.Handler)
        self.addCleanup(http.server_close)
        http.desk = server.ReviewDesk(benchmark, DEFAULT_THRESHOLD)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(http.shutdown)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
            page = browser.new_page(viewport={"width": 1366, "height": 900})
            errors = []
            requests = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("request", lambda req: requests.append(req.url))
            origin = f"http://{app.HOST}:{http.server_port}/"
            page.goto(origin)
            find = page.locator
            expect(find("#mode")).to_have_text("Offline replay")
            expect(find("#plot path")).to_have_count(2)
            tests = [("all", benchmark["rows"])]
            for split in ("development", "evaluation"):
                tests.append((split, [r for r in benchmark["rows"] if r["split"] == split]))
            for split, rows in tests:
                find("#split").select_option(split)
                for policy in ("issue", "label"):
                    find("#policy").select_option(policy)
                    for cutoff in (0, 70, 90, 100):
                        find("#threshold").fill(str(cutoff))
                        counts = metrics(rows, cutoff, policy)
                        for key in ("pass", "flag", "review"):
                            expect(find("#n-" + key)).to_have_text(str(counts[key]))
                        expect(find("#missed")).to_have_text(str(counts["missed"]))
                        expect(find("#queue-count")).to_have_text(str(counts["review"]))
            find("#policy").select_option("issue")
            find("#threshold").fill("90")
            find("#route").select_option("miss")
            find("#results button").first.click()
            expect(find("#detail-body")).to_contain_text("Exploratory route")
            page.keyboard.press("Escape")
            find("#route").select_option("all")
            find("#policy").select_option("label")
            find("#threshold").fill("100")
            find("#split").select_option("all")
            find(".breakdown summary").click()
            expect(find("#breakdown button")).to_have_count(5)
            find("#breakdown button").first.click()
            expect(find("#page-stats")).to_contain_text("of 50 answers")
            find("#label").select_option("all")
            find("#next").click()
            expect(find("#page-stats")).to_contain_text("11–20")
            find("#prev").click()
            find("#search").fill("Wrist injury")
            expect(find("#results tr")).to_have_count(5)
            find("#label").select_option("partial")
            expect(find("#results tr")).to_have_count(1)
            find("#results button").click()
            expect(find("#detail-body")).to_contain_text("One faithful version")
            page.get_by_role("button", name="Try in checker").click()
            expect(find("#draft")).to_be_hidden()
            find("#submit").click()
            expect(find("#feedback")).to_contain_text("Recorded score")
            find("#answer").fill("New BP of 114/75 and a pulse of 42.")
            expect(find("#feedback")).to_be_empty()
            find("#submit").click()
            expect(find("#feedback")).to_contain_text("Literal checks only")
            expect(find("#feedback")).to_contain_text("114/75")
            expect(find("#feedback")).to_contain_text("For review")
            before = int(find("#queue-count").text_content())
            page.get_by_role("button", name="Add to review queue").click()
            expect(find("#queue-count")).to_have_text(str(before + 1))
            find("[data-tab=queue]").click()
            find("#submitted button").click()
            expect(find("#detail-body")).to_contain_text("114/75")
            expect(find("#detail-body")).not_to_contain_text("Model ·")
            find("#detail-body input[value=unsupported]").check()
            page.get_by_role("button", name="Save review").click()
            expect(find("#detail-body")).to_contain_text("Your review · Unsupported")
            expect(find("#queue-count")).to_have_text(str(before))
            page.keyboard.press("Escape")
            pending = int(find("#queue-count").text_content())
            self.assertGreater(pending, 0)
            find("#results button").first.click()
            expect(find("#detail-body")).not_to_contain_text("Reference ·")
            expect(find("#detail-body")).not_to_contain_text("Model ·")
            find("#detail-body input[value=partial]").check()
            page.get_by_role("button", name="Save review").click()
            expect(find("#detail-body")).to_contain_text("Reference ·")
            expect(find("#queue-count")).to_have_text(str(pending - 1))
            page.keyboard.press("Escape")
            find("#progress").select_option("done")
            expect(find("#results tr")).to_have_count(1)
            with page.expect_download() as downloaded:
                find("#export").click()
            report = json.loads(downloaded.value.path().read_bytes())
            self.assertEqual(report["threshold"], 100)
            self.assertEqual(len(report["rows"]), 250)
            self.assertEqual(sum(r["review"] == "partial" for r in report["rows"]), 1)
            self.assertNotIn("114/75", json.dumps(report))
            self.assertEqual(len(report["sweep"]), 101)
            self.assertEqual(report["metrics"]["review"], pending)
            expected = summarize(benchmark["rows"], 100)
            self.assertEqual(report["by_label"], expected["by_label"])
            self.assertEqual(report["metrics"]["confusion_matrix"], expected["metrics"]["confusion_matrix"])
            find("[data-tab=practice]").click()
            expect(find("#exercise")).not_to_contain_text("Reference ·")
            find("#exercise input[value=omitted]").check()
            page.get_by_role("button", name="Check my answer").click()
            expect(find("#exercise")).to_contain_text("Reference ·")
            find("#another").click()
            expect(find("#exercise")).not_to_contain_text("Reference ·")
            expect(find("#practice-progress")).to_have_text("1 / 250 attempted")
            page.reload()
            find("#threshold").fill("100")
            expect(find("#queue-count")).to_have_text(str(pending - 1))
            find("[data-tab=queue]").click()
            expect(find("#inbox")).to_be_hidden()
            for width in (320, 390, 768, 900):
                page.set_viewport_size({"width": width, "height": 860})
                for tab in ("benchmark", "queue", "practice", "check"):
                    find(f"[data-tab={tab}]").click()
                    self.assertLessEqual(page.evaluate("document.body.scrollWidth"), width, tab)
            self.assertFalse(errors, errors)
            self.assertTrue(all(url.startswith(origin) for url in requests), requests)
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=run.REFERENCE)
    snapshot = parser.parse_args().run
    unittest.main(argv=[sys.argv[0]])
