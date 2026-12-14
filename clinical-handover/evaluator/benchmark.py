"""Small, source-linked contrast set and selective classification metrics."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent / "study"
LABELS = ("preserved", "contradicted", "partial", "omitted", "unsupported")
SPLITS = ("development", "evaluation")
POLICIES = ("label", "issue")
DEFAULT_THRESHOLD = 90


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def source_notes():
    seeds = json.loads((STUDY / "seed-notes.json").read_bytes())
    notes = {f"seed-{part}-{i}": item["note"]
             for part, entries in seeds.items() for i, item in enumerate(entries, 1)}
    with (STUDY / "scale-holdout" / "public-cases.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_type"] == "nhs_silver":
                notes[row["case_id"]] = row["note"]
    return notes


def load_cases():
    cases = json.loads((ROOT / "cases.json").read_bytes())
    notes = source_notes()
    seen = set()
    for case in cases:
        key = case["source"]
        if key in seen or key not in notes or any(not v.strip() for v in case.values()):
            raise ValueError(f"Unknown, empty or repeated case: {key}")
        seen.add(key)
        for field in ("context", "focus"):
            if case[field] not in notes[key]:
                raise ValueError(f"{field} is not a verbatim excerpt of {key}")
        if case["missing_detail"] not in case["focus"] or case["conflicting_words"] not in case["contradicted"]:
            raise ValueError(f"Feedback for {key} must quote the note or answer exactly")
    return cases


def feedback_index():
    # Keep coaching cues outside the questions, model input and prediction snapshot.
    return {
        case["source"]: {
            "partial": case["missing_detail"],
            "contradicted": case["conflicting_words"],
            "unsupported": case["addition"],
            "omitted": case["focus"],
        }
        for case in load_cases()
    }


def trials():
    cases = load_cases()
    # Split by source BEFORE variant expansion. Preserve the seed/NHS mix in each partition.
    dev = set()
    for prefix in ("seed-", "nhs_silver-"):
        keys = sorted((c["source"] for c in cases if c["source"].startswith(prefix)), key=digest)
        dev.update(keys[:len(keys) * 2 // 5])

    rows = []
    for case in cases:
        answers = {
            "preserved": case["preserved"],
            "contradicted": case["contradicted"],
            "partial": case["partial"],
            "omitted": "",
            "unsupported": case["preserved"] + " " + case["addition"],
        }
        if len(set(answers.values())) != len(LABELS):
            raise ValueError("Duplicate variants in " + case["source"])
        for expected, text in answers.items():
            answer = (case["intro"] + " " + text).rstrip()
            question = {k: case[k] for k in ("context", "focus")}
            question["answer"] = answer
            rows.append({
                "id": digest(question)[:12], "source": case["source"], "title": case["title"],
                "split": "development" if case["source"] in dev else "evaluation",
                **question, "expected": expected,
            })
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Trial ID collision")
    return sorted(rows, key=lambda row: row["id"])


def valid_score(value):
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def winner(scores):
    """Validate all five restricted probabilities and require a unique maximum."""
    if not isinstance(scores, dict) or set(scores) != set(LABELS) or not all(map(valid_score, scores.values())):
        raise ValueError("Incomplete label scores")
    if not math.isclose(sum(scores.values()), 1, abs_tol=1e-5):
        raise ValueError("Label scores do not sum to one")
    best = max(scores.values())
    label, = [name for name, value in scores.items() if value == best]
    return {"label": label, "score": best, "scores": scores}


def check_prediction(result):
    if not isinstance(result, dict):
        raise ValueError("Missing prediction")
    if set(result) == {"error"} and isinstance(result["error"], str) and result["error"].strip():
        return
    if set(result) not in ({"label", "score"}, {"label", "score", "scores"}) or result["label"] not in LABELS:
        raise ValueError("Unknown prediction")
    if not valid_score(result["score"]):
        raise ValueError("Invalid classification score")
    if "scores" in result and result != winner(result["scores"]):
        raise ValueError("Winning label differs from the score distribution")


def signal(result, policy="label"):
    """Return the proposed action and its score before applying the review threshold."""
    if policy not in POLICIES:
        raise ValueError("Unknown routing policy")
    check_prediction(result)
    if "error" in result:
        return None
    if policy == "issue":
        # Exploratory regrouping of the saved distribution. Do not infer the
        # preserved probability from the winner alone, or decide a 50/50 tie.
        if "scores" not in result:
            return None
        preserved = result["scores"]["preserved"]
        if preserved == .5:
            return None
        return {"action": "pass" if preserved > .5 else "flag", "score": max(preserved, 1 - preserved)}
    return {"action": "pass" if result["label"] == "preserved" else "flag", "score": result["score"]}


def route(result, threshold, policy="label"):
    """Thresholds are integer percentages. An unusable response can never pass."""
    if type(threshold) is not int or not 0 <= threshold <= 100:
        raise ValueError("Threshold must be an integer from 0 to 100")
    proposal = signal(result, policy)
    if proposal is None or proposal["score"] < threshold / 100:
        return "review"
    return proposal["action"]


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(rows, threshold, policy="label"):
    counts = Counter(total=0, review=0, flag=0, unresolved=0, exact=0, defective=0, caught=0,
                     missed=0, false_flags=0, deferred_errors=0, wrong_label=0)
    counts["pass"] = 0
    matrix = {key: Counter() for key in LABELS}
    for row in rows:
        expected = row["expected"]
        result = row["prediction"]
        action = route(result, threshold, policy)
        predicted = result.get("label", "unresolved")
        matrix[expected][predicted] += 1
        counts["total"] += 1
        counts[action] += 1
        counts["unresolved"] += int("error" in result)
        counts["exact"] += int(expected == predicted)
        wrong = expected != "preserved"
        counts["defective"] += int(wrong)
        counts["caught"] += int(wrong and action == "flag")
        counts["missed"] += int(wrong and action == "pass")
        counts["false_flags"] += int(not wrong and action == "flag")
        counts["deferred_errors"] += int(wrong and action == "review")
        counts["wrong_label"] += int(expected != predicted and action != "review")
    n = counts["total"]
    automatic = n - counts["review"]
    return {
        **counts,
        "review_rate": fraction(counts["review"], n),
        "miss_rate_among_passed": fraction(counts["missed"], counts["pass"]),
        "flag_precision": fraction(counts["caught"], counts["flag"]),
        "automatic_label_error_rate": fraction(counts["wrong_label"], automatic),
        "automatic_decision_error_rate": fraction(counts["missed"] + counts["false_flags"], automatic),
        "exact_label_accuracy": fraction(counts["exact"], n),
        "confusion_matrix": matrix,
    }


def report(rows, threshold, policy="label"):
    return {
        "threshold": threshold, "policy": policy,
        "metrics": metrics(rows, threshold, policy),
        "by_label": {
            label: {k: v for k, v in metrics([r for r in rows if r["expected"] == label], threshold, policy).items()
                    if k in ("total", "exact", "pass", "flag", "review")}
            for label in LABELS
        },
        "sweep": [
            {"threshold": t, **{k: v for k, v in metrics(rows, t, policy).items() if k != "confusion_matrix"}}
            for t in range(101)
        ],
    }
