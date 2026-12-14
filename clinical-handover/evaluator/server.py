"""Loopback-only UI for replay, manual adjudication and optional live inference."""

from contextlib import nullcontext
import re
from threading import Lock

from benchmark import POLICIES, ROOT, SPLITS, digest, feedback_index, report, route, signal
from verifier import app, draft, local_model, narrative, predict


ASSETS = {
    "/": ("index.html", "text/html"),
    "/desk.js": ("desk.js", "text/javascript"),
    "/desk.css": ("desk.css", "text/css"),
}
TEXT_LIMIT = 4000


def read_fields(raw, generating):
    try:
        fields = app.decode_json(raw)
    except (ValueError, RecursionError):
        raise app.AppError(400, "Invalid JSON.") from None
    expected = {"context", "focus"} if generating else {"context", "focus", "answer", "threshold"}
    if not isinstance(fields, dict) or set(fields) != expected:
        raise app.AppError(400, "Please supply the requested text fields.")
    if not generating and (type(fields["threshold"]) is not int or not 0 <= fields["threshold"] <= 100):
        raise app.AppError(400, "Threshold must be between 0 and 100.")
    for key in expected - {"threshold"}:
        text = fields[key]
        if not app.valid_text(text, allow_empty=key == "context") or app.CHAT_MARKER.search(text):
            raise app.AppError(400, "Check the text fields for empty values or unsupported characters.")
        if len(text) > TEXT_LIMIT:
            raise app.AppError(413, "Use up to 4,000 characters per field.")
    return fields


def evidence(fields):
    """Literal clues only. These do not imply semantic support or contradiction."""
    context, focus, answer = (fields[k] for k in ("context", "focus", "answer"))
    seen = set(narrative.NUMBER.findall(context + "\n" + focus))
    numbers = sorted(set(narrative.NUMBER.findall(answer)) - seen)
    focus_words = set(re.findall(r"\b\w{4,}\b", focus.lower()))
    shared = focus_words.intersection(re.findall(r"\b\w{4,}\b", answer.lower()))
    return {"new_numbers": numbers, "overlap": sorted(shared)}


class ReviewDesk:
    def __init__(self, run, threshold, backend=None):
        self.backend = backend
        self.lock = Lock()
        self.lookup = {(r["context"], r["focus"], r["answer"]): r for r in run["rows"]}
        policies = {}
        matrices = {}
        for policy in POLICIES:
            sweeps = {}
            for split in (*SPLITS, "all"):
                rows = [r for r in run["rows"] if split in ("all", r["split"])]
                if rows:
                    stats = report(rows, threshold, policy)
                    sweeps[split] = stats["sweep"]
                    matrices[split] = stats["metrics"]["confusion_matrix"]
            proposals = {r["id"]: signal(r["prediction"], policy) for r in run["rows"]}
            policies[policy] = {"sweeps": sweeps, "proposals": proposals}
        cues = feedback_index()
        self.payload = {**run, "run_id": digest(run), "threshold": threshold, "policies": policies,
                        "matrices": matrices, "cues": {r["source"]: cues[r["source"]] for r in run["rows"]},
                        "live": backend.alias if backend else None}

    def infer(self, row, generate=False):
        if self.backend is None:
            raise app.AppError(503, "Start the evaluator with a local GGUF to generate new text.")
        if not self.lock.acquire(blocking=False):
            raise app.AppError(429, "Another model request is running. Please try again shortly.")
        try:
            if generate:
                return draft(self.backend, row)
            return predict(self.backend, row)
        finally:
            self.lock.release()

    def evaluate(self, fields):
        saved = self.lookup.get((fields["context"], fields["focus"], fields["answer"]))
        if self.backend:
            prediction, mode = self.infer(fields), "live"
        elif saved:
            prediction, mode = saved["prediction"], "recorded"
        else:
            prediction, mode = {"error": "Connect a local model for classification of new text."}, "literal"
        return {"mode": mode, "prediction": prediction, "route": route(prediction, fields["threshold"]),
                "evidence": evidence(fields), "expected": saved["expected"] if saved else None}


class Handler(app.HandoverHandler):
    # Reuse the app's origin and host guard, CSP, body limits and log suppression.
    def do_GET(self):
        if not self.allowed():
            return
        path = self.path.partition("?")[0]
        if path == "/api/run":
            self.send_json(200, self.server.desk.payload)
        elif path in ASSETS:
            filename, media = ASSETS[path]
            self.send_bytes(200, media, (ROOT / "web" / filename).read_bytes())
        else:
            self.send_json(404, {"error": "Unknown route."})

    def do_POST(self):
        if not self.allowed():
            return
        if self.path not in ("/api/check", "/api/draft"):
            self.send_json(404, {"error": "Unknown route."})
            return
        generating = self.path == "/api/draft"
        try:
            fields = read_fields(self.read_body(160000), generating)
            desk = self.server.desk
            result = desk.infer(fields, generate=True) if generating else desk.evaluate(fields)
            self.send_json(200, result)
        except app.AppError as exc:
            self.send_json(exc.status, {"error": str(exc)})


def serve_local(args, run):
    if not 0 <= args.port <= 65535:
        raise ValueError("Invalid UI port.")
    session = local_model(args) if args.model else nullcontext()
    with app.LocalServer((app.HOST, args.port), Handler) as server, session as backend:
        server.desk = ReviewDesk(run, args.threshold, backend)
        url = f"http://{app.HOST}:{server.server_port}/"
        print(f"Review desk at {url} (Ctrl+C to stop)", flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(url)
        server.serve_forever()
