"""Run the clinical handover app and its CPU model on this computer."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import secrets
import subprocess
import sys
from threading import Lock, Thread
from time import monotonic, sleep
import unicodedata
from urllib.parse import urlsplit
import webbrowser


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
HOST = "127.0.0.1"
PORT = 8320
MODEL_ALIAS = "Clinical-Handover-4B"
STUDY_ALIAS = "Grounded-Narrative-Study"
FINDINGS_LABEL = "Qwen3.5-4B · 18,319-pair checkpoint · Q4_K_M"
NATIVE_BUILD = "b11669-620d2225c"
APP_HEADER = "X-Clinical-Handover-App"
APP_VARIANT_HEADER = "X-Clinical-Handover-Variant"
APP_VERSION = "4"
CHAT = "/v1/chat/completions"
CONTEXT_TOKENS = 4096
OUTPUT_TOKENS = 768
MAX_REPORT_TOKENS = 1200
MAX_NOTE_CHARS = 8000
MAX_BODY_BYTES = MAX_NOTE_CHARS * 12 + 64
MAX_BACKEND_BYTES = 256 * 1024
EMPTY_SECTION = "No item extracted."
STARTUP_TIMEOUT = 120

# Order follows the trained task descriptor. Statuses and attribution are
# retained in the draft instead of being inferred from the presence of an item.
SECTIONS = {
    "symptoms": ("Symptoms", {"finding", "status"}, {"present", "absent", "uncertain"}),
    "history": ("History", {"finding", "subject", "status"}, {"reported", "denied"}),
    "observations": ("Observations", {"name", "value"}, None),
    "medications": (
        "Medications", {"name", "status", "details"}, {"current", "historical", "held", "stopped", "unknown"},
    ),
    "allergies": ("Allergies", {"allergen", "status"}, {"documented", "possible", "denied"}),
    "uncertainty": ("Uncertainty", None, None),
    "missing_information": ("Missing information", None, None),
}
STATIC_FILES = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/online.js": ("online.js", "text/javascript"),
    "/web/app.css": ("app.css", "text/css"),
    "/web/app.js": ("app.js", "text/javascript"),
}
CONTROL_CHAR = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")
CHAT_MARKER = re.compile(r"<\|[A-Za-z0-9_]+\|>")
LISTENING = re.compile(rb"listening on http://127\.0\.0\.1:([0-9]{1,5})\s*$")


class AppError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def decode_json(value):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return result

    def invalid_constant(_):
        raise ValueError("Invalid JSON number")

    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return json.loads(value, object_pairs_hook=unique_keys, parse_constant=invalid_constant)


def note_from_request(raw):
    try:
        data = decode_json(raw)
    except (ValueError, RecursionError):
        raise AppError(400, "Send the note as valid JSON.") from None
    if not isinstance(data, dict) or set(data) != {"note"} or not isinstance(data["note"], str):
        raise AppError(400, "Send one clinical note as text.")
    note = data["note"]
    if not note.strip():
        raise AppError(400, "Enter a clinical note first.")
    if len(note) > MAX_NOTE_CHARS:
        raise AppError(413, f"Keep the note to {MAX_NOTE_CHARS:,} characters or fewer.")
    if CONTROL_CHAR.search(note) or CHAT_MARKER.search(note):
        raise AppError(400, "Remove unsupported control characters from the note and try again.")
    return note


def valid_text(value, allow_empty=False):
    return isinstance(value, str) and (allow_empty or bool(value.strip())) and not CONTROL_CHAR.search(value)


def format_item(section, entry):
    if section == "symptoms":
        return f"{entry['finding']} ({entry['status']})"
    if section == "history":
        return f"{entry['finding']} ({entry['subject']}, {entry['status']})"
    if section == "observations":
        return f"{entry['name']}: {entry['value']}"
    if section == "medications":
        status = f"{entry['name']} ({entry['status']})"
        return f"{status} — {entry['details']}" if entry["details"] else status
    return f"{entry['allergen']} ({entry['status']})"


def render_handover(report):
    if not isinstance(report, dict) or report.keys() != SECTIONS.keys():
        raise ValueError("Seven arrays required")
    sections = []
    text = []
    for section, (title, fields, statuses) in SECTIONS.items():
        if not isinstance(report[section], list):
            raise ValueError("Array required")
        items = []
        for entry in report[section]:
            if fields is None:
                if not valid_text(entry):
                    raise ValueError("Invalid text item")
                items.append(entry.strip())
                continue
            if not isinstance(entry, dict) or entry.keys() != fields:
                raise ValueError("Invalid item fields")
            if not all(valid_text(value, allow_empty=key == "details") for key, value in entry.items()):
                raise ValueError("Invalid item value")
            if statuses is not None and entry["status"] not in statuses:
                raise ValueError("Unknown status")
            items.append(format_item(section, {key: value.strip() for key, value in entry.items()}))
        sections.append({"title": title, "items": items})
        bullets = "\n".join("- " + item.replace("\n", "\n  ") for item in items)
        text.append(f"{title}\n{bullets or EMPTY_SECTION}")
    return {"sections": sections, "text": "\n\n".join(text)}


def completion_text(response):
    try:
        choices = response["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("One completion required")
        choice = choices[0]
        if choice["finish_reason"] == "length":
            raise AppError(502, "The handover reached the output limit. Try a shorter note.")
        if choice["finish_reason"] != "stop":
            raise ValueError("Natural stop required")
        message = choice["message"]
        content = message["content"]
        if message.get("tool_calls") or message.get("refusal") or not isinstance(content, str):
            raise ValueError("A textual report is required")
        return content
    except (TypeError, ValueError, KeyError, AttributeError):
        raise AppError(502, "The local model did not produce a complete handover. Try again.") from None


def response_report(response):
    try:
        return render_handover(decode_json(completion_text(response)))
    except (ValueError, RecursionError):
        raise AppError(502, "The local model did not produce a complete handover. Try again.") from None


class NativeBackend:
    def __init__(self, port, key=None, *, alias=MODEL_ALIAS):
        self.port = port
        self.key = key
        self.alias = alias
        self.context = CONTEXT_TOKENS

    def call(self, path, payload=None, timeout=5):
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        body = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        try:
            with closing(HTTPConnection(HOST, self.port, timeout=timeout)) as conn:
                conn.request("POST" if body is not None else "GET", path, body, headers)
                response = conn.getresponse()
                raw = response.read(MAX_BACKEND_BYTES + 1)
                if response.status != 200 or len(raw) > MAX_BACKEND_BYTES:
                    raise ValueError("Unexpected model response")
                return decode_json(raw)
        except TimeoutError:
            raise AppError(504, "The local model took too long. Try a shorter note.") from None
        except (OSError, HTTPException, ValueError, RecursionError):
            raise AppError(502, "The local model could not complete the request. Try again.") from None

    def ready(self):
        try:
            return self.call("/health", timeout=1) == {"status": "ok"}
        except AppError:
            return False

    def verify(self, model, template):
        props = self.call("/props")
        if not isinstance(props, dict) or props.get("build_info") != NATIVE_BUILD:
            raise RuntimeError(f"The local server must use pinned llama.cpp {NATIVE_BUILD}.")
        model_path = props.get("model_path")
        if props.get("model_alias") != self.alias or not isinstance(model_path, str) or Path(model_path).resolve() != model:
            raise RuntimeError("The local server is not running the specified handover checkpoint.")
        if props.get("chat_template") != template:
            raise RuntimeError("The local server is not using the archived handover chat template.")
        settings = props.get("default_generation_settings")
        context = settings.get("n_ctx") if isinstance(settings, dict) else None
        if type(context) is not int or context < CONTEXT_TOKENS or props.get("total_slots") != 1:
            raise RuntimeError(f"The local server needs one slot and at least {CONTEXT_TOKENS:,} context tokens.")


class HandoverApp:
    def __init__(self, backend, system_prompt, narrative, *, draft_backend=None,
                 draft_prompt=None, draft_label=FINDINGS_LABEL, normalize_draft_nfc=False):
        self.backend = backend
        self.system_prompt = system_prompt
        self.narrative = narrative
        self.draft_backend = backend if draft_backend is None else draft_backend
        self.draft_prompt = draft_prompt
        self.draft_label = draft_label
        self.normalize_draft_nfc = normalize_draft_nfc
        self.inference_lock = Lock()

    def status(self):
        findings = self.backend.ready()
        separate_draft = self.draft_backend is not self.backend
        draft = self.draft_backend.ready() if separate_draft else findings
        return {"ready": draft and findings, "mode": "study" if separate_draft else "default",
                "models": {"draft": self.draft_label, "findings": FINDINGS_LABEL},
                "readiness": {"draft": draft, "findings": findings}}

    @contextmanager
    def inference_slot(self, backend):
        if not self.inference_lock.acquire(blocking=False):
            raise AppError(429, "A handover is already being generated. Try again when it finishes.")
        try:
            if not backend.ready():
                raise AppError(503, "The local model is unavailable. Restart the handover app.")
            yield
        finally:
            self.inference_lock.release()

    def complete(self, request, backend):
        output_tokens = request.get("max_tokens") if isinstance(request, dict) else None
        if type(output_tokens) is not int or not 1 <= output_tokens <= MAX_REPORT_TOKENS:
            raise AppError(500, "The local model request could not be prepared.")
        payload = {
            **request,
            "model": backend.alias,
            "tools": [],
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
            "cache_prompt": False,
        }
        budget = backend.call(f"{CHAT}/input_tokens", payload, timeout=10)
        tokens = budget.get("input_tokens") if isinstance(budget, dict) else None
        if type(tokens) is not int or tokens < 1:
            raise AppError(502, "The local model could not check the note length. Try again.")
        if tokens + output_tokens >= backend.context:
            raise AppError(413, "This note exceeds the model's context. Shorten the note and try again.")
        return backend.call(CHAT, payload, timeout=240)

    def generate(self, note):
        with self.inference_slot(self.backend):
            return response_report(self.complete({
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": note},
                ],
                "response_format": {"type": "json_object"},
                "max_tokens": OUTPUT_TOKENS,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "seed": 42,
            }, self.backend))

    def generate_report(self, note):
        with self.inference_slot(self.draft_backend):
            try:
                payload, source_spans = self.narrative.request_for_note(note)
            except ValueError:
                raise AppError(422, "The app could not identify usable source text for a report. Check the note and try again.") from None
            if not source_spans:
                raise AppError(422, "The note has no usable source text for a report. Enter more clinical detail.")
            if self.draft_prompt is not None:
                payload["messages"][0]["content"] = self.draft_prompt
            if self.normalize_draft_nfc:
                user = payload["messages"][1]
                user["content"] = unicodedata.normalize("NFC", user["content"])
            for attempt in range(2):
                response = self.complete(payload, self.draft_backend)
                completion_text(response)
                try:
                    return self.narrative.format_response(response, source_spans, review_relationships=attempt == 1)
                except self.narrative.NeedsRevision as error:
                    if attempt == 1:
                        break
                    original_source = payload["messages"][1].copy()
                    try:
                        revision = self.narrative.revision_request(payload, str(error))
                        if revision["messages"][1:] != [original_source]:
                            break
                    except (KeyError, TypeError, ValueError):
                        break
                    payload = revision
                except (ValueError, RecursionError):
                    break
            raise AppError(502, "The local model did not return a valid report with matching source evidence. Try again.") from None


class HandoverHandler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *_):
        pass

    def send_error(self, code, message=None, explain=None):
        self.send_json(code, {"error": "The local app could not accept this request."})

    def send_bytes(self, status, content_type, body, *, model=None):
        self.send_response(status)
        if content_type.startswith("text/") or content_type == "application/json":
            content_type += "; charset=utf-8"
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(APP_HEADER, APP_VERSION)
        variant = getattr(self.server, "model_variant", None)
        if variant is not None:
            self.send_header(APP_VARIANT_HEADER, variant)
        if model:
            self.send_header("X-Gemini-Model", model)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "geolocation=(self), microphone=(), camera=()")
        self.send_header("Content-Security-Policy", (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "media-src 'self' blob:; "
            "font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        ))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status, payload):
        self.send_bytes(status, "application/json", json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def allowed(self):
        authority = f"{HOST}:{self.server.server_port}"
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if hosts == [authority] and (not origins or origins == [f"http://{authority}"]):
            return True
        self.send_json(403, {"error": "Open the handover app at its local address."})
        return False

    def do_GET(self):
        if not self.allowed():
            return
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            self.send_json(200, self.server.app.status())
        elif path == "/api/online/status":
            import gemini_online
            import hospital_maps
            self.send_json(200, {
                "configured": gemini_online.configured(),
                "models": {**gemini_online.model_names(), "directory": hospital_maps.MAPS_MODEL},
            })
        elif path in STATIC_FILES:
            filename, content_type = STATIC_FILES[path]
            try:
                body = (ROOT / "web" / filename).read_bytes()
            except OSError:
                self.send_json(404, {"error": "The local app asset is missing."})
            else:
                self.send_bytes(200, content_type, body)
        else:
            self.send_json(404, {"error": "Page not found."})

    def do_HEAD(self):
        self.do_GET()

    def read_body(self, max_bytes=MAX_BODY_BYTES):
        media = self.headers.get_all("Content-Type", [])
        if len(media) != 1 or media[0].split(";", 1)[0].strip().lower() != "application/json":
            raise AppError(415, "Send the request as application/json.")
        sizes = self.headers.get_all("Content-Length", [])
        if len(sizes) != 1 or not re.fullmatch(r"[0-9]+", sizes[0]) or "Transfer-Encoding" in self.headers:
            raise AppError(400, "Send one JSON request body with a valid length.")
        if len(sizes[0]) > 8 or int(sizes[0]) > max_bytes:
            raise AppError(413, "The request is too large.")
        size = int(sizes[0])
        try:
            raw = self.rfile.read(size)
        except TimeoutError:
            raise AppError(408, "The app did not receive the complete request. Try again.") from None
        if len(raw) != size:
            raise AppError(400, "The request was incomplete. Try again.")
        return raw

    def online_action(self):
        import gemini_online
        if self.path == "/api/online/explain":
            action = gemini_online.explain
        elif self.path == "/api/online/speech":
            action = partial(gemini_online.speech, include_model=True)
        elif self.path == "/api/online/hospitals":
            import hospital_maps
            action = hospital_maps.hospitals
        else:
            self.send_json(404, {"error": "Page not found."})
            return
        try:
            try:
                body = decode_json(self.read_body(gemini_online.MAX_REQUEST_BYTES))
            except (ValueError, RecursionError):
                raise AppError(400, "Send a valid JSON request.") from None
            if not isinstance(body, dict) or body.get("consent") is not True:
                raise AppError(400, "Choose the online action to share the indicated data.")
            result = action(body)
        except (AppError, gemini_online.OnlineError) as error:
            self.send_json(error.status, {"error": str(error)})
        else:
            if self.path == "/api/online/speech":
                audio, model = result
                self.send_bytes(200, "audio/wav", audio, model=model)
            else:
                self.send_json(200, result)

    def do_POST(self):
        if not self.allowed():
            return
        if self.path.startswith("/api/online/"):
            self.online_action()
            return
        if self.path == "/api/report":
            generate = self.server.app.generate_report
        elif self.path == "/api/handover":
            generate = self.server.app.generate
        else:
            self.send_json(404, {"error": "Page not found."})
            return
        try:
            result = generate(note_from_request(self.read_body()))
        except AppError as error:
            self.send_json(error.status, {"error": str(error)})
        else:
            self.send_json(200, result)


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, client_address):
        # Dropped browser connections and other request errors leave no log.
        pass


def require_file(path):
    path = path.resolve()
    if not path.is_file():
        raise RuntimeError(f"Missing offline asset {path}. Install the local assets with setup.py.")
    return path


def backend_port(value):
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        port = None
    if not port or url.scheme != "http" or url.netloc != f"{HOST}:{port}" or url.path not in ("", "/") or url.query or url.fragment:
        raise argparse.ArgumentTypeError(f"Use http://{HOST}:PORT for a local llama-server.")
    return port


def discover_native_port(stream, ports):
    with stream:
        for line in stream:
            address = LISTENING.search(line)
            if address:
                ports.put(int(address.group(1)))
                break
        else:
            ports.put(None)
        # Keep draining the anonymous pipe. Output is never printed or written to disk.
        while stream.read(65536):
            pass


def stop_native(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def reopen_existing(port, no_browser, variant):
    if not port:
        return False
    try:
        with closing(HTTPConnection(HOST, port, timeout=8)) as conn:
            conn.request("GET", "/api/status")
            response = conn.getresponse()
            version = response.getheader(APP_HEADER)
            if response.status != 200 or not version:
                return False
            if version != APP_VERSION:
                raise RuntimeError("Another handover app version is running. Press Ctrl+C in its window, then start this app again.")
            if response.getheader(APP_VARIANT_HEADER) != variant:
                raise RuntimeError("A different handover model configuration is running on this port. Stop it with Ctrl+C or choose another --port.")
    except (OSError, HTTPException):
        return False
    url = f"http://{HOST}:{port}/"
    print(f"The handover app is already running at {url}", flush=True)
    if not no_browser:
        webbrowser.open(url)
    return True


@contextmanager
def open_backend(args, *, alias=MODEL_ALIAS):
    model = require_file(args.model)
    template_file = require_file(args.chat_template)
    template = template_file.read_text(encoding="utf-8")
    if args.backend_url is not None:
        backend = NativeBackend(args.backend_url, alias=alias)
        if not backend.ready():
            raise RuntimeError("The specified local llama-server is unavailable.")
        backend.verify(model, template)
        yield backend
        return

    runtime = require_file(args.runtime)
    key = secrets.token_urlsafe(32)
    command = [
        str(runtime), "--model", str(model), "--alias", alias,
        "--host", HOST, "--port", "0", "--api-key", key,
        "--offline", "--no-ui", "--no-agent", "--no-slots", "--no-cache-prompt", "--no-context-shift",
        "--cors-origins", "http://127.0.0.1:0", "--no-cors-credentials", "--log-verbosity", "3",
        "--device", "none", "--n-gpu-layers", "0", "--threads", "6", "--threads-batch", "6",
        "--ctx-size", str(CONTEXT_TOKENS), "--parallel", "1", "--jinja", "--reasoning", "off",
        "--chat-template-file", str(template_file),
    ]
    if alias == STUDY_ALIAS:
        command.extend(("--cache-ram", "0"))
    env = {name: value for name, value in os.environ.items()
           if not name.upper().startswith(("LLAMA_", "GGML_"))
           and name.upper() != "GEMINI_API_KEY"}
    process = subprocess.Popen(
        command, cwd=runtime.parent, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        ports = Queue(maxsize=1)
        Thread(target=discover_native_port, args=(process.stdout, ports), daemon=True).start()
        deadline = monotonic() + STARTUP_TIMEOUT
        try:
            port = ports.get(timeout=STARTUP_TIMEOUT)
        except Empty:
            raise RuntimeError("The local model did not start in time.") from None
        if not port:
            raise RuntimeError(f"llama-server exited while loading the model (code {process.poll()}).")
        backend = NativeBackend(port, key, alias=alias)
        while not backend.ready():
            if process.poll() is not None or monotonic() >= deadline:
                raise RuntimeError("The local model did not become ready.")
            sleep(0.15)
        backend.verify(model, template)
        yield backend
    finally:
        stop_native(process)


def load_narrative():
    # Resolve the sibling directly for both the CLI and the legacy runpy launcher.
    spec = importlib.util.spec_from_file_location("clinical_handover_narrative", ROOT / "narrative.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def study_artifact(args, task):
    tools = ROOT.parent / "study" / "narrative" / "offline"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    from export import checked_artifact, verify_file, verify_runtime

    try:
        artifact = args.narrative_artifact.resolve()
        manifest, model, descriptor, template = checked_artifact(artifact)
        trained_task = decode_json(descriptor.read_bytes())["task_description"]
        if trained_task != task:
            raise ValueError("The artifact's generation prompt differs from the narrative study task.")
        base = manifest["base_repo"]
        bases = decode_json((tools / "qwen-bases.json").read_bytes())
        if base not in bases or bases[base]["revision"] != manifest["base_revision"]:
            raise ValueError("The artifact does not name a pinned Qwen base.")
        if manifest["model"]["quantization"] != "Q4_K_M":
            raise ValueError("The narrative artifact must use the verified Q4_K_M export.")
        runtime_path = require_file(args.runtime)
        runtime = verify_runtime(runtime_path.parent, benchmark_only=True)
        if (runtime_path.name != "llama-server.exe"
                or runtime["files"][runtime_path.name] != manifest["runtime"]["files"][runtime_path.name]):
            raise ValueError("The CPU runtime differs from the verified narrative export.")
        released = decode_json((ROOT / "release-manifest.json").read_bytes())
        for path, spec in ((args.model, released["model"]), (args.chat_template, released["template"])):
            verify_file(require_file(path), spec["bytes"], spec["sha256"])
        proof = manifest["tokenizer_final"]
        normalize = proof["trained_normalizer"] == {"type": "NFC"} and not proof["probes"]["decomposed_unicode"]["match"]
        identity = [manifest["distil_job_id"], manifest["model"]["sha256"], manifest["job_description_sha256"],
                    proof["template_sha256"], released["model"]["sha256"]]
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("The narrative artifact's verification manifest is incomplete.") from error
    return {"model": model, "template": template, "label": f"{base.split('/')[-1]} · narrative study · Q4_K_M",
            "task": trained_task, "normalize": normalize, "identity": identity}


def model_variant(args, study):
    profile = [str(path.resolve()) for path in (args.model, args.chat_template, args.runtime)]
    profile += [args.backend_url, None if study is None else study["identity"]]
    return sha256(json.dumps(profile).encode("utf-8")).hexdigest()


def main():
    # The original laptop launcher also runs this file through runpy from a different directory.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ASSETS / "model.gguf")
    parser.add_argument("--runtime", type=Path, default=ASSETS / "runtime" / "llama-server.exe")
    parser.add_argument("--chat-template", type=Path, default=ASSETS / "chat_template.jinja")
    parser.add_argument("--backend-url", type=backend_port, help="reuse a trusted matching llama-server on loopback")
    parser.add_argument("--narrative-artifact", type=Path, help="use a verified narrative study export for the draft")
    parser.add_argument("--port", type=int, default=PORT, help="loopback UI port, or 0 to choose an available port")
    parser.add_argument("--no-browser", action="store_true", help="print the app URL without opening a browser")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if args.narrative_artifact and args.backend_url is not None:
        parser.error("--narrative-artifact needs the app's managed CPU backends. Omit --backend-url.")

    description = decode_json((ROOT.parent / "study" / "job_description.json").read_bytes())
    prompt = description.get("task_description") if isinstance(description, dict) else None
    if not isinstance(prompt, str) or not prompt.strip():
        raise RuntimeError("The trained task description is missing.")
    narrative = load_narrative()
    study = study_artifact(args, narrative.SYSTEM_PROMPT) if args.narrative_artifact else None
    variant = model_variant(args, study)

    try:
        server = LocalServer((HOST, args.port), HandoverHandler)
    except OSError:
        if reopen_existing(args.port, args.no_browser, variant):
            return
        raise
    with server, ExitStack() as stack:
        print("Starting the local draft and findings models…" if study else "Starting the local handover model…",
              flush=True)
        backend = stack.enter_context(open_backend(args))
        if study:
            draft_args = argparse.Namespace(model=study["model"], chat_template=study["template"],
                                            backend_url=None, runtime=args.runtime)
            draft = stack.enter_context(open_backend(draft_args, alias=STUDY_ALIAS))
            server.app = HandoverApp(backend, prompt, narrative, draft_backend=draft, draft_prompt=study["task"],
                                    draft_label=study["label"], normalize_draft_nfc=study["normalize"])
        else:
            server.app = HandoverApp(backend, prompt, narrative)
        server.model_variant = variant
        url = f"http://{HOST}:{server.server_port}/"
        print(f"Open {url} in your browser. Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (AppError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
