"""Generate a prose handover and link its paragraphs back to the original note."""

import json
from pathlib import Path
import re


DESCRIPTOR = Path(__file__).resolve().parents[1] / "study" / "narrative" / "job_description.json"
SYSTEM_PROMPT = json.loads(DESCRIPTOR.read_bytes())["task_description"]

SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+|(?<=[.!?]["”])\s+|[\r\n]+')
NUMBER = re.compile(r'(?<![\w.])(?:\d+(?:[.:/]\d+)*|\.\d+)(?!\d)')
EXPLICIT_CONFLICT = re.compile(r"\b(?:discrepan\w+|conflict\w*|contradict\w*|disagree\w*|inconsisten\w*|unreconciled)\b|\b(?:not|never|cannot|could not) (?:be )?reconcil", re.I)
INFERRED_NONCONFIRMATION = re.compile(r"\b(?:does not|did not|cannot|could not|unable to) (?:confirm|corroborate)\b", re.I)


class NeedsRevision(ValueError):
    """The generated wording needs one new local generation before display."""


def revision_request(payload, reason):
    system, source = payload["messages"]
    revised = system["content"] + "\n\nAdditional instructions for this draft: " + str(reason)
    return {**payload, "messages": [{**system, "content": revised}, source]}


def source_spans(note):
    return [span.strip() for span in SENTENCE_BREAK.split(note.strip()) if span.strip()]


def request_for_note(note):
    spans = source_spans(note)
    if not spans:
        raise ValueError("A source note is required.")
    schema = {
        "type": "object",
        "properties": {"paragraphs": {
            "type": "array", "minItems": 1, "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "sources": {"type": "array", "minItems": 1, "items": {"type": "integer"}},
                },
                "required": ["text", "sources"], "additionalProperties": False,
            },
        }},
        "required": ["paragraphs"], "additionalProperties": False,
    }
    numbered = "\n".join(f"[{i}] {span}" for i, span in enumerate(spans, 1))
    return {
        "model": "Clinical-Handover-4B",
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": numbered}],
        "tools": [], "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object", "schema": schema},
        "max_tokens": 1200, "temperature": 0.0, "seed": 42, "stream": False, "cache_prompt": False,
    }, spans


def format_response(response, spans, *, review_relationships=False):
    try:
        choices = response["choices"]
        if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
            raise ValueError("Incomplete generation")
        message = choices[0]["message"]
        if message.get("tool_calls") or message.get("refusal"):
            raise ValueError("Expected a handover")
        raw = json.loads(message["content"])
        rows = raw["paragraphs"]
        if set(raw) != {"paragraphs"} or not isinstance(rows, list) or not 1 <= len(rows) <= 3:
            raise ValueError("Invalid report structure")
        paragraphs = []
        statements = set()
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"text", "sources"}:
                raise ValueError("Invalid paragraph")
            prose, refs = row["text"], row["sources"]
            if (not isinstance(prose, str) or not prose.strip() or not isinstance(refs, list) or not refs
                    or any(type(ref) is not int or not 1 <= ref <= len(spans) for ref in refs)):
                raise ValueError("Invalid evidence reference")
            prose = prose.strip()
            if prose.startswith(("{", "[", "- ", "* ", "#", "```")) or any(ord(ch) < 32 for ch in prose):
                raise ValueError("Expected plain prose")
            evidence = [spans[ref-1] for ref in dict.fromkeys(refs)]
            quoted = " ".join(evidence)
            if set(NUMBER.findall(prose)) - set(NUMBER.findall(quoted)):
                raise ValueError("Unmatched numerical finding")
            needs_review = any(cue.search(prose) and not cue.search(quoted)
                               for cue in (EXPLICIT_CONFLICT, INFERRED_NONCONFIRMATION))
            if needs_review and not review_relationships:
                raise NeedsRevision("Report each source's words independently. Omit all language comparing the accounts, including suggestions of disagreement or failure to confirm.")
            for statement in source_spans(prose):
                key = " ".join(statement.casefold().split()).strip(" .!?")
                if len(key.split()) >= 5 and key in statements:
                    raise NeedsRevision("Mention each clinical fact once. Combine related findings into one or two distinct paragraphs, without repeating sentences.")
                statements.add(key)
            paragraph = {"text": prose, "evidence": evidence}
            if needs_review:
                paragraph["review"] = "Check how this paragraph relates the different accounts against the cited excerpts."
            paragraphs.append(paragraph)
    except (KeyError, TypeError, IndexError, AttributeError, RecursionError) as exc:
        raise ValueError("Invalid narrative response") from exc
    return {"text": "\n\n".join(item["text"] for item in paragraphs), "paragraphs": paragraphs}
