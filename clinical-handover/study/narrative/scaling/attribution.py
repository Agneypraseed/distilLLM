"""Hold new training labels that introduce a likely patient gender attribution."""

import json
import re


_PRONOUNS = (
    frozenset({"he", "him", "his", "himself"}),
    frozenset({"she", "her", "hers", "herself"}),
)
_GENDER_WORDS = (
    frozenset({"male", "man", "men", "boy", "boys", "mr", "gentleman", "gentlemen"}),
    frozenset({"female", "woman", "women", "girl", "girls", "ms", "mrs", "miss", "lady", "ladies"}),
)
_WORD = re.compile(r"\b[A-Za-z]+(?:['’][A-Za-z]+)?\b")
_COMPACT_MARKER = re.compile(r"\b\d{1,3}[ \t]*([FM])(?=\b|/)", re.I)
_PATIENT = re.compile(r"\bpatient\b|\bpt\s*[:.]", re.I)
_OTHER_ACTOR = re.compile(
    r"\b(?:doctor|dr|nurse|clinician|physician|consultant|surgeon|resident|staff|registrar|medic|paramedic|"
    r"therapist|pharmacist|technician|provider|family member|relative|caretaker|caregiver|carer|informant|"
    r"parent|grandparent|mother|father|mum|mom|dad|child|son|daughter|sister|brother|wife|husband|partner|"
    r"spouse|friend|aunt|uncle|niece|nephew|cousin|colleague|witness|caller|guardian)\b",
    re.I,
)
_AGE = r"(?:(?:\d{1,3}[-\s]+years?[-\s]+old|adult|older|elderly|young)\s+)?"
_EXPLICIT_PATIENT = (
    re.compile(
        rf"\bpatient\s+(?:himself\b|(?:is|was)\s+(?:an?\s+)?{_AGE}(?:male|man|boy|gentleman)\b)"
        r"|\b(?:male|man|boy)\s+patient\b",
        re.I,
    ),
    re.compile(
        rf"\bpatient\s+(?:herself\b|(?:is|was)\s+(?:an?\s+)?{_AGE}(?:female|woman|girl|lady)\b)"
        r"|\b(?:female|woman|girl)\s+patient\b",
        re.I,
    ),
)


def _words(text):
    return {match.group().casefold().replace("’", "'").split("'", 1)[0] for match in _WORD.finditer(text)}


def unsupported_patient_attribution(note: str, target: str) -> bool:
    """Test the paragraph text of a structurally validated narrative JSON target."""
    text = " ".join(part["text"] for part in json.loads(target)["paragraphs"])
    target_words = _words(text)
    source_words = _words(note)
    compact = {match[1].casefold() for match in _COMPACT_MARKER.finditer(note)}
    single_actor = bool(_PATIENT.search(text)) and not _OTHER_ACTOR.search(text)

    for marker, pronouns, gender_words, explicit in zip("mf", _PRONOUNS, _GENDER_WORDS, _EXPLICIT_PATIENT):
        # Treat even an ambiguous compact marker as possible support. Only
        # the model's written words, never a compact value, can trigger a hold.
        category = pronouns | gender_words
        if marker in compact or source_words & category or not target_words & category:
            continue
        if explicit.search(text) or (single_actor and target_words & pronouns):
            return True
    return False
