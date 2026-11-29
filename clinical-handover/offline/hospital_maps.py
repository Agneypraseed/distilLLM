"""Return a user-initiated geographic directory grounded in Google Maps."""

import re
import unicodedata
from urllib.parse import parse_qsl, unquote, urlsplit

import gemini_online


MAPS_MODEL = "gemini-3.5-flash-lite"
KNOWN_MAPS_MODELS = {
    "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash",
    "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-argon", "gemini-4-carbon",
}
FACILITIES = {"hospital": "hospitals", "clinic": "medical clinics"}
AREA_ERROR = "Enter only a city or postal code, or use device location."
LOCATION_ERROR = "Choose a city or postal code, or provide valid latitude and longitude."
DIRECTORY_INSTRUCTION = (
    "Use the Google Maps tool to find up to three places of the requested facility type. "
    "Use one plain line per place: exact Google Maps place title — street address. Include "
    "the address only when the place's own Google Maps source provides it; otherwise give "
    "just its title. Cite each complete line to its own place. Include no headings, links, "
    "descriptions, rankings, travel estimates, medical advice, suitability, hours or availability."
)
NAMES_ONLY_INSTRUCTION = (
    "Use the Google Maps tool to find up to three places of the requested facility type. "
    "Return only the exact Google Maps place titles, one name per line, with a Maps source "
    "for each name. Include no addresses, headings, descriptions, links or recommendations."
)

# An area field is deliberately much narrower than the handover note field. Additional
# payload keys are refused even if the location itself would otherwise be accepted.
NON_LOCATION = re.compile(
    r"\b(?:patient|symptoms?|diagnos(?:is|ed)|denies|reported|prescri(?:bed|ption)|"
    r"medications?|allerg(?:y|ies|ic)|pain|hurts?|headache|dyspnea|fever|cough|vomiting|nausea|"
    r"bleeding|chest|dizzy|dizziness|seizure|diabetes|asthma|glucose|dosage|insulin|"
    r"blood pressure|bp|bpm|mmhg|spo2|mg|mcg|unwell|(?:i|we|they) (?:feel|have|take)|"
    r"(?:he|she) (?:feels|has|takes)|"
    r"ignore|instructions?|respond|please|prompt)\b", re.I
)


def _location(body):
    if not isinstance(body, dict) or body.get("consent") is not True:
        raise gemini_online.OnlineError(400, "Confirm location sharing for this search.")
    fields = set(body) - {"consent", "kind"}
    kind = body.get("kind", "hospital")
    if not isinstance(kind, str) or kind not in FACILITIES:
        raise gemini_online.OnlineError(400, "Choose hospital or clinic.")
    if fields == {"area"}:
        value = body["area"]
        if not isinstance(value, str) or len(value) > 100:
            raise gemini_online.OnlineError(400, AREA_ERROR)
        area = unicodedata.normalize("NFC", value.strip(" "))
        if (not area or len(area.split()) > 8 or not any(c.isalnum() for c in area)
                or any(not (unicodedata.category(c)[0] in "LM" or c.isdecimal()
                            or c in " .,'’ʼ-‐‑–()") for c in area)
                or NON_LOCATION.search(area) or re.search(r"\.(?:com|net|org|gov|edu)\b", area, re.I)
                or (not any(c.isalpha() for c in area) and not re.fullmatch(r"\d(?:[ -]?\d){0,8}", area))):
            raise gemini_online.OnlineError(400, AREA_ERROR)
        return FACILITIES[kind], area, None
    if fields == {"latitude", "longitude"}:
        lat, lng = body["latitude"], body["longitude"]
        if (type(lat) in (int, float) and type(lng) in (int, float)
                and -90 <= lat <= 90 and -180 <= lng <= 180):
            # Four decimal places are enough to center a facility directory search.
            return FACILITIES[kind], None, (round(float(lat), 4), round(float(lng), 4))
    raise gemini_online.OnlineError(400, LOCATION_ERROR)


def _source_url(value):
    """Recognize direct Maps place URLs and Google's opaque place-source redirects."""
    if not isinstance(value, str) or not value.startswith("https://") or len(value) > 4096:
        return False
    decoded = unquote(value)
    if (any(c.isspace() or unicodedata.category(c)[0] == "C" for c in value)
            or "\\" in decoded or any(unicodedata.category(c)[0] == "C" for c in decoded)):
        return False
    try:
        url = urlsplit(value)
    except ValueError:
        return False
    host = url.netloc.lower()  # Userinfo, ports, and host suffixes never match.
    path = unquote(url.path)
    if url.fragment or any(s in {".", ".."} for s in path.split("/")):
        return False
    if host == "vertexaisearch.cloud.google.com":
        return bool(not url.query and re.fullmatch(r"/grounding-api-redirect/[A-Za-z0-9_~.=-]+", path))
    params = parse_qsl(url.query, keep_blank_values=True)
    if any(k.lower() in {"url", "continue", "link", "redirect", "redirect_uri", "next"}
           or "://" in v or v.startswith("//") for k, v in params):
        return False
    if host == "maps.app.goo.gl":
        return bool(re.fullmatch(r"/[A-Za-z0-9_-]+/?", path))
    if host == "goo.gl":
        return bool(re.fullmatch(r"/maps/[A-Za-z0-9_-]+/?", path))
    if host not in {"maps.google.com", "www.google.com", "google.com"}:
        return False
    if path.startswith(("/maps/place/", "/maps/search/")):
        return bool(path.split("/", 3)[-1] or params)
    if path in {"/maps", "/maps/"} or (host == "maps.google.com" and path in {"", "/"}):
        return any(k in {"cid", "ftid", "q", "query", "query_place_id"} and v for k, v in params)
    return False


def _name(value):
    # Google may append its own attribution to a source title but omit it from the answer.
    # Strip that literal suffix only for matching. Both displayed originals stay intact.
    return " ".join(unicodedata.normalize("NFC", value).split()).removesuffix(" - Google Maps")


def _without_hospital_icon(name):
    return re.sub(r"^🏥[\ufe0e\ufe0f]?\s*", "", name, count=1)


def _line_title(line, places):
    line = re.sub(r"^(?:[-*+•▪◦]|\d{1,2}[.)])\s+", "", line.strip(), count=1)
    for marker in ("**", "__", "*", "_"):
        if line.startswith(marker) and line.endswith(marker) and len(line) > len(marker) * 2:
            line = line[len(marker):-len(marker)].strip()
            break
    link = re.fullmatch(r"\[([^\[\]]+)\]\((https://[^\s()]+)\)", line)
    if link:
        label, uri = link.groups()
        if not any(place["url"] == uri and _without_hospital_icon(_name(place["name"])) == _without_hospital_icon(_name(label))
                   for place in places):
            return None
        line = label
    return line


def _support_range(segment, part_bytes, original):
    """Map a Gemini Segment to unambiguous UTF-8 offsets in the visible response."""
    if not isinstance(segment, dict):
        return None
    offsets = "startIndex" in segment or "endIndex" in segment
    base, data = 0, original
    if offsets or "partIndex" in segment:
        part = segment.get("partIndex", 0)
        if type(part) is not int or part not in part_bytes:
            return None
        base, data = part_bytes[part]
    text = segment.get("text")
    if offsets:
        start, end = segment.get("startIndex", 0), segment.get("endIndex")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(data):
            return None
        try:
            actual = data[start:end].decode("utf-8")
        except UnicodeDecodeError:  # An offset splits a UTF-8 character.
            return None
        if text is not None and text != actual:
            return None
    else:
        if not isinstance(text, str) or not text or len(text) > 4096:
            return None
        try:
            literal = text.encode("utf-8")
        except UnicodeEncodeError:
            return None
        start = data.find(literal)
        if start < 0 or data.find(literal, start + 1) >= 0:
            return None
        end = start + len(literal)
    # A single citation covering multiple facility entries cannot assign addresses to them.
    if len(data[start:end].decode("utf-8").strip().splitlines()) != 1:
        return None
    return base + start, base + end


ADDRESS_SEPARATOR = re.compile(r"\s*[—–]\s*|\s+-\s+")
STREET_WORD = re.compile(
    r"\b(?:st|street|rd|road|avenue|av|ave|lane|drive|square|boulevard|rue|place|via|viale|"
    r"calle|avenida|rua|plaza|chemin)\b|(?:straße|strasse|platz|allee|weg)\b|[街路道通]", re.I
)
NON_ADDRESS = re.compile(
    r"\b(?:open|closed|available|availability|hours?|appointments?|accepting|offers?|recommended|"
    r"closest|nearest|best|suitable|ranked|away|call|phone|directions|travel|medical advice|"
    r"emergency (?:care|services?)|walk[- ]?in|minutes?|mins?|beds?|rating|stars?)\b|24/7|"
    r"\b\d+(?:[.,]\d+)?\s*(?:km|mi|miles?|(?:kilo)?met(?:er|re)s?|feet|yards?)\b|"
    r"\b\d+(?:[.,]\d+)?\s*(?:m|ft)(?=\s*(?:$|from|away|[,.;]))", re.I
)


def _looks_like_address(value):
    if (not 3 <= len(value) <= 240 or not any(c.isalpha() for c in value)
            or NON_ADDRESS.search(value) or NON_LOCATION.search(value)
            or any(not (unicodedata.category(c)[0] in "LMN" or c.isspace() or c in ".,，、’'ʻ-‐‑–/#()〒№") for c in value)):
        return False
    return any(c.isdecimal() for c in value) or bool(STREET_WORD.search(value))


class _IncompleteAddressCoverage(Exception):
    """All facility names matched Maps, but a complete address lacked its own citation."""


def _matched_title(fragment, base, places, sources_by_name, coverage):
    literal = _line_title(fragment, places)
    if not literal:
        return None
    name = _name(literal)
    if name in sources_by_name:
        return name
    # A Maps citation may decorate the same name with 🏥. Prove the complete
    # visible title is attributed to that specific source before accepting the alias.
    title = _without_hospital_icon(name)
    start = base + len(fragment[:fragment.index(literal)].encode("utf-8"))
    end = start + len(literal.encode("utf-8"))
    matches = [source for source, indices in sources_by_name.items()
               if title and _without_hospital_icon(source) == title and any(all(coverage[i][start:end]) for i in indices)]
    return matches[0] if len(matches) == 1 else None


def _grounded_line(line, base, places, sources_by_name, coverage, names_only):
    name = _matched_title(line, base, places, sources_by_name, coverage)
    if name is not None:
        return name, True
    if names_only:
        return None, False
    for separator in reversed(list(ADDRESS_SEPARATOR.finditer(line))):
        name = _matched_title(line[:separator.start()], base, places, sources_by_name, coverage)
        address = line[separator.end():].rstrip()
        if name is None or not _looks_like_address(address):
            continue
        start = base + len(line[:separator.end()].encode("utf-8"))
        end = start + len(address.encode("utf-8"))
        return name, any(all(coverage[i][start:end]) for i in sources_by_name[name])
    return None, False


def _directory(reply, *, retry_partial=False, names_only=False):
    empty = {"text": "", "places": []}
    candidates = reply.get("candidates") if isinstance(reply, dict) else None
    if not isinstance(candidates, list) or len(candidates) != 1 or not isinstance(candidates[0], dict):
        return empty
    feedback = reply.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        return empty
    candidate = candidates[0]
    if candidate.get("finishReason") not in (None, "STOP"):
        return empty
    content = candidate.get("content")
    metadata = candidate.get("groundingMetadata")
    if not isinstance(content, dict) or not isinstance(metadata, dict) or content.get("role", "model") != "model":
        return empty
    parts = content.get("parts")
    chunks = metadata.get("groundingChunks")
    if not isinstance(parts, list) or not isinstance(chunks, list) or not 1 <= len(chunks) <= 12:
        return empty
    visible = []
    for part in parts:
        if not isinstance(part, dict):
            return empty
        if part.get("thought") is True:
            continue
        if not isinstance(part.get("text"), str):
            return empty
        visible.append(part["text"])
    original = "".join(visible)
    if not original or len(original) > 4096 or any(
        unicodedata.category(c)[0] == "C" and c not in "\r\n\t" for c in original
    ):
        return empty

    places = []
    for chunk in chunks:
        source = chunk.get("maps") if isinstance(chunk, dict) else None
        if not isinstance(source, dict):
            return empty
        name, url = source.get("title"), source.get("uri")
        if (not isinstance(name, str) or not 1 <= len(name) <= 240 or not name.strip()
                or any(unicodedata.category(c)[0] == "C" or c in "<>" for c in name)
                or not _source_url(url)):
            return empty
        places.append({"name": name, "url": url})

    encoded = original.encode("utf-8")
    part_bytes = {}
    position = 0
    for index, part in enumerate(parts):
        if part.get("thought") is not True:
            data = part["text"].encode("utf-8")
            part_bytes[index] = position, data
            position += len(data)
    coverage = [bytearray(len(encoded)) for _ in places]
    supports = metadata.get("groundingSupports", [])
    if not isinstance(supports, list):
        return empty
    if supports:
        cited = set()
        for support in supports:
            indices = support.get("groundingChunkIndices") if isinstance(support, dict) else None
            if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < len(chunks) for i in indices):
                return empty
            cited.update(indices)
            if len(set(indices)) == 1:
                span = _support_range(support.get("segment"), part_bytes, encoded)
                if span:
                    start, end = span
                    coverage[indices[0]][start:end] = b"\1" * (end - start)
        if cited != set(range(len(chunks))):
            return empty

    sources_by_name = {}
    for i, place in enumerate(places):
        sources_by_name.setdefault(_name(place["name"]), []).append(i)
    seen = set()
    incomplete_address = False
    position = 0
    for line in original.splitlines(keepends=True):
        if line.strip():
            name, grounded = _grounded_line(line.rstrip("\r\n"), position, places, sources_by_name, coverage, names_only)
            seen.add(name)
            if name is not None and not grounded:
                incomplete_address = True
        position += len(line.encode("utf-8"))
    if seen != sources_by_name.keys():
        return empty
    if incomplete_address:
        if retry_partial and candidate.get("finishReason") == "STOP":
            raise _IncompleteAddressCoverage
        return empty
    return {"text": original, "places": places}


def hospitals(body):
    facilities, area, coordinates = _location(body)
    location = "near me" if coordinates is not None else f'in or near the city or postal area "{area}"'
    payload = {
        "systemInstruction": {"parts": [{"text": DIRECTORY_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": f"Find {facilities} {location}."}]}],
        "tools": [{"googleMaps": {}}],
        "generationConfig": {"maxOutputTokens": 1536},
    }
    if coordinates is not None:
        lat, lng = coordinates
        payload["toolConfig"] = {"retrievalConfig": {"latLng": {"latitude": lat, "longitude": lng}}}
    requested_model = MAPS_MODEL
    reply = gemini_online.generate(requested_model, payload)
    try:
        result = _directory(reply, retry_partial=True)
    except _IncompleteAddressCoverage:
        # Abbreviated street names can split Google's citation across the period.
        # Make a fresh request with the same location and no prior Maps content.
        names_request = {**payload, "systemInstruction": {"parts": [{"text": NAMES_ONLY_INSTRUCTION}]}}
        reply = gemini_online.generate(requested_model, names_request)
        result = _directory(reply, names_only=True)
    version = reply.get("modelVersion") if isinstance(reply, dict) else None
    version = version.removeprefix("models/") if isinstance(version, str) else None
    return {**result, "model": version if version in KNOWN_MAPS_MODELS else requested_model}
