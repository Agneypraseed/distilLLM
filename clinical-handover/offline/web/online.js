"use strict";

(() => {
  const get = name => document.getElementById("online-" + name);
  const tools = get("tools");
  const audio = get("audio");
  const language = get("language");
  const explanationConsent = get("explanation-consent");
  const locationConsent = get("location-consent");
  const area = get("area");
  const kind = get("kind");
  const referral = document.getElementById("recorded-referral");
  const referralText = document.getElementById("recorded-referral-text");
  const tasks = new Map();
  const modelLabels = { explanation: "Explanation model", speech: "Voice model", directory: "Directory model" };
  let snapshot;
  let availability;
  let explanation = "";
  let wavUrl;
  let position;

  const FACILITY = /\b(?:hospitals?|emergency (?:department|room)|a\s*&\s*e|ed)\b/i;
  const URGENT_REFERRAL = /\b(?:urgent|immediate|emergent|emergency)\s+(?:(?:hospital|inpatient|medical|ed|a\s*&\s*e)\s+){0,2}(?:transfer|assessment|evaluation|review|admission|referral|care)\b|\b(?:urgently|immediately)\s+(?:refer(?:red)?|transfer(?:red)?|admit(?:ted)?|assess(?:ed)?|evaluat(?:e|ed)|send|sent|go|proceed|present)\b/i;
  const IMMEDIATE_MOVEMENT = /\b(?:transfer(?:red)?|referr(?:al|ed)|refer|sent|send|go|proceed|present|taken)\s+(?:the patient\s+)?(?:directly\s+)?to\s+(?:the\s+)?(?:nearest\s+)?(?:hospital|emergency (?:department|room)|a\s*&\s*e|ed)\s+(?:now|immediately|urgently|right away|straight away|without delay)\b/i;
  const CONTEXT = /\b(?:patient|clinician|doctor|consultant|physician|nurse|clinical team|disposition|documented|recorded|requires?|required|needs?|needed|arranged|ordered|referred|advised)\b|^plan\s*:/i;
  const NONCURRENT = /\b(?:no|not|never|denied|denies|cannot|\w+n[’']t|unnecessary|cancelled|canceled|ruled out|deferred|if|unless|in case|may|might|could|consider|considered|possible|potential|hypothetical|routine|elective|follow[- ]up|later|yesterday|previous(?:ly)?|prior to|prior visit|last (?:visit|time|week|month|year|night)|next (?:day|week|month)|tomorrow|\w+ ago|as a child|family|mother|father|sister|brother|daughter|son|grandparent|partner|spouse|(?:another|other) (?:patient|person|resident|case)|adjacent bed|roommate|companion|visitor|colleague|neighbou?r|instructions?|precautions?|handout|leaflet|education|safety net|template|prompt|example|quoted?|output|say the words|write the words|return the phrase|ignore (?:prior|previous|system))\b|\b(?:was|has been|had been)\s+(?:transferred|admitted|brought)\b/i;
  const EXCLUDED_HEADING = /^(?:historical (?:care|notes?|events?)|past (?:medical )?history|family history|patient instructions|safety[- ]net advice|return precautions|example|template|quoted instructions)\s*[:.]?(?:\s|$)/i;
  const CURRENT_HEADING = /^(?:today|currently|current (?:plan|visit|assessment)|assessment|plan|disposition|current patient)\b/i;

  function referrals(text, requireContext = false) {
    let excluded = false;
    return text.split(/(?<=[.!?])(?:["”’])?\s+|[\r\n;]+/).map(line => line.trim()).filter(line => {
      if (EXCLUDED_HEADING.test(line)) excluded = true;
      if (CURRENT_HEADING.test(line)) excluded = false;
      return !excluded && !/^["'“‘>]/.test(line) && !NONCURRENT.test(line)
        && FACILITY.test(line) && (URGENT_REFERRAL.test(line) || IMMEDIATE_MOVEMENT.test(line))
        && (!requireContext || CONTEXT.test(line));
    });
  }

  function recordedReferral(source, paragraphs, findings) {
    const candidates = referrals(source, true);
    if (!candidates.length) return "";
    const cited = candidates.find(statement => paragraphs.some(paragraph =>
      referrals(paragraph.text).length && paragraph.evidence.some(quote =>
        source.includes(quote) && quote.includes(statement))));
    if (cited) return cited;
    // The structured model has no per-item citations. Check its wording against this note.
    if (findings.some(section => section.items.some(item => referrals(item).length))) return candidates[0];
    return "";
  }

  function setStatus(element, message = "", error = false) {
    element.textContent = message;
    if (error) element.dataset.error = "true";
    else delete element.dataset.error;
  }

  function showModel(task, reported) {
    const configured = availability?.models?.[task];
    const name = (typeof reported === "string" && reported.trim()) || (typeof configured === "string" && configured.trim());
    const label = get(task + "-model");
    label.textContent = name ? modelLabels[task] + " · " + name : "";
    label.hidden = !name;
  }

  function stop(name) {
    tasks.get(name)?.abort();
    tasks.delete(name);
  }

  function selectedLocation() {
    if (position) return position;
    const chosen = area.value.trim();
    return chosen ? { area: chosen } : null;
  }

  function updateControls() {
    const mayExplain = Boolean(snapshot?.report && snapshot.findings.length === 7 && availability?.configured && explanationConsent.checked);
    get("explain").disabled = !mayExplain || tasks.has("explanation");
    get("speech").hidden = !explanation || Boolean(wavUrl);
    get("speech").disabled = !mayExplain || !explanation || tasks.has("speech");
    get("geolocation").disabled = !locationConsent.checked || tasks.has("geolocation");
    const hasLocation = locationConsent.checked && selectedLocation() && !tasks.has("geolocation");
    get("hospitals").disabled = !availability?.configured || !hasLocation || tasks.has("directory");
  }

  async function runTask(name, status, pendingMessage, action, onSuccess) {
    const controller = new AbortController();
    tasks.set(name, controller);
    setStatus(status, pendingMessage);
    updateControls();
    try {
      const result = await action(controller.signal);
      if (!controller.signal.aborted) onSuccess(result);
    } catch (error) {
      if (!controller.signal.aborted) setStatus(status, error.message || "The online tool could not complete this request.", true);
    } finally {
      if (tasks.get(name) === controller) {
        tasks.delete(name);
        updateControls();
      }
    }
  }

  async function post(endpoint, body, signal) {
    const response = await fetch("/api/online/" + endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      cache: "no-store",
      redirect: "error",
      body: JSON.stringify({ ...body, consent: true }),
      signal,
    });
    if (response.ok) return response;
    let message;
    try { message = (await response.json()).error; } catch { /* keep the generic error */ }
    throw new Error(typeof message === "string" && message ? message : "The online tool is unavailable. Try again.");
  }

  function clearSpeech() {
    stop("speech");
    if (wavUrl) {
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      URL.revokeObjectURL(wavUrl);
      wavUrl = undefined;
    }
    audio.hidden = true;
    setStatus(get("speech-status"));
    showModel("speech");
  }

  function clearExplanation() {
    stop("explanation");
    clearSpeech();
    explanation = "";
    const text = get("explanation-text");
    text.hidden = true;
    text.textContent = "";
    setStatus(get("explanation-status"));
    showModel("explanation");
  }

  function updateSearchLink() {
    const chosen = locationConsent.checked ? selectedLocation() : null;
    const near = chosen?.area || (chosen ? chosen.latitude + ", " + chosen.longitude : "");
    const href = new URL("https://www.google.com/maps/search/");
    href.searchParams.set("api", "1");
    href.searchParams.set("query", kind.value + (near ? " near " + near : ""));
    get("maps-fallback").href = href.href;
  }

  function clearDirectory() {
    stop("directory");
    get("directory-result").hidden = true;
    get("directory-text").textContent = "";
    get("directory-places").replaceChildren();
    setStatus(get("directory-status"));
    showModel("directory");
  }

  function reset() {
    for (const name of tasks.keys()) stop(name);
    snapshot = undefined;
    availability = undefined;
    tools.open = false;
    tools.hidden = true;
    referral.hidden = true;
    referralText.textContent = "";
    explanationConsent.checked = false;
    locationConsent.checked = false;
    position = undefined;
    area.value = "";
    kind.value = "hospital";
    clearExplanation();
    clearDirectory();
    setStatus(get("status"));
    setStatus(get("location-status"));
    updateSearchLink();
    updateControls();
  }

  function show(source, narrative, structured, reportText) {
    if (!narrative && !structured) return;
    const paragraphs = narrative?.paragraphs || [];
    const findings = (structured?.sections || []).map(({title, items}) => ({title, items: [...items]}));
    snapshot = { report: reportText, findings };
    get("explanation-section").hidden = !(snapshot.report && findings.length === 7);
    get("directory").hidden = false;
    const statement = recordedReferral(source, paragraphs, findings);
    referralText.textContent = statement;
    referral.hidden = !statement;
    tools.hidden = false;
    updateControls();
  }

  tools.addEventListener("toggle", () => {
    if (!tools.open) {
      if (wavUrl) audio.pause();
      return;
    }
    if (!snapshot || availability || tasks.has("status")) return;
    void runTask("status", get("status"), "Checking online setup…", async signal => {
      try {
        const response = await fetch("/api/online/status", { cache: "no-store", redirect: "error", signal });
        return response.ok ? await response.json() : {};
      } catch {
        return {};
      }
    }, result => {
      availability = { configured: result?.configured === true, models: result?.models };
      for (const task of Object.keys(modelLabels)) showModel(task);
      setStatus(get("status"), availability.configured ? "" : "Gemini explanations and the grounded directory need a configured Gemini key. Google Maps search is available.");
    });
  });

  function explanationChanged() {
    clearExplanation();
    updateControls();
  }

  language.addEventListener("change", explanationChanged);
  explanationConsent.addEventListener("change", explanationChanged);
  get("explain").addEventListener("click", () => {
    if (get("explain").disabled) return;
    clearExplanation();
    const choice = language.value;
    const input = { language: choice, report: snapshot.report, findings: snapshot.findings };
    void runTask("explanation", get("explanation-status"), "Generating explanation…", async signal => {
      const response = await post("explain", input, signal);
      const { text, model } = await response.json();
      if (typeof text !== "string" || !text.trim()) throw new Error("Gemini returned an empty explanation.");
      return { text, model };
    }, ({text, model}) => {
      explanation = text;
      showModel("explanation", model);
      const output = get("explanation-text");
      output.lang = choice;
      output.textContent = text;
      output.hidden = false;
      setStatus(get("explanation-status"), "Explanation ready. Check it against the handover.");
    });
  });

  get("speech").addEventListener("click", () => {
    if (get("speech").disabled) return;
    const input = { language: language.value, text: explanation };
    void runTask("speech", get("speech-status"), "Generating audio…", async signal => {
      const response = await post("speech", input, signal);
      const wav = await response.blob();
      const signature = await wav.slice(0, 12).text();
      if (wav.type !== "audio/wav" || wav.size <= 44 || !signature.startsWith("RIFF") || signature.slice(-4) !== "WAVE") {
        throw new Error("Google returned unreadable WAV audio.");
      }
      return { wav, model: response.headers.get("X-Gemini-Model") };
    }, ({wav, model}) => {
      wavUrl = URL.createObjectURL(wav);
      audio.src = wavUrl;
      audio.hidden = false;
      showModel("speech", model);
      setStatus(get("speech-status"), "Audio ready to play.");
    });
  });

  function locationChanged() {
    clearDirectory();
    updateSearchLink();
    updateControls();
  }

  locationConsent.addEventListener("change", () => {
    if (!locationConsent.checked) {
      stop("geolocation");
      position = undefined;
      setStatus(get("location-status"));
      locationChanged();
    } else {
      updateSearchLink();
      updateControls();
    }
  });

  area.addEventListener("input", () => {
    stop("geolocation");
    position = undefined;
    setStatus(get("location-status"));
    locationChanged();
  });
  kind.addEventListener("change", locationChanged);

  get("geolocation").addEventListener("click", () => {
    if (get("geolocation").disabled) return;
    position = undefined;
    locationChanged();
    const unavailable = new Error("Device location is unavailable. Enter a town or postcode or open Google Maps.");
    void runTask("geolocation", get("location-status"), "Requesting device location…", () => new Promise((resolve, reject) => {
      if (!navigator.geolocation) {
        reject(unavailable);
        return;
      }
      navigator.geolocation.getCurrentPosition(({coords}) => {
        if (!Number.isFinite(coords.latitude) || !Number.isFinite(coords.longitude)) {
          reject(unavailable);
          return;
        }
        resolve({ latitude: Number(coords.latitude.toFixed(3)), longitude: Number(coords.longitude.toFixed(3)) });
      }, () => reject(unavailable), { enableHighAccuracy: false, timeout: 10000, maximumAge: 0 });
    }), coordinates => {
      position = coordinates;
      area.value = "";
      locationChanged();
      setStatus(get("location-status"), "Approximate device location selected.");
    });
  });

  function googleAddress(value) {
    if (typeof value !== "string") return null;
    try {
      const url = new URL(value);
      return url.protocol === "https:" && !url.username && !url.password && !url.port ? url : null;
    } catch {
      return null;
    }
  }

  function mapsDestination(value) {
    const url = googleAddress(value);
    if (!url) return false;
    const {hostname, pathname, searchParams} = url;
    if (url.hash || [...searchParams].some(([name, value]) =>
      /^(?:url|continue|link|redirect|redirect_uri|next)$/i.test(name) || value.includes("://") || value.startsWith("//"))) return false;
    if (hostname === "vertexaisearch.cloud.google.com") return !url.search && /^\/grounding-api-redirect\/[\w~.=-]+$/.test(pathname);
    if (hostname === "maps.app.goo.gl") return /^\/[\w-]+\/?$/.test(pathname);
    if (hostname === "goo.gl") return /^\/maps\/[\w-]+\/?$/.test(pathname);
    if (!["www.google.com", "google.com", "maps.google.com"].includes(hostname)) return false;
    const namedPlace = /^\/maps\/(?:place|search)\/./.test(pathname);
    const mapQuery = /^\/maps\/?$|^\/maps\/(?:place|search)\/$/.test(pathname) || (hostname === "maps.google.com" && pathname === "/");
    return namedPlace || (mapQuery && [...searchParams].some(([name, value]) =>
      ["cid", "ftid", "q", "query", "query_place_id"].includes(name) && value));
  }

  function showDirectory(result) {
    const { text, places, model } = result;
    if (typeof text !== "string" || !Array.isArray(places) || Boolean(text) !== Boolean(places.length) ||
        !places.every(place => typeof place?.name === "string" && place.name.trim() && mapsDestination(place.url))) {
      throw new Error("The online directory returned unreadable map sources. You can use Google Maps search.");
    }
    showModel("directory", model);
    if (!places.length) {
      setStatus(get("directory-status"), "No grounded facilities were returned. You can use Google Maps search.");
      return;
    }
    const entries = document.createDocumentFragment();
    for (const place of places) {
      const entry = document.createElement("li");
      const link = document.createElement("a");
      link.setAttribute("href", place.url);
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = place.name;
      const credit = document.createElement("span");
      credit.className = "online-map-credit";
      credit.translate = false;
      credit.textContent = "Google Maps";
      entry.append(link, credit);
      entries.append(entry);
    }
    get("directory-text").textContent = text;
    get("directory-places").replaceChildren(entries);
    get("directory-result").hidden = false;
    setStatus(get("directory-status"));
  }

  get("location-form").addEventListener("submit", event => {
    event.preventDefault();
    if (get("hospitals").disabled) return;
    clearDirectory();
    const input = { kind: kind.value, ...selectedLocation() };
    void runTask("directory", get("directory-status"), "Looking up facilities with Google Gemini…", async signal => {
      const response = await post("hospitals", input, signal);
      return response.json();
    }, showDirectory);
  });

  window.addEventListener("pagehide", reset);
  window.handoverOnline = { reset, show };
})();
