"use strict";

const examples = {
  dizzy: "Dizzy since this morning. Denies chest pain. BP 108/68. ECG ordered, result pending.",
  meds: "Walk-in visit for light-headedness on standing for two days. No fainting or chest pain. Her father has type 2 diabetes; she reports she has never been diagnosed with diabetes. Takes amlodipine 5 mg every morning. She stopped hydrochlorothiazide last month. Says she used to take iron; unsure when she last took it. Seated BP 112/70, pulse 82. Standing BP was not recorded. Blood count sent, result pending.",
  allergy: "Seen for an itchy rash on both forearms since yesterday. Denies wheeze or lip swelling. Temperature 36.8 C. Oxygen saturation was not measured. Patient recalls a rash as a child after an antibiotic; thinks it may have been penicillin. No records to confirm the drug. New detergent at home; clinician documented possible contact dermatitis.",
  postop: 'Evening handoff, first postoperative day. The bedside nurse measured BP 108/68 at 18:20 and pulse 88. The patient reports light-headedness when standing and denies chest pain. Her partner reports she fainted at home last month; the patient cannot recall that event. Surgical note documents an uncomplicated appendectomy yesterday. The chart says home metformin is held for this admission. The medication record shows ondansetron 4 mg IV once at 17:10. Lab says haemoglobin is 112 g/L; creatinine was drawn at 18:00 and is pending. The on-call clinician wrote "possible dehydration." No ECG has been performed. The patient denies drug allergies, while an old chart lists "penicillin? rash"; the discrepancy remains unresolved.',
  referral: "Intermittent chest pain and throat discomfort. Symptoms worsened, prompting a CT scan. The scan showed a mass in the anterior mediastinum and enlarged lymph nodes nearby. The clinician arranged an urgent hospital referral for suspected malignancy."
};

const find = (id) => document.getElementById(id);
const note = find("note");
const form = find("handover-form");
const draft = find("draft");
const draftPlaceholder = find("draft-placeholder");
const findings = find("findings");
const findingsTable = find("findings-table");
const findingsStatus = find("findings-status");
const menu = find("examples");
const generate = find("generate");
const clear = find("clear");
const copy = find("copy");
const count = find("note-count");
const exampleSource = find("example-source");
const feedback = find("feedback");
const status = find("model-status");
const limit = 8000;
let ready = false;
let busy = false;
let reportText = "";

function updateControls() {
  const length = Array.from(note.value).length;
  count.textContent = length.toLocaleString("en-US") + " / 8,000";
  exampleSource.hidden = note.value !== examples.referral;
  count.dataset.error = String(length > limit);
  note.setAttribute("aria-invalid", String(length > limit));
  note.readOnly = busy;
  generate.disabled = busy || !ready || !note.value.trim() || length > limit;
  clear.disabled = busy || !note.value;
  copy.disabled = !reportText;
  menu.hidden = busy;
  generate.textContent = busy ? "Generating…" : "Generate handover";
  status.dataset.state = busy ? "busy" : ready ? "ready" : "waiting";
  status.lastElementChild.textContent = busy ? "Generating locally" : ready ? "Ready for local generation" : "Waiting for local models";
}

function setFeedback(message, error = false) {
  feedback.textContent = message;
  feedback.dataset.error = String(error);
}

function resetDraft() {
  reportText = "";
  draft.replaceChildren();
  find("excerpts").replaceChildren();
  find("evidence").open = false;
  find("evidence").hidden = true;
  draft.hidden = true;
  draftPlaceholder.hidden = false;
  delete draftPlaceholder.dataset.error;
  draftPlaceholder.textContent = "Your draft will appear here after you generate a handover.";
  findings.hidden = true;
  findingsTable.hidden = true;
  findingsTable.tBodies[0].replaceChildren();
  findingsStatus.textContent = "";
  delete findingsStatus.dataset.error;
  copy.textContent = "Copy text";
  find("announcement").textContent = "";
  window.handoverOnline?.reset();
}

function onEdit() {
  resetDraft();
  setFeedback(Array.from(note.value).length > limit ? "Shorten the note to 8,000 characters or fewer." : "", true);
  updateControls();
}

// Keep all model-supplied text as text nodes, including strings that resemble markup.
function showDraft(report) {
  if (!report || !Array.isArray(report.paragraphs) || !report.paragraphs.length ||
      typeof report.text !== "string" || !report.text.trim()) {
    throw new Error("The local model returned an incomplete handover. Please try again.");
  }
  const paragraphs = document.createDocumentFragment();
  const evidence = document.createDocumentFragment();
  const reviewNotes = [];
  for (const [index, item] of report.paragraphs.entries()) {
    if (!item || typeof item.text !== "string" || !item.text.trim() || !Array.isArray(item.evidence) ||
        !item.evidence.length || !item.evidence.every((text) => typeof text === "string")) {
      throw new Error("The local model returned an unreadable handover. Please try again.");
    }
    const paragraph = document.createElement("p");
    paragraph.textContent = item.text;
    paragraphs.append(paragraph);
    if (item.review) {
      const warning = document.createElement("aside");
      warning.className = "review-note";
      warning.textContent = "Review needed. " + item.review;
      paragraphs.append(warning);
      reviewNotes.push("Paragraph " + (index + 1) + " — " + item.review);
    }
    if (report.paragraphs.length > 1) {
      const heading = document.createElement("h3");
      heading.textContent = "Paragraph " + (index + 1);
      evidence.append(heading);
    }
    const list = document.createElement("ul");
    for (const quote of item.evidence) {
      const entry = document.createElement("li");
      entry.textContent = quote;
      list.append(entry);
    }
    evidence.append(list);
  }
  draft.replaceChildren(paragraphs);
  find("excerpts").replaceChildren(evidence);
  find("evidence").hidden = false;
  find("evidence").open = reviewNotes.length > 0;
  reportText = report.text;
  if (reviewNotes.length) reportText += "\n\nApp review notes\n" + reviewNotes.join("\n");
  draftPlaceholder.hidden = true;
  draft.hidden = false;
  find("announcement").textContent = "Handover draft ready.";
}

function showFindings(report) {
  const sections = report?.sections;
  if (!Array.isArray(sections) || sections.length !== 7) {
    throw new Error("The model returned an incomplete findings table. Try generating again.");
  }
  const rows = document.createDocumentFragment();
  for (const section of sections) {
    if (!section || typeof section.title !== "string" || !section.title.trim() ||
        !Array.isArray(section.items) || !section.items.every(item => typeof item === "string" && item.trim())) {
      throw new Error("The model returned an unreadable findings table. Try generating again.");
    }
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = section.title;
    row.append(heading);
    const cell = row.insertCell();
    for (const item of section.items) {
      const entry = document.createElement("p");
      entry.textContent = item;
      cell.append(entry);
    }
    if (!section.items.length) {
      cell.className = "empty";
      cell.textContent = "No item extracted.";
    }
    rows.append(row);
  }
  findingsTable.tBodies[0].replaceChildren(rows);
  findingsTable.hidden = false;
  findingsStatus.textContent = "";
}

async function requestOutput(endpoint, source) {
  let response, result;
  try {
    response = await fetch(endpoint, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      cache: "no-store",
      redirect: "error",
      body: JSON.stringify({note: source})
    });
    result = await response.json();
  } catch {
    throw new Error("The local assistant did not respond. Check its terminal window and try again.");
  }
  if (!response.ok) throw new Error(result?.error || "Generation failed. Please try again.");
  return result;
}

async function checkModel() {
  if (busy) return;
  try {
    const response = await fetch("/api/status", {cache: "no-store", redirect: "error"});
    const data = response.ok ? await response.json() : null;
    ready = data?.ready === true;
    for (const [task, title] of [["draft", "Draft model"], ["findings", "Findings model"]]) {
      const credit = find(task + "-model-credit");
      const name = data?.models?.[task];
      credit.textContent = typeof name === "string" ? title + " · " + name : "";
      credit.hidden = !credit.textContent;
    }
  } catch {
    ready = false;
  }
  updateControls();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (generate.disabled) return;
  const source = note.value;
  resetDraft();
  busy = true;
  menu.open = false;
  draft.setAttribute("aria-busy", "true");
  draftPlaceholder.textContent = "Reading the note on this device…";
  const started = performance.now();
  setFeedback("Generating on this device…");
  updateControls();
  let phase = "Writing handover";
  const showProgress = () => {
    const seconds = Math.floor((performance.now() - started) / 1000);
    generate.textContent = phase + "… " + seconds + " s";
  };
  showProgress();
  const waitTimer = window.setInterval(showProgress, 1000);
  let narrative;
  let structured;
  try {
    const report = await requestOutput("/api/report", source);
    showDraft(report);
    narrative = report;
    copy.disabled = false;
    if (window.matchMedia("(max-width: 760px)").matches) find("draft-title").focus();
  } catch (error) {
    draftPlaceholder.textContent = error.message;
    draftPlaceholder.dataset.error = "true";
  }
  draft.removeAttribute("aria-busy");

  // Render the draft before the second local pass reads the original note.
  phase = "Extracting findings";
  showProgress();
  findings.hidden = false;
  findingsStatus.textContent = "Extracting findings from the source note on this device…";
  try {
    const report = await requestOutput("/api/handover", source);
    showFindings(report);
    structured = report;
  } catch (error) {
    findingsStatus.textContent = error.message;
    findingsStatus.dataset.error = "true";
  } finally {
    clearInterval(waitTimer);
    busy = false;
    updateControls();
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    if (reportText && !findingsTable.hidden) {
      setFeedback("Handover and findings generated on this device in " + seconds + " s.");
    } else if (reportText) {
      setFeedback("Handover ready. Findings extraction failed.", true);
    } else if (!findingsTable.hidden) {
      setFeedback("Extracted findings ready. Handover generation failed.", true);
    } else {
      setFeedback("The handover and findings could not be generated.", true);
    }
    if (note.value === source) window.handoverOnline?.show(source, narrative, structured, reportText);
    void checkModel();
  }
});

note.addEventListener("input", onEdit);
note.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    if (!generate.disabled) form.requestSubmit();
  }
});
clear.addEventListener("click", () => {
  note.value = "";
  onEdit();
  note.focus();
});
menu.addEventListener("click", (event) => {
  const chosen = event.target.closest("button[data-example]");
  if (!chosen || busy) return;
  if (note.value.trim() && !Object.values(examples).includes(note.value) &&
      !window.confirm("Replace the current note with this example?")) return;
  note.value = examples[chosen.dataset.example];
  menu.open = false;
  onEdit();
  note.focus();
});
document.addEventListener("click", (event) => {
  if (menu.open && !menu.contains(event.target)) menu.open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && menu.open) {
    menu.open = false;
    menu.querySelector("summary").focus();
  }
});
copy.addEventListener("click", async () => {
  if (!reportText) return;
  const textToCopy = reportText;
  // Synchronous copy also works in local browsers that pause the Clipboard
  // API for a permissions dialog. Keep the exact plain-text section breaks.
  const transfer = document.createElement("textarea");
  transfer.className = "sr-only";
  transfer.value = textToCopy;
  transfer.readOnly = true;
  document.body.append(transfer);
  transfer.select();
  try {
    if (!document.execCommand("copy")) await navigator.clipboard.writeText(textToCopy);
    if (textToCopy !== reportText) return;
    copy.textContent = "Copied";
    find("announcement").textContent = "Handover copied as plain text.";
  } catch {
    if (textToCopy !== reportText) return;
    const range = document.createRange();
    range.selectNodeContents(draft);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    setFeedback("Clipboard access is unavailable. The draft is selected for manual copying.");
  } finally {
    transfer.remove();
    if (textToCopy === reportText) copy.focus({preventScroll: true});
  }
});

void checkModel();
window.setInterval(() => { if (!document.hidden) void checkModel(); }, 5000);
