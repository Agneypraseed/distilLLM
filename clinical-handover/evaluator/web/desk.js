"use strict";

const $ = id => document.getElementById(id);
const rubric = {
  preserved: "All required details are conveyed and all claims are supported.",
  contradicted: "A statement directly conflicts with the source.",
  partial: "A detail is lost, but part of the required fact remains.",
  omitted: "The required fact is absent.",
  unsupported: "The handover adds a claim the source does not establish.",
};
const routeNames = {pass: "Passed", flag: "Flagged", review: "For review"};
const splits = {all: "All cases", development: "Development", evaluation: "Evaluation"};
const pageSize = 10;
const state = {
  tab: "benchmark", split: "all", policy: "label", page: 0, order: 0,
  reviews: {}, practice: {}, exercise: null, inbox: [], version: 0,
};
let run;

function el(tag, text, cls) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}

function action(text, handler, cls) {
  const button = el("button", text, cls);
  button.type = "button";
  button.onclick = handler;
  return button;
}

function title(value) {
  return value ? value[0].toUpperCase() + value.slice(1) : "Unavailable";
}

function score(prediction) {
  if (!prediction || prediction.error) return "—";
  // Truncate for display so that 89.99 never looks as if it cleared 90.
  const value = prediction.score;
  if (value === 1) return "100%";
  const tenths = Math.min(999, Math.floor(value * 1000));
  return `${(tenths / 10).toFixed(1)}%`;
}

function badge(route, text = routeNames[route]) {
  const tag = el("span", undefined, "tag");
  tag.dataset.route = route;
  tag.append(el("i"), text);
  return tag;
}

async function request(path, data) {
  const response = await fetch(path, data ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  } : {});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Could not read the local response.");
  return result;
}

function sessionKey(kind) {
  return `handover.${kind}.${run.run_id}`;
}

function restore(kind) {
  try {
    const saved = JSON.parse(sessionStorage.getItem(sessionKey(kind)) || "{}");
    for (const {id} of run.rows) {
      if (Object.hasOwn(rubric, saved[id])) state[kind][id] = saved[id];
    }
  } catch { /* The in-memory session still works with browser storage disabled. */ }
}

function remember(kind, row, label) {
  state[kind][row.id] = label;
  try {
    sessionStorage.setItem(sessionKey(kind), JSON.stringify(state[kind]));
  } catch { /* Only save choices for the lifetime of this page. */ }
}

function threshold() {
  return $("threshold").valueAsNumber;
}

function proposal(row) {
  return run.policies[state.policy].proposals[row.id];
}

function route(row) {
  const vote = proposal(row);
  return vote && vote.score >= threshold() / 100 ? vote.action : "review";
}

function selected() {
  return run.rows.filter(row => state.split === "all" || row.split === state.split);
}

function lineChart() {
  if (state.tab !== "benchmark" || !run) return;
  const svg = $("plot");
  const width = svg.clientWidth;
  const height = svg.clientHeight;
  if (!width || !height) return;
  const points = run.policies[state.policy].sweeps[state.split];
  const max = points[0].total;
  const cutoff = threshold();
  const x = t => 32 + t / 100 * (width - 51);
  const y = n => height - 23 - (n / max) * (height - 39);
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("aria-label", `At threshold ${cutoff}, ${points[cutoff].review} answers need review and ${points[cutoff].missed} errors pass.`);
  function paint(name, attrs, value) {
    const item = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [k, v] of Object.entries(attrs)) item.setAttribute(k, v);
    if (value !== undefined) item.textContent = value;
    svg.append(item);
  }
  for (let i = 0; i <= 5; i++) {
    const n = Math.round(max * i / 5);
    paint("line", {x1: x(0), y1: y(n), x2: x(100), y2: y(n), stroke: "#e5e9f2"});
    paint("text", {x: 24, y: y(n) + 4, "text-anchor": "end"}, n);
    paint("text", {x: x(i * 20), y: height - 3, "text-anchor": "middle"}, i * 20);
  }
  paint("line", {x1: x(cutoff), x2: x(cutoff), y1: y(max), y2: y(0),
    stroke: "#7971aa", "stroke-dasharray": "4 4"});
  for (const [key, color] of [["review", "var(--review)"], ["missed", "var(--miss)"]]) {
    const coords = points.map(p => `${x(p.threshold)},${y(p[key])}`);
    paint("path", {d: "M" + coords.join(" L"), stroke: color});
    paint("circle", {cx: x(cutoff), cy: y(points[cutoff][key]), r: 5, fill: color,
      stroke: "white", "stroke-width": 2});
  }
  svg.onclick = event => {
    const clicked = event.clientX - svg.getBoundingClientRect().left;
    $("threshold").value = Math.round((clicked - x(0)) * 100 / (x(100) - x(0)));
    changeThreshold();
  };
}

function overview() {
  const stats = run.policies[state.policy].sweeps[state.split][threshold()];
  $("rule-note").textContent = state.policy === "issue" ?
    "Compare preserved against all four error scores combined. This exploratory rule affects saved answers only." :
    "Send scores below the threshold to a person. Scores reflect the model’s top label and can be overconfident.";
  $("cutoff").value = threshold() + "%";
  for (const [i, key] of Object.keys(routeNames).entries()) {
    $("n-" + key).textContent = stats[key];
    const part = $("distribution").children[i];
    part.hidden = !stats[key];
    part.style.flex = stats[key];
  }
  $("missed").textContent = stats.missed;
  $("missed").dataset.alert = stats.missed > 0;
  $("missed-info").textContent = stats.pass ? `Of ${stats.pass} passed answers` : "No answers passed";
  $("caught").textContent = stats.caught;
  $("caught-info").textContent = `Of ${stats.defective} flawed answers`;
  $("false").textContent = stats.false_flags;
  $("false-info").textContent = `Of ${stats.total - stats.defective} faithful answers`;
  $("accuracy").textContent = `${+(100 * stats.exact_label_accuracy).toFixed(1)}%`;
  $("accuracy-info").textContent = `${stats.exact} of ${stats.total} before routing`;
  $("breakdown").replaceChildren();
  for (const [label, counts] of Object.entries(byLabel())) {
    const row = action("", () => {
      $("label").value = label;
      $("route").value = "all";
      $("search").value = "";
      firstPage();
      $("explorer").scrollIntoView({block: "start"});
    }, "grid-row");
    row.setAttribute("aria-label", `${title(label)}, ${counts.exact} of ${counts.total} exact, ${counts.pass} passed, ${counts.flag} flagged, ${counts.review} for review`);
    row.append(el("span", title(label)), el("span", `${counts.exact} / ${counts.total}`));
    for (const key of Object.keys(routeNames)) row.append(el("span", counts[key]));
    $("breakdown").append(row);
  }
  lineChart();
}

function byLabel() {
  const grouped = {};
  for (const key of Object.keys(rubric)) grouped[key] = {total: 0, exact: 0, pass: 0, flag: 0, review: 0};
  for (const row of selected()) {
    const group = grouped[row.expected];
    group.total++;
    group[route(row)]++;
    if (row.expected === row.prediction.label) group.exact++;
  }
  return grouped;
}

function filtered() {
  const query = $("search").value.trim().toLowerCase();
  const queue = state.tab === "queue";
  const rows = selected().filter(row => {
    const actual = route(row);
    if (query && ![row.title, row.id, row.source, row.context, row.focus, row.answer].some(
      part => part.toLowerCase().includes(query))) return false;
    if (queue) {
      if (actual !== "review") return false;
      const progress = state.reviews[row.id] ? "done" : "open";
      return ["all", progress].includes($("progress").value);
    }
    if (!["all", row.expected].includes($("label").value)) return false;
    switch ($("route").value) {
      case "miss": return actual === "pass" && row.expected !== "preserved";
      case "false": return actual === "flag" && row.expected === "preserved";
      case "mismatch": return row.expected !== row.prediction.label;
      default: return ["all", actual].includes($("route").value);
    }
  });
  if (state.order && !queue) {
    rows.sort((a, b) => state.order * ((proposal(a)?.score ?? -1) - (proposal(b)?.score ?? -1)));
  }
  return rows;
}

function table() {
  const queue = state.tab === "queue";
  const rows = filtered();
  state.page = Math.min(state.page, Math.max(Math.ceil(rows.length / pageSize) - 1, 0));
  const start = state.page * pageSize;
  const end = Math.min(start + pageSize, rows.length);
  const tbody = $("results");
  tbody.replaceChildren();
  $("table-title").textContent = queue ? "Review cases" : "Case explorer";
  $("route").hidden = $("label").hidden = queue;
  $("progress").hidden = !queue;
  $("route-title").textContent = queue ? "Status" : "Route";
  $("sort").textContent = "Route score " + ({1: "↑", "-1": "↓", 0: "↕"})[state.order];
  const headers = tbody.closest("table").tHead.rows[0].cells;
  headers[3].setAttribute("aria-sort", ({1: "ascending", "-1": "descending", 0: "none"})[state.order]);
  for (const col of [1, 2, 3]) headers[col].hidden = queue;
  for (const row of rows.slice(start, end)) {
    const tr = tbody.insertRow();
    const cell = tr.insertCell();
    const inspect = action(row.title, () => openRow(row));
    inspect.setAttribute("aria-label", `Inspect ${row.title}, ${row.id}`);
    cell.append(inspect, el("small", `${title(row.split)} · ${row.id}`));
    if (queue) {
      const done = state.reviews[row.id];
      tr.insertCell().append(badge(done ? "pass" : "review", done ? "Reviewed" : "Pending"));
    } else {
      const fields = [title(row.expected), title(row.prediction.label), score(proposal(row))];
      fields.forEach((value, i) => {
        const td = tr.insertCell();
        td.textContent = value;
        td.dataset.title = ["Reference", "Top label", "Route score"][i];
      });
      tr.insertCell().append(badge(route(row)));
    }
    tr.insertCell().textContent = "›";
    tr.onclick = event => {
      if (!event.target.closest("button")) inspect.click();
    };
  }
  $("empty").hidden = rows.length > 0;
  $("empty").textContent = queue && !$("search").value && $("progress").value === "open" ?
    "No pending reviews at this threshold." : "No matches. Try a different filter.";
  $("page-stats").textContent = rows.length ? `${start + 1}–${end} of ${rows.length} answers` : "0 answers";
  $("prev").disabled = start === 0;
  $("next").disabled = end === rows.length;
}

function reading(...sections) {
  const block = el("div", undefined, "reading");
  for (const [heading, text] of sections) block.append(el("h3", heading), el("p", text));
  return block;
}

function sources(row) {
  const note = reading(["Source context", row.context || "No context supplied."], ["Required fact", row.focus]);
  const answer = reading(["Candidate handover", row.answer]);
  answer.classList.add("answer");
  return [note, answer];
}

function modelResult(prediction, decision, cutoff, grouped) {
  const panel = el("div", undefined, "result");
  const heading = el("div", undefined, "line");
  heading.append(el("h3", "Model · " + title(prediction.label)), badge(decision));
  panel.append(heading);
  if (prediction.error) {
    panel.append(el("p", prediction.error));
  } else {
    if (grouped !== undefined) {
      const description = grouped?.action === "pass" ? "preserved" : "any error";
      panel.append(el("p", `Top label ${score(prediction)} · Threshold ${cutoff}%`));
      panel.append(el("p", grouped ? `Exploratory route · ${score(grouped)} for ${description}` :
        "No clear grouped decision. Send to review."));
    } else {
      panel.append(el("p", `Top label score ${score(prediction)} · Threshold ${cutoff}%`));
    }
    panel.append(el("p", rubric[prediction.label]));
    if (prediction.scores) {
      const details = el("details", undefined, "scores");
      details.append(el("summary", "Compare all five label scores"));
      for (const [label, value] of Object.entries(prediction.scores).sort((a, b) => b[1] - a[1])) {
        const row = el("div", undefined, "line");
        const bar = el("progress");
        bar.value = value;
        bar.setAttribute("aria-label", title(label));
        row.append(el("span", title(label)), bar, el("span", score({score: value})));
        details.append(row);
      }
      details.append(el("p", "These scores measure the model’s preference among five choices. Even the highest score can be wrong."));
      panel.append(details);
    }
  }
  return panel;
}

function recordedResult(row) {
  return modelResult(row.prediction, route(row), threshold(), state.policy === "issue" ? proposal(row) : undefined);
}

function verdict(row, choice) {
  const summary = el("div", undefined, "result");
  if (choice) {
    const matched = choice === row.expected;
    summary.append(el("h3", matched ? "You matched the reference" : "Your label differs from the reference"),
      el("p", `Your choice · ${title(choice)}`));
  }
  summary.append(el("h3", "Reference · " + title(row.expected)), el("p", rubric[row.expected]));
  if (row.expected !== "preserved") {
    const example = run.rows.find(item => item.source === row.source && item.expected === "preserved");
    const cues = {
      partial: "A detail lost from the source", omitted: "Missing source fact",
      contradicted: "Conflicting words in the answer", unsupported: "Added claim without a source",
    };
    const quote = run.cues[row.source][row.expected];
    summary.append(reading([cues[row.expected], "“" + quote + "”"], ["One faithful version", example.answer]));
  }
  return summary;
}

function choiceForm(row, kind, after, starting = "") {
  const form = el("form");
  const choices = el("fieldset", undefined, "pick");
  choices.append(el("legend", "How does the handover compare to the source?"));
  for (const [key, description] of Object.entries(rubric)) {
    const label = el("label");
    const radio = el("input");
    Object.assign(radio, {type: "radio", name: "choice", value: key, required: true, checked: starting === key});
    label.append(radio, el("b", title(key)), el("span", description));
    choices.append(label);
  }
  form.append(choices, el("button", kind === "practice" ? "Check my answer" : "Save review", "primary"));
  form.onsubmit = event => {
    event.preventDefault();
    const choice = new FormData(form).get("choice");
    if (kind === "inbox") row.choice = choice;
    else remember(kind, row, choice);
    after();
  };
  return form;
}

function openRow(row, edit = false) {
  const dialog = $("detail");
  const body = $("detail-body");
  $("detail-title").textContent = row.title;
  const queue = state.tab === "queue";
  const choice = row.local ? row.choice : state.reviews[row.id];
  const caption = row.local ? "Submitted in this tab · No reference label" : `${row.source} · ${row.id}`;
  body.replaceChildren(el("p", caption), ...sources(row));
  if (queue && (!choice || edit)) {
    body.append(choiceForm(row, row.local ? "inbox" : "reviews", () => {
      refresh();
      openRow(row);
    }, choice));
  } else {
    if (row.local) {
      body.append(el("h3", "Your review · " + title(choice)), el("p", rubric[choice]),
        modelResult(row.prediction, row.route, row.threshold));
    } else {
      body.append(verdict(row, choice), recordedResult(row));
    }
    const buttons = el("div", undefined, "actions");
    if (queue) {
      buttons.append(action("Edit review", () => openRow(row, true)));
      const next = row.local ? state.inbox.find(other => !other.choice) :
        filtered().find(other => !state.reviews[other.id]);
      if (next) buttons.append(action("Review next", () => openRow(next), "primary"));
      else buttons.append(action("Done", () => dialog.close(), "primary"));
    } else {
      buttons.append(action("Try in checker", () => {
        dialog.close();
        loadExample(row);
        changeTab("check");
      }));
    }
    const group = el("div", undefined, "result");
    group.append(buttons);
    body.append(group);
  }
  if (!dialog.open) dialog.showModal();
  else dialog.querySelector(".close").focus();
  dialog.scrollTop = 0;
}

function practice(next = false) {
  const rows = selected();
  const used = rows.filter(r => state.practice[r.id]);
  const matches = used.filter(r => r.expected === state.practice[r.id]).length;
  const remaining = rows.filter(r => !state.practice[r.id]);
  if (next || !rows.includes(state.exercise)) {
    const candidates = remaining.filter(r => r !== state.exercise);
    const pool = candidates.length ? candidates : remaining;
    state.exercise = pool[Math.floor(Math.random() * pool.length)];
  }
  const row = state.exercise;
  $("practice-progress").textContent = `${used.length} / ${rows.length} attempted`;
  $("practice-score").textContent = used.length ?
    `${matches} of ${used.length} matched the reference` : "The model and reference are hidden until you answer.";
  $("another").hidden = !row;
  const exercise = $("exercise");
  if (!row) {
    $("practice-title").textContent = "Practice complete";
    exercise.replaceChildren(el("p", "You have tried every answer in this split."));
    return;
  }
  $("practice-title").textContent = row.title;
  exercise.replaceChildren(...sources(row));
  const choice = state.practice[row.id];
  $("another").textContent = choice ? (remaining.length ? "Next case" : "Finish") : "Skip case";
  if (!choice) {
    exercise.append(choiceForm(row, "practice", () => practice()));
  } else {
    exercise.append(verdict(row, choice), recordedResult(row));
  }
}

function clearFeedback() {
  state.version++;
  $("feedback").replaceChildren();
  $("citations").hidden = true;
}

function loadExample(row) {
  clearFeedback();
  $("scenario").value = row?.source || "";
  const variants = run.rows.filter(item => item.source === row?.source);
  $("variant").replaceChildren(new Option("Custom answer", ""),
    ...variants.map((item, i) => new Option("Answer " + (i + 1), item.id)));
  $("variant").disabled = !row;
  $("variant").value = row?.id || "";
  for (const key of ["context", "focus", "answer"]) $(key).value = row?.[key] || "";
}

function showFeedback(data, fields) {
  const body = $("feedback");
  const mode = {literal: "Literal checks only", recorded: "Recorded score", live: "Local model score"};
  body.replaceChildren(el("p", mode[data.mode]));
  body.append(modelResult(data.prediction, data.route, fields.threshold));
  if (data.expected) {
    const match = run.rows.find(r => ["context", "focus", "answer"].every(k => r[k] === fields[k]));
    if (match) body.append(verdict(match));
  } else {
    const submit = action("Add to review queue", () => {
      state.inbox.push({...fields, local: true, title: "Handover " + (state.inbox.length + 1),
        prediction: data.prediction, route: data.route});
      submit.disabled = true;
      submit.textContent = "Added to this tab’s queue";
      refresh();
    });
    body.append(el("p", "You can keep this example for a second reader in this tab until reload."), submit);
  }
  const evidence = reading(
    ["Numbers absent from the source", data.evidence.new_numbers.join(", ") || "None found"],
    ["Words shared with the required fact", data.evidence.overlap.join(", ") || "None found"],
  );
  evidence.append(el("p", "These are literal matches. Check meaning, who is involved, timing and uncertainty yourself."));
  body.append(evidence);
}

async function check(generate) {
  const fields = {context: $("context").value, focus: $("focus").value};
  if (generate) {
    if (!$("focus").reportValidity()) return;
  } else {
    fields.answer = $("answer").value;
    fields.threshold = $("check-threshold").valueAsNumber;
  }
  const current = ++state.version;
  $("form").inert = true;
  $("form").setAttribute("aria-busy", "true");
  const feedback = $("feedback");
  feedback.replaceChildren(el("p", generate ? "Writing a local draft…" : "Checking the handover…"));
  try {
    const data = await request(generate ? "/api/draft" : "/api/check", fields);
    if (state.version !== current) return;
    if (!generate) {
      showFeedback(data, fields);
      return;
    }
    if (data.text.length > $("answer").maxLength) {
      throw new Error("The generated answer exceeds the checker’s length limit. Shorten the source and retry.");
    }
    $("answer").value = data.text;
    $("variant").value = "";
    const citations = $("citations");
    citations.hidden = false;
    citations.open = true;
    const sourceList = citations.querySelector("div");
    sourceList.replaceChildren();
    for (const [i, paragraph] of data.paragraphs.entries()) {
      sourceList.append(el("p", `Paragraph ${i + 1} · ${paragraph.evidence.join(" ")}`));
      if (paragraph.review) sourceList.append(el("p", paragraph.review, "error"));
    }
    feedback.replaceChildren(el("p", "Draft ready. Compare it with the original excerpts before checking it. The same model writes and evaluates this draft."));
  } catch (error) {
    if (state.version === current) feedback.replaceChildren(el("p", error.message, "error"));
  } finally {
    $("form").inert = false;
    $("form").removeAttribute("aria-busy");
  }
}

function download() {
  const rows = selected();
  const sweep = run.policies[state.policy].sweeps[state.split];
  const data = {
    format: "handover-report-v1", model: run.model, run_id: run.run_id, split: state.split,
    threshold: threshold(), policy: state.policy, metrics: {...sweep[threshold()], confusion_matrix: run.matrices[state.split]},
    by_label: byLabel(), sweep,
    rows: rows.map(row => ({
      id: row.id, source: row.source, split: row.split, expected: row.expected,
      prediction: row.prediction, proposal: proposal(row), route: route(row), review: state.reviews[row.id] || null,
    })),
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2) + "\n"], {type: "application/json"}));
  const link = el("a");
  link.download = `handover-${state.split}-${state.policy}-${threshold()}.json`;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function refresh() {
  const rows = selected();
  const count = new Set(rows.map(r => r.source)).size;
  const pending = rows.filter(r => route(r) === "review" && !state.reviews[r.id]).length;
  $("queue-count").textContent = pending + state.inbox.filter(row => !row.choice).length;
  $("inbox").hidden = state.tab !== "queue" || !state.inbox.length;
  if (!$("inbox").hidden) {
    $("submitted").replaceChildren();
    for (const item of state.inbox) {
      const inspect = action(item.title, () => openRow(item));
      inspect.append(badge(item.choice ? "pass" : "review", item.choice ? "Reviewed" : "Pending"));
      $("submitted").append(inspect);
    }
  }
  const heading = {
    benchmark: ["Handover evaluation", `${run.model.alias} · ${rows.length} recorded answers across ${count} cases`],
    queue: ["Review queue", `${pending} benchmark answers pending at ${threshold()}% · Compare the text before seeing the model’s label.`],
    practice: ["Spot the mistake", "Decide whether each handover preserves the required fact and stays within the source."],
    check: ["Check a handover", "Compare one simulated handover with a required fact and its context."],
  };
  [$("page-title").textContent, $("subtitle").textContent] = heading[state.tab];
  $("benchmark").hidden = state.tab !== "benchmark";
  $("explorer").hidden = !["benchmark", "queue"].includes(state.tab);
  $("practice").hidden = state.tab !== "practice";
  $("check").hidden = state.tab !== "check";
  $("run-actions").hidden = state.tab === "check";
  $("policy").hidden = state.tab === "practice";
  $("export").hidden = state.tab === "practice";
  if (state.tab === "benchmark") overview();
  if (!$("explorer").hidden) table();
  if (state.tab === "practice") practice();
}

function firstPage() {
  state.page = 0;
  refresh();
}

function changeThreshold() {
  state.version++;
  $("check-threshold").value = threshold();
  $("feedback").replaceChildren();
  firstPage();
}

function changeTab(tab) {
  if (state.tab === tab) return;
  for (const button of document.querySelectorAll("[data-tab]")) {
    if (button.dataset.tab === tab) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  state.tab = tab;
  $("search").value = "";
  $("route").value = $("label").value = "all";
  $("progress").value = "open";
  state.order = 0;
  firstPage();
  window.scrollTo(0, 0);
}

async function start() {
  run = await request("/api/run");
  state.split = run.split;
  restore("reviews");
  restore("practice");
  $("mode").textContent = run.live ? "Local model" : "Offline replay";
  $("explain").textContent = run.live ?
    `New text is scored locally by ${run.live}. You can also generate a draft from the source.` :
    "Choose a saved answer to replay its model score. Edited text gets literal checks and goes to human review. Start with a local model for new scores.";
  $("threshold").value = $("check-threshold").value = run.threshold;
  $("threshold").oninput = changeThreshold;
  for (const button of document.querySelectorAll("[data-tab]")) {
    button.onclick = () => changeTab(button.dataset.tab);
  }
  for (const button of document.querySelectorAll(".routes button")) {
    button.onclick = () => {
      $("route").value = button.dataset.route;
      $("label").value = "all";
      $("search").value = "";
      firstPage();
      $("explorer").scrollIntoView({block: "start"});
    };
  }
  for (const [split, text] of Object.entries(splits)) {
    if (split === "all" && run.split !== "all") continue;
    const saved = run.policies.label.sweeps[split];
    if (saved) $("split").add(new Option(`${text} · ${saved[0].total}`, split));
  }
  $("policy").onchange = () => {
    state.policy = $("policy").value;
    firstPage();
  };
  $("split").value = state.split;
  $("split").onchange = () => {
    state.split = $("split").value;
    firstPage();
  };
  for (const [key, description] of Object.entries(rubric)) {
    $("label").add(new Option(title(key), key));
    const item = el("div");
    item.append(el("b", title(key)), el("span", description));
    $("rubric").append(item);
  }
  $("fingerprint").textContent = JSON.stringify(run.model, null, 2);
  $("about").onclick = () => $("about-data").showModal();
  $("export").onclick = download;
  for (const key of ["search", "route", "label", "progress"]) $(key).oninput = firstPage;
  $("sort").onclick = () => {
    state.order = state.order === 0 ? 1 : state.order === 1 ? -1 : 0;
    firstPage();
  };
  $("next").onclick = () => { state.page++; table(); };
  $("prev").onclick = () => { state.page--; table(); };
  $("another").onclick = () => { practice(true); window.scrollTo(0, 0); };
  $("scenario").add(new Option("Custom example", ""));
  const cases = new Map(run.rows.map(row => [row.source, row.title]));
  for (const [id, text] of [...cases].sort((a, b) => a[1].localeCompare(b[1]))) {
    $("scenario").add(new Option(text, id));
  }
  $("scenario").onchange = () => loadExample(run.rows.find(r => r.source === $("scenario").value));
  $("variant").onchange = () => {
    if ($("variant").value) loadExample(run.rows.find(r => r.id === $("variant").value));
    else {
      $("answer").value = "";
      clearFeedback();
      $("answer").focus();
    }
  };
  $("clear").onclick = () => { loadExample(null); $("context").focus(); };
  for (const key of ["context", "focus", "answer"]) {
    $(key).oninput = () => {
      $("variant").value = "";
      if (key !== "answer") {
        $("scenario").value = "";
        $("variant").disabled = true;
      }
      clearFeedback();
    };
  }
  $("check-threshold").oninput = () => $("feedback").replaceChildren();
  $("form").onsubmit = event => { event.preventDefault(); check(false); };
  $("draft").hidden = !run.live;
  $("draft").onclick = () => check(true);
  loadExample(run.rows.find(r => r.source === "seed-development-3" && r.expected === "partial") || run.rows[0]);
  $("loading").hidden = true;
  $("workspace").hidden = false;
  new ResizeObserver(lineChart).observe($("plot"));
  refresh();
}

start().catch(error => {
  $("workspace").hidden = true;
  $("loading").hidden = false;
  $("loading").textContent = "Could not load this run. " + error.message;
});
