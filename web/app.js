// Contract Archive Assistant: the page logic. Plain JavaScript, no framework, no build step.
// Three views switched by the URL hash: #ask, #archive (or #archive/HAL-...), #how.
// All text from the server is inserted with textContent (never innerHTML), so contract text
// and model output can never inject markup.

"use strict";

const $ = (sel) => document.querySelector(sel);
const STEP_NAMES = ["route", "retrieve", "generate", "verify", "supports"];
const CONFIG_NAMES = {
  A: "Base model, whole contract (no search)",
  B: "Base model, keyword search",
  C: "Base model, hybrid search + reranker",
  D: "Fine-tuned model (LoRA), hybrid search + reranker",
};
const KIND = { // the router's question kinds, in plain words
  qa: "a question about a clause", obligations: "a question about dates, renewal or notice",
  brief: "a request for a summary", filter: "a question across the whole archive",
  unknown_contract: "a question about a contract the archive does not hold", off_topic: "not a question about contracts",
};
const MATCH = { exact: "exact match", normalized: "same text once spaces and line breaks are evened out",
  words: "same words, different punctuation or case" };
const state = { overview: null, contracts: [], current: null, polling: null, view: null };

// ------------------------------------------------------------------ small helpers

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

async function api(path, options) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `${res.status} ${res.statusText}`);
  return body;
}

const pct = (x) => (x === null || x === undefined ? "–" : `${(x * 100).toFixed(1)}%`);
const num = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const section = (s) => (s && s !== "(none)" ? `section ${s}` : "no section heading");

// ------------------------------------------------------------------ views

function showView() {
  const [view, docId] = (location.hash.slice(1) || "ask").split("/");
  const name = ["ask", "archive", "how"].includes(view) ? view : "ask";
  if (name !== state.view) window.scrollTo(0, 0); // a new view starts at its top
  state.view = name;
  for (const v of document.querySelectorAll(".view")) v.hidden = v.id !== `view-${name}`;
  for (const a of document.querySelectorAll(".bar nav a")) {
    if (a.dataset.view === name) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  if (name === "archive" && docId) openContract(decodeURIComponent(docId));
}

// ------------------------------------------------------------------ model status

async function pollStatus() {
  const box = $("#model-status");
  try {
    const s = await api("/api/status");
    box.dataset.state = s.model;
    const model = s.config === "D" ? "Qwen3.5-0.8B + LoRA" : "Qwen3.5-0.8B (base)";
    box.textContent = s.model === "ready" ? `${model} ready` + (s.busy ? `, ${s.busy} question(s) in line` : "")
      : s.model === "loading" ? `Loading ${model}…` : `Model failed to load: ${s.error}`;
    if (s.model !== "loading") return setTimeout(pollStatus, 8000);
  } catch {
    box.dataset.state = "error";
    box.textContent = "Server not reachable";
  }
  setTimeout(pollStatus, 2000);
}

// ------------------------------------------------------------------ ask

function renderPresets() {
  const answer = $("#presets-answer"), refuse = $("#presets-refuse");
  for (const p of state.overview.presets) {
    const target = p.expect === "answer" ? answer : refuse;
    target.append(el("li", {}, el("button", { class: "preset", type: "button", onclick: () => ask(p.question) },
      p.question, el("span", { text: p.note }))));
  }
}

async function ask(question) {
  question = (question ?? $("#question").value).trim();
  if (!question) { $("#question").focus(); return; }
  location.hash = "ask";
  $("#question").value = question;
  $("#ask-button").disabled = true;
  $("#result").hidden = false;
  renderWaiting(question, { status: "queued", step: null, elapsed: 0 });
  $("#result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  try {
    const { job_id } = await api("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    clearInterval(state.polling);
    state.polling = setInterval(async () => {
      try {
        const job = await api(`/api/jobs/${job_id}`);
        if (job.status === "done") { stop(); renderResult(question, job.result, job.seconds, job.cached); }
        else if (job.status === "error") { stop(); renderError(question, job.error); }
        else renderWaiting(question, job);
      } catch (e) { stop(); renderError(question, e.message); }
    }, 700);
  } catch (e) { renderError(question, e.message); $("#ask-button").disabled = false; }
}

function stop() { clearInterval(state.polling); $("#ask-button").disabled = false; }

function renderWaiting(question, job) {
  const sheet = $("#answer-sheet");
  let msg;
  if (job.model === "loading") msg = "The model is still loading. Your question will start as soon as it is ready.";
  else if (job.status === "queued") msg = job.ahead ? `${job.ahead} question(s) ahead of yours.` : "Starting…";
  else msg = `Working on it: ${Math.round(job.elapsed)} s so far. On a CPU this takes 20–60 s.`;
  sheet.replaceChildren(el("p", { class: "asked", text: question }), el("p", { class: "waiting", text: msg }));
  renderTrace(null, job.status === "running" ? job.step : null);
}

function renderError(question, message) {
  $("#answer-sheet").replaceChildren(
    el("p", { class: "asked", text: question }),
    el("p", { text: `The question could not be answered: ${message}` }),
    el("p", { class: "small", text: "Check the terminal running the server for details, then ask again." }));
  $("#trace").replaceChildren();
}

const WHY = {
  L0: (r) => `The router stopped it before any model ran: ${r.route.reason}.`,
  "filter-off": () => "Questions across the whole archive (“which of our contracts…”) are switched off in this demo.",
  L2: (r) => `The model leaned towards “not found”: the chance its first word was not_found was ${num(r.p_not_found)}, at or above the limit of ${r.thresholds.t_nf}.`,
  model: () => "The model itself answered not_found.",
  parse: () => "The model's output was not valid JSON, so there was nothing to check.",
  L3: () => "None of the model's quotes could be found word for word in the contract.",
  L4: (r) => `The quotes are real, but the yes/no check judged that none of them answers the question (limit ${r.thresholds.t_sup}).`,
};

function renderResult(question, r, seconds, cached) {
  const sheet = $("#answer-sheet");
  const parts = [el("p", { class: "asked", text: question })];
  if (r.abstained_by) {
    parts.push(el("div", { class: "stamp", text: "Not found in the archive" }));
    parts.push(el("p", { class: "why", text: (WHY[r.abstained_by] || (() => r.abstained_by))(r) }));
    if (r.abstained_by === "filter-off") parts.push(el("p", { class: "small", text: r.answer }));
  } else {
    parts.push(el("p", { class: "answer-text", text: r.answer }));
    parts.push(el("h3", { text: r.citations.length > 1 ? "Evidence (quotes found in the contracts)" : "Evidence (quote found in the contract)" }));
    for (const c of r.citations) parts.push(citationBlock(c));
  }
  const off = r.layers_off;
  if (off && r.abstained_by && r.abstained_by !== "L0" && r.abstained_by !== "filter-off") {
    const raw = off.abstained_by ? "not found in the archive (it refused by itself)" : off.answer;
    parts.push(el("div", { class: "raw-compare" },
      el("p", { class: "small", text: "Without the checks, the model would have answered:" }),
      el("p", { class: "raw", text: raw }),
      ...(off.citations || []).filter((c) => c.verified).slice(0, 1).map((c) =>
        el("p", { class: "small" }, `quoting ${c.doc_id}, `,
          el("a", { href: "#", onclick: (e) => { e.preventDefault(); openReader(c.doc_id, c.start, c.end); } }, "show in the contract")))));
  }
  parts.push(el("p", { class: "small", text: cached ? "Asked before in this session, so this is the stored answer (the model always gives the same one)."
    : `Answered in ${seconds.toFixed(1)} s.` }));
  sheet.replaceChildren(...parts);
  renderTrace(r, null);
}

function citationBlock(c) {
  const quote = c.verified_quote || c.quote;
  return el("figure", { class: "quote" },
    el("blockquote", { style: "margin:0" }, el("q", {}, el("mark", { text: quote }))),
    el("figcaption", { class: "cite-meta" },
      `${c.doc_id}, ${section(c.section)}`,
      c.start !== undefined ? el("button", { type: "button", class: "ghost", onclick: () => openReader(c.doc_id, c.start, c.end) }, "Show in the contract") : null,
      el("a", { href: `#archive/${c.doc_id}` }, "Open in the archive")));
}

// The trace: the checks in the order they run. Each step is pass / stop / after (computed, but
// the question was already stopped) / idle (not reached yet) / running.
function renderTrace(r, runningStep) {
  const trace = $("#trace");
  const by = r?.abstained_by;
  const order = ["L0", "retrieve", "model", "L2", "L3", "L4"];
  const stopAt = !r ? -1 : by === "L0" || by === "filter-off" ? 0 : by === "L2" ? 3 : by === "model" || by === "parse" ? 3 : by === "L3" ? 4 : by === "L4" ? 5 : 99;
  // L2 is checked before the model's own not_found answer, so "model" stops right after L2 passes.
  const stateOf = (key) => {
    const i = order.indexOf(key);
    if (!r) {
      const running = { route: "L0", retrieve: "retrieve", generate: "model", verify: "L3", supports: "L4" }[runningStep];
      const ri = order.indexOf(running);
      return ri === -1 ? "idle" : i < ri ? "pass" : i === ri ? "running" : "idle";
    }
    if (by === "model" || by === "parse") return i < 3 ? "pass" : i === 3 ? "pass" : "after";
    return i < stopAt ? "pass" : i === stopAt ? "stop" : "after";
  };
  const steps = [];
  const cites = r ? r.model_citations || [] : [];

  steps.push(step("L0", "Route", "L0", stateOf("L0"), r && [
    el("p", { text: `Read as ${KIND[r.route.kind] || r.route.kind} (${r.route.reason}).` })]));

  steps.push(step("retrieve", "Retrieve passages", "", stateOf("retrieve"), r && r.passages.length ? [
    el("p", { text: `${r.passages.length} passages read by the model:` }),
    el("ol", { class: "passages" }, r.passages.map((p) => el("li", {},
      el("a", { href: "#", onclick: (e) => { e.preventDefault(); openReader(p.doc_id, p.start, p.end); } }, p.doc_id),
      `, ${section(p.section)}`)))] : r && [el("p", { text: "Not needed." })]));

  const modelSaid = r && r.raw_text ? [
    el("p", { text: r.parse_error ? "The output was not valid JSON."
      : (by === "model" || r.layers_off?.abstained_by === "model") ? "The model answered not_found."
      : `The model wrote an answer with ${cites.length} quote(s).` }),
    el("details", {}, el("summary", {}, "Raw model output"), el("pre", { text: r.raw_text }))] : r && [el("p", { text: "Not run." })];
  steps.push(step("model", "Model answers", "L1", stateOf("model"), modelSaid));

  steps.push(step("L2", "Doubt check", "L2", stateOf("L2"), r && r.p_not_found !== null && r.p_not_found !== undefined ? [
    el("p", { text: `Chance the first word was “not_found”: ${num(r.p_not_found, 4)}. Stops at ${r.thresholds.t_nf} or more.` }),
    meter(r.p_not_found, r.thresholds.t_nf)] : r && [el("p", { text: "Not run." })]));

  steps.push(step("L3", "Quote check", "L3", stateOf("L3"), r && (cites.length ? cites.map((c) =>
    el("p", { text: `${c.doc_id}: ${c.verified ? `found in the contract (${MATCH[c.match] || c.match})` : `not found (${c.reason || "no match"})`}` }))
    : [el("p", { text: "No quotes to check." })])));

  steps.push(step("L4", "Does the quote answer it?", "L4", stateOf("L4"), r && (cites.some((c) => c.p_supports !== null) ? cites.filter((c) => c.p_supports !== null).map((c) =>
    el("div", {}, el("p", { text: `${c.doc_id}: yes with probability ${num(c.p_supports, 4)}. Kept at ${r.thresholds.t_sup} or more.` }),
      meter(c.p_supports, r.thresholds.t_sup)))
    : [el("p", { text: "No verified quote to judge." })])));

  trace.replaceChildren(el("h2", { text: "How it was checked" }), el("ol", { class: "steps" }, steps));
  if (r) trace.append(el("p", { class: "small", text: "Grey steps ran but did not change the outcome. The limits were tuned on validation questions only." }));
}

function step(key, title, layer, st, body) {
  return el("li", { class: "step", "data-state": st },
    el("span", { class: "dot", "aria-hidden": "true" }),
    el("h3", {}, title, layer ? el("span", { class: "layer", text: layer }) : null,
      el("span", { class: "visually-hidden", text: { pass: " (passed)", stop: " (stopped here)", running: " (running)", idle: " (waiting)", after: " (not needed)" }[st] })),
    body || []);
}

function meter(value, cut) {
  return el("div", { class: "meter", "aria-hidden": "true" },
    el("span", { class: "track" },
      el("span", { class: "fill", style: `width:${Math.min(100, Math.max(1, value * 100))}%` }),
      el("span", { class: "cut", style: `left:${Math.min(100, cut * 100)}%` })),
    el("span", { text: "0 to 1, blue line = limit" }));
}

// ------------------------------------------------------------------ contract text with labels + highlight

// Cut the text at every label / highlight boundary and wrap each piece in the marks that cover it.
function renderContractText(container, text, spans, highlight, activeCategory) {
  const cuts = new Set([0, text.length]);
  for (const s of spans) { cuts.add(s.start); cuts.add(s.end); }
  if (highlight) { cuts.add(highlight.start); cuts.add(highlight.end); }
  const points = [...cuts].filter((x) => x >= 0 && x <= text.length).sort((a, b) => a - b);
  const frag = document.createDocumentFragment();
  let firstActive = null, hlNode = null;
  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i], b = points[i + 1];
    const piece = text.slice(a, b);
    const cats = spans.filter((s) => s.start <= a && s.end >= b).map((s) => s.category);
    const inHl = highlight && highlight.start <= a && highlight.end >= b;
    if (!cats.length && !inHl) { frag.append(piece); continue; }
    let node = document.createTextNode(piece);
    if (cats.length) {
      const active = activeCategory && cats.includes(activeCategory);
      node = el("span", { class: `lab${active ? " active" : ""}`, title: `Labelled by CUAD: ${[...new Set(cats)].join(", ")}` }, node);
      if (active && !firstActive) firstActive = node;
    }
    if (inHl) { node = el("span", { class: "hl" }, node); if (!hlNode) hlNode = node; }
    frag.append(node);
  }
  container.replaceChildren(frag);
  return hlNode || firstActive;
}

async function openReader(docId, start, end) {
  const dlg = $("#reader");
  $("#reader-title").textContent = docId;
  $("#reader-meta").textContent = "Loading…";
  $("#reader-text").replaceChildren();
  if (!dlg.open) dlg.showModal();
  try {
    const c = await getContract(docId);
    $("#reader-title").textContent = `${c.doc_id}: ${c.title}`;
    $("#reader-meta").textContent = `${c.counterparty}, ${c.contract_type}. Highlighted: the quoted text. Dotted underline: clauses labelled by CUAD's lawyers.`;
    const target = renderContractText($("#reader-text"), c.text, c.spans, start !== undefined ? { start, end } : null, null);
    if (target) target.scrollIntoView({ block: "center" });
  } catch (e) { $("#reader-meta").textContent = `Could not load ${docId}: ${e.message}`; }
}

const contractCache = new Map();
async function getContract(docId) {
  if (!contractCache.has(docId)) contractCache.set(docId, await api(`/api/contracts/${encodeURIComponent(docId)}`));
  return contractCache.get(docId);
}

// ------------------------------------------------------------------ archive

function setupFilters() {
  const o = state.overview;
  for (const d of o.departments) $("#f-dept").append(el("option", { value: d, text: d }));
  for (const t of o.contract_types) $("#f-type").append(el("option", { value: t, text: t }));
  for (const c of o.clauses) $("#f-clause").append(el("option", { value: c, text: c }));
  for (const id of ["#f-text", "#f-dept", "#f-type", "#f-clause"]) $(id).addEventListener("input", renderList);
}

function renderList() {
  const text = $("#f-text").value.trim().toLowerCase();
  const dept = $("#f-dept").value, type = $("#f-type").value, clause = $("#f-clause").value;
  const rows = state.contracts.filter((c) =>
    (!dept || c.department === dept) && (!type || c.contract_type === type) &&
    (!clause || c.clauses.includes(clause)) &&
    (!text || `${c.doc_id} ${c.counterparty} ${c.title}`.toLowerCase().includes(text)));
  $("#f-count").textContent = `${rows.length} of ${state.contracts.length} contracts`;
  $("#contract-list").replaceChildren(...rows.map((c) => el("li", {},
    el("button", { type: "button", "aria-current": state.current === c.doc_id ? "true" : null,
      onclick: () => { location.hash = `archive/${c.doc_id}`; } },
      el("span", { class: "id", text: c.doc_id }),
      el("span", { class: "sub", text: c.counterparty }),
      el("span", { class: "sub", text: `${c.contract_type}, ${c.department}, ${c.date}` })))));
  // Scroll only the list box (not the page) so the open contract is visible in it.
  const list = $("#contract-list"), cur = $("#contract-list button[aria-current='true']");
  if (cur) {
    const top = cur.parentElement.offsetTop - list.offsetTop;
    if (top < list.scrollTop || top > list.scrollTop + list.clientHeight - 60) list.scrollTop = top - 40;
  }
}

async function openContract(docId) {
  state.current = docId;
  renderList();
  const box = $("#contract-detail");
  box.replaceChildren(el("p", { class: "waiting", text: `Loading ${docId}…` }));
  let c;
  try { c = await getContract(docId); } catch (e) { box.replaceChildren(el("p", { text: e.message })); return; }
  const textBox = el("div", { class: "contract-text" });
  const chips = el("ul", { class: "clause-chips" }, c.clauses.map((cat) => el("li", {},
    el("button", { type: "button", "aria-pressed": "false", onclick: (e) => {
      for (const b of chips.querySelectorAll("button")) b.setAttribute("aria-pressed", "false");
      e.currentTarget.setAttribute("aria-pressed", "true");
      const target = renderContractText(textBox, c.text, c.spans, null, cat);
      if (target) target.scrollIntoView({ block: "center" });
    } }, cat))));
  const tryList = (items, empty) => items.length
    ? el("ul", {}, items.map((s) => el("li", {}, el("button", { type: "button", onclick: () => ask(s.question) }, s.question, el("span", { text: s.category })))))
    : el("p", { text: empty });
  box.replaceChildren(
    el("div", { class: "doc-head" },
      el("h2", { class: "doc-id", text: c.doc_id }),
      el("p", { class: "doc-title", text: c.title }),
      el("dl", { class: "facts" },
        el("dt", { text: "Other party" }), el("dd", { text: c.counterparty }),
        el("dt", { text: "Type" }), el("dd", { text: c.contract_type }),
        el("dt", { text: "Department" }), el("dd", { text: `${c.department} (owner ${c.owner})` }),
        el("dt", { text: "Date" }), el("dd", { text: c.date }),
        el("dt", { text: "Length" }), el("dd", { text: `${c.n_chars.toLocaleString()} characters` }))),
    el("div", { class: "try" },
      el("div", {}, el("h3", { text: "Try a question it should answer" }),
        el("p", { text: "CUAD's lawyers found this clause in the contract." }),
        tryList(c.suggestions.has, "No labelled clauses we have a question for.")),
      el("div", {}, el("h3", { text: "Try a question it should refuse" }),
        el("p", { text: "CUAD's lawyers labelled no such clause here, so the right answer is “not found” (labels can miss a clause now and then)." }),
        tryList(c.suggestions.lacks, "This contract has every clause we have a question for."))),
    el("h3", { style: "font-size:.9375rem;font-weight:600", text: "Labelled clauses (select one to find it in the text)" }),
    chips, textBox);
  renderContractText(textBox, c.text, c.spans, null, null);
  if (matchMedia("(max-width: 900px)").matches) box.scrollIntoView(); // on phones the detail sits below the list
}

// ------------------------------------------------------------------ how it works: results table

function renderResults() {
  const rows = state.overview.results;
  if (!rows.length) { $("#results-note").textContent = "No results file found (results/phase4_answers_test.json)."; return; }
  const head = el("thead", {}, el("tr", {}, ["Setup", "Checks", "Hallucination (lower is better)", "Wrong clause", "Correct", "Answered"].map((h) => el("th", { scope: "col", text: h }))));
  const body = el("tbody", {}, rows.map((r) => el("tr", { class: r.config === "D" ? "ours" : null },
    el("td", { text: CONFIG_NAMES[r.config] || r.config }),
    el("td", { text: r.layers === "layers_on" ? "on" : "off" }),
    el("td", { class: r.hallucination_rate === 0 ? "zero" : null, text: pct(r.hallucination_rate) }),
    el("td", { text: pct(r.unsupported_answer_rate) }),
    el("td", { text: pct(r.correct_answer_rate) }),
    el("td", { text: pct(r.answer_rate_answerable) }))));
  $("#results-table").replaceChildren(head, body);
  $("#results-note").textContent = `${state.overview.results_n} test questions (40 with no answer in the archive, 55 with one). The bold rows are the model this demo runs.`;
}

// ------------------------------------------------------------------ start

async function start() {
  $("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
  $("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });
  $("#reader-close").addEventListener("click", () => $("#reader").close());
  window.addEventListener("hashchange", showView);
  pollStatus();
  try {
    [state.overview, state.contracts] = await Promise.all([api("/api/overview"), api("/api/contracts")]);
  } catch (e) {
    $("#presets").replaceChildren(el("p", { text: `Could not reach the server: ${e.message}` }));
    return;
  }
  renderPresets();
  setupFilters();
  renderList();
  renderResults();
  showView();
  const q = new URLSearchParams(location.search).get("q"); // ?q=... asks right away (shareable links)
  if (q) ask(q);
}

start();
