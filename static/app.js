const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const STORAGE = {
  library: "larpmax.library.v1",
  quiz: "larpmax.quiz.v1",
  visits: "larpmax.visits.v1",
};

const state = {
  brief: null,
  topic: "",
  library: [],
  sourceRegistry: new Map(),
  expandCounter: 0,
  health: null,
};

let activeSearchId = 0;
let toastTimer = null;
let musicOn = false;

/* ---------- utilities ---------- */

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeUrl(url) {
  const value = String(url || "").trim();
  return /^https?:\/\//i.test(value) ? value : "";
}

function slugify(text) {
  return (
    String(text || "")
      .toLowerCase()
      .trim()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 80) || "topic"
  );
}

function briefKey(brief) {
  return slugify(brief?.topic || brief?.title || "topic");
}

function fmtNum(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return "";
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1).replace(/\.0$/, "")}M`;
  if (num >= 1_000) return `${(num / 1_000).toFixed(1).replace(/\.0$/, "")}k`;
  return String(num);
}

function sourceMeta(source) {
  const labels = {
    paper: "Paper",
    preprint: "Preprint",
    overview: "Overview",
    discussion: "Discussion",
    web: "Web",
  };
  const parts = [labels[source.type] || source.type || "Source"];
  if (source.year) parts.push(String(source.year));
  if (source.venue) parts.push(source.venue);
  if (source.type === "discussion") {
    if (source.citation_count) parts.push(`${fmtNum(source.citation_count)} points`);
  } else if (source.citation_count) {
    parts.push(`${fmtNum(source.citation_count)} citations`);
  }
  return parts.join(" · ");
}

function toast(message, isError = false) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = message;
  el.classList.toggle("error", Boolean(isError));
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
}

/* ---------- source registry & citations ---------- */

function registerSources(mapId, sources) {
  for (const source of sources || []) {
    state.sourceRegistry.set(`${mapId}:${source.id}`, source);
  }
}

function citationsHtml(ids, mapId) {
  if (!Array.isArray(ids) || !ids.length) return "";
  const chips = [];
  for (const id of ids) {
    const key = `${mapId}:${id}`;
    const source = state.sourceRegistry.get(key);
    if (!source) continue;
    chips.push(
      `<button type="button" class="cite" data-key="${esc(key)}" title="${esc(source.title)}" aria-label="Open source ${source.number}">${source.number}</button>`
    );
  }
  return chips.length ? `<span class="cites">${chips.join("")}</span>` : "";
}

function citedHtml(obj, mapId, tag = "p") {
  const text = esc(obj?.text || "");
  const chips = citationsHtml(obj?.citations, mapId);
  return `<${tag}>${text}${chips}</${tag}>`;
}

/* ---------- rendering the brief ---------- */

function countWords(brief) {
  const texts = [];
  const push = (value) => {
    if (typeof value === "string") texts.push(value);
    else if (value && typeof value === "object" && value.text) texts.push(value.text);
  };
  push(brief.one_liner);
  push(brief.thirty_second?.text);
  push(brief.mental_model?.text);
  push(brief.mental_model?.where_it_breaks);
  for (const layer of Object.values(brief.layers || {})) push(layer?.text);
  for (const idea of brief.key_ideas || []) push(idea.summary);
  for (const point of brief.landscape?.consensus || []) push(point.text);
  for (const point of brief.landscape?.contested || []) push(point.text);
  return texts.join(" ").split(/\s+/).filter(Boolean).length;
}

function renderJargon(items) {
  if (!items?.length) return '<p class="empty-note">no jargon decoded yet… skill issue? 💀</p>';
  return `<dl class="jargon-list">${items
    .map(
      (item) =>
        `<div class="jargon-item"><dt>${esc(item.term)}</dt><dd>${esc(item.meaning)}</dd></div>`
    )
    .join("")}</dl>`;
}

function renderLayers(layers) {
  const entries = [
    ["eli5", "ELI5 🧒"],
    ["practitioner", "PRACTITIONER 💼"],
    ["expert", "EXPERT 🎓"],
  ];
  const tabs = entries
    .map(
      ([key, label], index) =>
        `<button type="button" class="layer-tab${index === 0 ? " active" : ""}" data-layer-tab="${key}" role="tab" aria-selected="${index === 0}">${label}</button>`
    )
    .join("");
  const panels = entries
    .map(
      ([key], index) =>
        `<div class="layer-panel${index === 0 ? " active" : ""}" data-layer-panel="${key}" role="tabpanel">${citedHtml(
          layers?.[key],
          "brief"
        )}</div>`
    )
    .join("");
  return `<div class="layer-tabs" role="tablist" aria-label="Explanation depth">${tabs}</div>${panels}`;
}

function renderLandscape(landscape) {
  const column = (cls, label, items) => {
    const list = items || [];
    return `<div class="landscape-col ${cls}">
      <h3>${label}</h3>
      ${
        list.length
          ? `<ul>${list
              .map((point) => `<li>${esc(point.text)}${citationsHtml(point.citations, "brief")}</li>`)
              .join("")}</ul>`
          : '<p class="empty-note">nothing clearly established in these sources 🤷</p>'
      }
    </div>`;
  };
  return `<div class="landscape-grid">
    ${column("consensus", "✅ CONSENSUS", landscape?.consensus)}
    ${column("contested", "🔥 CONTESTED", landscape?.contested)}
  </div>`;
}

function renderKeyIdeas(ideas) {
  if (!ideas?.length) return '<p class="empty-note">no rabbit holes generated for this brief 🕳️</p>';
  return `<div class="ideas">${ideas
    .map(
      (idea, index) => `<article class="idea-card" data-idea-index="${index}">
        <h3>${esc(idea.title)}</h3>
        <p>${esc(idea.summary)}${citationsHtml(idea.citations, "brief")}</p>
        <div class="idea-actions">
          <button type="button" class="expand-btn" data-action="expand" data-idea-index="${index}">GO DOWN THIS RABBIT HOLE 🕳️ →</button>
        </div>
      </article>`
    )
    .join("")}</div>`;
}

function renderTalk(talk) {
  const column = (title, items) => `<div class="talk-col">
    <h3>${title}</h3>
    ${
      items?.length
        ? `<ul>${items.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>`
        : '<p class="empty-note">—</p>'
    }
  </div>`;
  return `<div class="talk-grid">
    ${column("FRAMINGS 🪞", talk?.framings)}
    ${column("GOOD QUESTIONS ❓", talk?.good_questions)}
    ${column("ANALOGIES 🧩", talk?.analogies)}
  </div>`;
}

function renderLimits(limits) {
  const column = (cls, title, items) => `<div class="limits-col ${cls}">
    <h3>${title}</h3>
    ${
      items?.length
        ? `<ul>${items.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>`
        : '<p class="empty-note">—</p>'
    }
  </div>`;
  return `<div class="limits-grid">
    ${column("dont", "🚫 DON'T CLAIM", limits?.dont_claim)}
    ${column("say", "✅ SAY INSTEAD", limits?.say_instead)}
  </div>`;
}

function renderCanon(items) {
  if (!items?.length) return '<p class="empty-note">no canonical works identified.</p>';
  return `<div class="canon-list">${items
    .map((item) => {
      const source = item.source_id
        ? state.sourceRegistry.get(`brief:${item.source_id}`)
        : null;
      const url = source ? safeUrl(source.url) : "";
      const name = url
        ? `<a class="canon-link" href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(item.name)}</a>`
        : esc(item.name);
      return `<div class="canon-item">
        <span class="kind-badge">${esc(item.kind || "concept")}</span>
        <div>
          <div class="canon-name">${name}</div>
          ${item.why ? `<div class="canon-why">${esc(item.why)}</div>` : ""}
        </div>
      </div>`;
    })
    .join("")}</div>`;
}

function getQuizFor(brief) {
  const all = loadQuizState();
  return all[briefKey(brief)] || {};
}

function renderQuiz(brief) {
  const items = brief.larp_check || [];
  const saved = getQuizFor(brief);
  const cards = items
    .map((item, index) => {
      const grade = saved[index] || "";
      const classes = ["quiz-card"];
      if (grade) classes.push("revealed", grade);
      return `<div class="${classes.join(" ")}" data-quiz-index="${index}">
        <div class="quiz-q">
          <span class="quiz-kind">${esc(item.kind || "recall")}</span>
          <span>${esc(item.question)}</span>
        </div>
        <p class="quiz-answer">${esc(item.answer || "No model answer provided.")}</p>
        <div class="quiz-controls">
          <button type="button" class="quiz-btn reveal" data-action="reveal-quiz" data-quiz-index="${index}">REVEAL ANSWER 👀</button>
          <button type="button" class="quiz-btn grade got-btn" data-action="grade-quiz" data-grade="got" data-quiz-index="${index}">GOT IT 💪</button>
          <button type="button" class="quiz-btn grade notyet-btn" data-action="grade-quiz" data-grade="notyet" data-quiz-index="${index}">NOT YET 💀</button>
        </div>
      </div>`;
    })
    .join("");
  return `<section class="card span-12">
    <div class="quiz-head">
      <div>
        <p class="card-label">ACTIVE RECALL 🧠</p>
        <h2>Larp check</h2>
      </div>
      <div class="quiz-progress" id="quizProgress"></div>
    </div>
    ${
      items.length
        ? `<div class="quiz-list">${cards}</div>`
        : '<p class="empty-note">no questions generated for this brief.</p>'
    }
  </section>`;
}

function renderSourceCard(source) {
  const url = safeUrl(source.url);
  const title = url
    ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(source.title)}</a>`
    : esc(source.title);
  const authors = (source.authors || []).join(", ");
  return `<div class="source-card">
    <span class="source-num">${source.number}</span>
    <div>
      <div class="source-top">
        <span class="source-title">${title}</span>
        <span class="source-meta">${esc(sourceMeta(source))}</span>
      </div>
      ${authors ? `<div class="source-meta">${esc(authors)}</div>` : ""}
      ${source.snippet ? `<p class="source-snippet">${esc(source.snippet)}</p>` : ""}
      ${url ? `<a class="source-link" href="${esc(url)}" target="_blank" rel="noopener noreferrer">OPEN SOURCE ↗</a>` : ""}
    </div>
  </div>`;
}

function buildBriefHtml(brief) {
  const sources = brief.sources || [];
  const saved = state.library.some((item) => item.key === briefKey(brief));
  const readMinutes = Math.max(4, Math.round(countWords(brief) / 220));
  return `
    <div class="brief-head">
      <div>
        <p class="brief-kicker">LARP BRIEF · ${sources.length} RECEIPT${sources.length === 1 ? "" : "S"} · ~${readMinutes} MIN BRAIN TIME</p>
        <h1 class="brief-title">${esc(brief.title || brief.topic)}</h1>
        ${brief.one_liner ? `<p class="brief-one-liner">${esc(brief.one_liner)}</p>` : ""}
      </div>
      <div class="brief-actions">
        <button type="button" class="action-btn${saved ? " saved" : ""}" data-action="save">${saved ? "SAVED ✓" : "SAVE IT 💾"}</button>
        <button type="button" class="action-btn" data-action="export">EXPORT .MD 📝</button>
      </div>
    </div>
    ${
      brief.demo
        ? `<div class="demo-banner"><span aria-hidden="true">🧪</span><div><strong>DEMO BRIEF (still real receipts, no cap).</strong> GROQ_API_KEY is not set on the server, so this was assembled from real sources without AI synthesis. Add the key to <code>.env</code> and restart for the full brainrot treatment.</div></div>`
        : ""
    }
    <div class="thirty-card">
      <div class="card-label">THE 30-SECOND VERSION — SAY IT OUT LOUD 🗣️</div>
      ${citedHtml(brief.thirty_second, "brief")}
    </div>
    <div class="grid">
      <section class="card span-7">
        <p class="card-label">MENTAL MODEL 🧠</p>
        <h2>How it actually works</h2>
        ${citedHtml(brief.mental_model, "brief")}
        ${
          brief.mental_model?.where_it_breaks
            ? `<div class="break-callout"><strong>⚠️ WHERE THIS MODEL BREAKS</strong>${esc(brief.mental_model.where_it_breaks)}</div>`
            : ""
        }
      </section>
      <section class="card span-5">
        <p class="card-label">3 DEPTHS, PICK UR FIGHTER 🥊</p>
        <h2>Layers</h2>
        ${renderLayers(brief.layers)}
      </section>
      <section class="card span-6">
        <p class="card-label">TALK THE TALK 💬</p>
        <h2>Jargon decoder</h2>
        ${renderJargon(brief.jargon)}
      </section>
      <section class="card span-6">
        <p class="card-label">THE STATE OF PLAY 🌍</p>
        <h2>Landscape</h2>
        ${renderLandscape(brief.landscape)}
      </section>
      <section class="card span-12">
        <p class="card-label">PICK A RABBIT HOLE 🕳️🐇</p>
        <h2>Key ideas &amp; rabbit holes</h2>
        ${renderKeyIdeas(brief.key_ideas)}
      </section>
      <section class="card span-12">
        <p class="card-label">SOCIAL FLUENCY 🗣️</p>
        <h2>How people talk about it</h2>
        ${renderTalk(brief.how_people_talk)}
      </section>
      <section class="card span-6">
        <p class="card-label">STAY HONEST 🫡</p>
        <h2>Know your limits</h2>
        ${renderLimits(brief.know_your_limits)}
      </section>
      <section class="card span-6">
        <p class="card-label">NAME-DROP RESPONSIBLY 📚</p>
        <h2>Canon</h2>
        ${renderCanon(brief.canon)}
      </section>
      ${renderQuiz(brief)}
      <section class="card span-12">
        <p class="card-label">THE RECEIPTS 🧾</p>
        <h2>Evidence (${sources.length})</h2>
        <div class="evidence-list">${sources.map(renderSourceCard).join("")}</div>
      </section>
    </div>`;
}

function showBrief(brief) {
  state.brief = brief;
  state.topic = brief.topic || brief.title || "";
  state.sourceRegistry.clear();
  state.expandCounter = 0;
  registerSources("brief", brief.sources || []);
  const root = $("#briefRoot");
  root.innerHTML = buildBriefHtml(brief);
  root.classList.remove("hidden");
  $("#progress").classList.add("hidden");
  document.body.classList.add("has-brief");
  updateSaveButton();
  updateQuizProgress();
}

function updateSaveButton() {
  const button = $('[data-action="save"]', $("#briefRoot"));
  if (!button || !state.brief) return;
  const saved = state.library.some((item) => item.key === briefKey(state.brief));
  button.classList.toggle("saved", saved);
  button.textContent = saved ? "SAVED ✓" : "SAVE IT 💾";
}

/* ---------- larp check ---------- */

function loadQuizState() {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE.quiz) || "{}");
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function saveQuizState(all) {
  try {
    localStorage.setItem(STORAGE.quiz, JSON.stringify(all));
  } catch {
    /* storage may be blocked; grading still works for this page view */
  }
}

function setAura(pct) {
  const meter = $("#auraMeter");
  const label = $("#auraLabel");
  if (meter) meter.style.width = `${Math.max(12, Math.min(100, pct))}%`;
  if (label) {
    label.textContent =
      pct >= 100
        ? "conversationally dangerous 😈"
        : pct >= 50
          ? "certified yapper 🗣️"
          : pct > 0
            ? "larp in progress 🐣"
            : "unlarped (for now) 🫧";
  }
}

function updateQuizProgress() {
  if (!state.brief) return;
  const total = state.brief.larp_check?.length || 0;
  const saved = getQuizFor(state.brief);
  const got = Object.values(saved).filter((value) => value === "got").length;
  const pct = total > 0 ? Math.round((got / total) * 100) : 0;
  setAura(pct);
  const el = $("#quizProgress");
  if (!el) return;
  const extra = total > 0 && got === total ? " — you could hold this conversation 😤" : "";
  el.innerHTML = `<strong>${got}/${total}</strong> DEFENDED${extra}`;
}

function revealQuiz(button) {
  const card = button.closest(".quiz-card");
  if (card) card.classList.add("revealed");
}

function gradeQuiz(button) {
  if (!state.brief) return;
  const card = button.closest(".quiz-card");
  if (!card) return;
  const index = Number(button.dataset.quizIndex);
  const grade = button.dataset.grade;
  const all = loadQuizState();
  const key = briefKey(state.brief);
  all[key] = { ...(all[key] || {}), [index]: grade };
  saveQuizState(all);
  card.classList.add("revealed");
  card.classList.remove("got", "notyet");
  card.classList.add(grade);
  updateQuizProgress();
}

/* ---------- rabbit hole expansion ---------- */

function renderExpansion(data, mapId) {
  const points = data.key_points || [];
  const followUps = data.follow_ups || [];
  const sources = data.sources || [];
  const sourceLinks = sources
    .map((source) => {
      const url = safeUrl(source.url);
      const title = url
        ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(source.title)}</a>`
        : esc(source.title);
      return `<div class="mini-source"><span class="num">${source.number}</span>${title}</div>`;
    })
    .join("");
  return `
    <p class="card-label">RABBIT HOLE 🕳️</p>
    <h3 class="expansion-title">${esc(data.title)}</h3>
    ${data.explanation?.text ? citedHtml(data.explanation, mapId) : ""}
    ${
      points.length
        ? `<ul class="expansion-points">${points
            .map((point) => `<li>${esc(point.text)}${citationsHtml(point.citations, mapId)}</li>`)
            .join("")}</ul>`
        : ""
    }
    ${data.demo ? '<p class="empty-note">demo expansion — add GROQ_API_KEY for synthesized depth 🧪</p>' : ""}
    ${
      followUps.length
        ? `<div class="followups">${followUps
            .map(
              (question) =>
                `<button type="button" class="followup" data-action="followup" data-question="${esc(question)}">${esc(question)} →</button>`
            )
            .join("")}</div>`
        : ""
    }
    ${sourceLinks ? `<div class="expansion-sources">${sourceLinks}</div>` : ""}`;
}

async function expandIdea(button) {
  if (!state.brief) return;
  const index = Number(button.dataset.ideaIndex);
  const idea = state.brief.key_ideas?.[index];
  if (!idea) return;
  const card = button.closest(".idea-card");
  const grid = button.closest(".ideas");
  if (!card || !grid || grid.querySelector(`.expansion[data-idea-index="${index}"]`)) return;

  button.disabled = true;
  const original = button.textContent;
  button.textContent = "GOING DOWN THE RABBIT HOLE… 🕳️";

  try {
    const response = await fetch("/api/expand", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic: state.topic,
        node_title: idea.title,
        node_summary: idea.summary || "",
      }),
    });
    let data = {};
    try {
      data = await response.json();
    } catch {
      data = {};
    }
    if (!response.ok) {
      throw new Error(data.detail || "Could not expand this branch.");
    }
    const mapId = `exp${++state.expandCounter}`;
    registerSources(mapId, data.sources || []);
    const panel = document.createElement("div");
    panel.className = "expansion";
    panel.dataset.ideaIndex = String(index);
    panel.innerHTML = renderExpansion(data, mapId);
    grid.appendChild(panel);
    button.textContent = "DRAGGED DOWN THE HOLE ✓";
    panel.scrollIntoView({ block: "nearest", behavior: "smooth" });
  } catch (error) {
    button.disabled = false;
    button.textContent = original;
    toast(error.message || "Could not expand this branch.", true);
  }
}

/* ---------- source dialog ---------- */

function openSource(key) {
  const source = state.sourceRegistry.get(key);
  if (!source) return;
  const dialog = $("#sourceDialog");
  const url = safeUrl(source.url);
  const authors = (source.authors || []).join(", ");
  $("#sourceDialogCard").innerHTML = `
    <div class="window-bar" aria-hidden="true">
      <span class="wb-dots"><i></i><i></i><i></i></span>
      <span class="wb-title">SOURCE_${esc(String(source.number).padStart(2, "0"))}.txt — RECEIPT VIEWER</span>
      <span class="wb-x">✕</span>
    </div>
    <div class="dialog-inner">
      <div class="dialog-head">
        <div>
          <p class="kicker">RECEIPT #${source.number}</p>
          <h3 class="dialog-title">${esc(source.title)}</h3>
        </div>
        <button type="button" class="icon-btn" data-close-dialog aria-label="Close source details">✕</button>
      </div>
      <div class="dialog-meta">${esc(sourceMeta(source))}${authors ? ` · ${esc(authors)}` : ""}</div>
      <p class="dialog-snippet">${esc(source.snippet || "No excerpt was available for this source.")}</p>
      ${url ? `<a class="dialog-link" href="${esc(url)}" target="_blank" rel="noopener noreferrer">OPEN SOURCE ↗</a>` : ""}
    </div>
  `;
  if (typeof dialog.showModal === "function") {
    if (!dialog.open) dialog.showModal();
  } else {
    dialog.setAttribute("open", "");
  }
}

/* ---------- library ---------- */

function loadLibrary() {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE.library) || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveLibrary() {
  try {
    localStorage.setItem(STORAGE.library, JSON.stringify(state.library));
  } catch {
    toast("Could not save locally (browser storage is blocked).", true);
  }
  updateLibraryCount();
}

function updateLibraryCount() {
  const el = $("#libraryCount");
  if (el) el.textContent = String(state.library.length);
}

function renderLibrary() {
  const list = $("#libraryList");
  if (!list) return;
  if (!state.library.length) {
    list.innerHTML =
      '<div class="library-empty">No saved briefs yet. Hit “SAVE IT 💾” on any brief and it will live here in this browser. No accounts, no cloud, just vibes.</div>';
    return;
  }
  list.innerHTML = state.library
    .map(
      (item) => `<div class="library-item">
        <button type="button" class="library-item-main" data-library-load="${esc(item.key)}">
          <div class="library-item-title">${esc(item.brief?.title || item.key)}</div>
          <div class="library-item-meta">${esc(item.brief?.one_liner || "")}</div>
          <div class="library-item-date">SAVED ${esc(new Date(item.savedAt).toLocaleDateString().toUpperCase())}</div>
        </button>
        <button type="button" class="icon-btn" data-library-delete="${esc(item.key)}" aria-label="Delete saved brief">✕</button>
      </div>`
    )
    .join("");
}

function toggleSave() {
  if (!state.brief) return;
  const key = briefKey(state.brief);
  const existing = state.library.findIndex((item) => item.key === key);
  if (existing >= 0) {
    state.library.splice(existing, 1);
    toast("removed from the vault 📤");
  } else {
    state.library.unshift({ key, savedAt: Date.now(), brief: state.brief });
    toast("saved to the vault 💾 (local only)");
  }
  saveLibrary();
  updateSaveButton();
  renderLibrary();
}

function openLibrary() {
  renderLibrary();
  $("#libraryDrawer").classList.remove("hidden");
  $("#drawerBackdrop").classList.remove("hidden");
}

function closeLibrary() {
  $("#libraryDrawer").classList.add("hidden");
  $("#drawerBackdrop").classList.add("hidden");
}

/* ---------- markdown export ---------- */

function exportMarkdown() {
  const brief = state.brief;
  if (!brief) return;
  const numberById = new Map((brief.sources || []).map((source) => [source.id, source.number]));
  const cite = (ids) => {
    const numbers = (ids || []).map((id) => numberById.get(id)).filter(Boolean);
    return numbers.length ? ` [${numbers.join(", ")}]` : "";
  };
  const lines = [];
  lines.push(`# ${brief.title || brief.topic}`, "");
  if (brief.one_liner) lines.push(`> ${brief.one_liner}`, "");
  if (brief.demo) lines.push("_Demo brief — add GROQ_API_KEY for full synthesis._", "");

  lines.push("## The 30-second version", "", `${brief.thirty_second?.text || ""}${cite(brief.thirty_second?.citations)}`, "");
  lines.push("## Mental model", "", `${brief.mental_model?.text || ""}${cite(brief.mental_model?.citations)}`, "");
  if (brief.mental_model?.where_it_breaks) {
    lines.push(`**Where it breaks:** ${brief.mental_model.where_it_breaks}`, "");
  }
  lines.push("## Layers", "");
  for (const [key, label] of [
    ["eli5", "ELI5"],
    ["practitioner", "Practitioner"],
    ["expert", "Expert"],
  ]) {
    lines.push(`### ${label}`, "", `${brief.layers?.[key]?.text || ""}${cite(brief.layers?.[key]?.citations)}`, "");
  }
  if (brief.jargon?.length) {
    lines.push("## Jargon decoder", "");
    for (const item of brief.jargon) lines.push(`- **${item.term}** — ${item.meaning}`);
    lines.push("");
  }
  if (brief.key_ideas?.length) {
    lines.push("## Key ideas", "");
    for (const idea of brief.key_ideas) {
      lines.push(`### ${idea.title}`, "", `${idea.summary}${cite(idea.citations)}`, "");
    }
  }
  lines.push("## Landscape", "", "### Consensus", "");
  for (const point of brief.landscape?.consensus || []) lines.push(`- ${point.text}${cite(point.citations)}`);
  lines.push("", "### Contested", "");
  for (const point of brief.landscape?.contested || []) lines.push(`- ${point.text}${cite(point.citations)}`);
  lines.push("");
  if (brief.how_people_talk) {
    lines.push("## How people talk about it", "");
    for (const [label, items] of [
      ["Framings", brief.how_people_talk.framings],
      ["Good questions", brief.how_people_talk.good_questions],
      ["Analogies", brief.how_people_talk.analogies],
    ]) {
      lines.push(`### ${label}`, "");
      for (const item of items || []) lines.push(`- ${item}`);
      lines.push("");
    }
  }
  if (brief.know_your_limits) {
    lines.push("## Know your limits", "", "### Don't claim", "");
    for (const item of brief.know_your_limits.dont_claim || []) lines.push(`- ${item}`);
    lines.push("", "### Say instead", "");
    for (const item of brief.know_your_limits.say_instead || []) lines.push(`- ${item}`);
    lines.push("");
  }
  if (brief.canon?.length) {
    lines.push("## Canon", "");
    for (const item of brief.canon) lines.push(`- **${item.name}** (${item.kind}) — ${item.why}`);
    lines.push("");
  }
  if (brief.larp_check?.length) {
    lines.push("## Larp check", "");
    brief.larp_check.forEach((item, index) => {
      lines.push(`${index + 1}. **${item.question}**`, "", `   ${item.answer}`, "");
    });
  }
  lines.push("## Sources", "");
  for (const source of brief.sources || []) {
    const meta = [source.venue, source.year ? `(${source.year})` : ""].filter(Boolean).join(" ");
    lines.push(`${source.number}. ${source.title}${meta ? ` — ${meta}` : ""}${source.url ? ` ${source.url}` : ""}`);
  }

  const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `larpmax-${slugify(brief.topic || brief.title)}.md`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast("exported markdown 📝 go forth and cite");
}

/* ---------- streaming search ---------- */

function setStep(stage, message) {
  if (stage === "synthesizing") markStepDone("retrieving");
  $$(".step").forEach((step) => {
    if (step.dataset.step === stage) step.classList.add("active");
  });
  const status = $(`.step[data-step="${stage}"] .step-status`);
  if (status) status.textContent = "working…";
  if (message) $("#progressSub").textContent = message;
}

function markStepDone(stage) {
  const step = $(`.step[data-step="${stage}"]`);
  if (!step) return;
  step.classList.remove("active");
  step.classList.add("done");
  const status = step.querySelector(".step-status");
  if (status) status.textContent = "done ✓";
}

function resetProgress() {
  $$(".step").forEach((step) => step.classList.remove("active", "done"));
  $("#progressSources").innerHTML = "";
  $("#progressTitle").textContent = "COOKING YOUR LARP BRIEF…";
  $("#progressSub").textContent = "Real sources first. Synthesis second. No vibes-only claims.";
  setStep("retrieving");
}

function showProgressSources(sources) {
  const el = $("#progressSources");
  const chips = [`<span class="progress-source"><strong>${sources.length}</strong> RECEIPTS FOUND 🧾</span>`];
  for (const source of sources.slice(0, 8)) {
    chips.push(
      `<span class="progress-source">${esc(source.type)} · ${esc(source.title)}</span>`
    );
  }
  el.innerHTML = chips.join("");
}

function hideProgress() {
  $("#progress").classList.add("hidden");
}

function showError(message) {
  hideProgress();
  document.body.classList.remove("has-brief");
  const root = $("#briefRoot");
  root.innerHTML = `<div class="error-card">
    <h2>THAT RABBIT HOLE COLLAPSED 💀</h2>
    <p>${esc(message || "Something went wrong while building the brief.")}</p>
    <button type="button" class="primary-btn" data-action="retry" data-topic="${esc(state.topic)}">RUN IT BACK ↻</button>
  </div>`;
  root.classList.remove("hidden");
}

function handleStreamEvent(event) {
  if (event.type === "status") {
    setStep(event.stage, event.message);
  } else if (event.type === "sources") {
    showProgressSources(event.sources || []);
    markStepDone("retrieving");
  } else if (event.type === "brief") {
    showBrief(event.brief);
    $("#searchBtn").disabled = false;
    window.scrollTo({ top: 0, behavior: "smooth" });
  } else if (event.type === "error") {
    showError(event.message);
    $("#searchBtn").disabled = false;
  } else if (event.type === "done") {
    hideProgress();
  }
}

async function streamBrief(topic, onEvent) {
  const response = await fetch("/api/brief-stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic }),
  });
  if (!response.ok) {
    let detail = "";
    try {
      const body = await response.json();
      detail = body.detail || "";
    } catch {
      /* ignore */
    }
    throw new Error(detail || `Request failed (${response.status}).`);
  }
  if (!response.body) throw new Error("Streaming is not supported in this browser.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const raw = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of raw.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload) continue;
        try {
          onEvent(JSON.parse(payload));
        } catch (error) {
          console.error("Could not parse stream event", error);
        }
      }
      boundary = buffer.indexOf("\n\n");
    }
  }
}

async function runSearch(topic) {
  const clean = String(topic || "").trim();
  if (!clean) return;
  const searchId = ++activeSearchId;
  state.topic = clean;
  $("#topicInput").value = clean;
  $("#hero").classList.add("compact");
  document.body.classList.remove("has-brief");
  $("#briefRoot").classList.add("hidden");
  $("#briefRoot").innerHTML = "";
  $("#progress").classList.remove("hidden");
  resetProgress();
  $("#searchBtn").disabled = true;
  window.scrollTo({ top: 0, behavior: "smooth" });

  try {
    await streamBrief(clean, (event) => {
      if (searchId !== activeSearchId) return;
      handleStreamEvent(event);
    });
  } catch (error) {
    if (searchId !== activeSearchId) return;
    showError(error.message || "Something went wrong.");
  } finally {
    if (searchId === activeSearchId) $("#searchBtn").disabled = false;
  }
}

function resetHome() {
  activeSearchId += 1;
  state.brief = null;
  state.topic = "";
  document.body.classList.remove("has-brief");
  $("#hero").classList.remove("compact");
  $("#briefRoot").classList.add("hidden");
  $("#briefRoot").innerHTML = "";
  $("#progress").classList.add("hidden");
  $("#searchBtn").disabled = false;
  $("#topicInput").value = "";
  $("#topicInput").focus();
  setAura(0);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ---------- event handling ---------- */

function switchLayer(button) {
  const card = button.closest(".card");
  if (!card) return;
  const layer = button.dataset.layerTab;
  $$(".layer-tab", card).forEach((tab) => {
    const active = tab === button;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  $$(".layer-panel", card).forEach((panel) =>
    panel.classList.toggle("active", panel.dataset.layerPanel === layer)
  );
}

function handleBriefClick(event) {
  const button = event.target.closest("button");
  if (!button) return;
  const action = button.dataset.action;

  if (action === "save") {
    toggleSave();
  } else if (action === "export") {
    exportMarkdown();
  } else if (action === "expand") {
    expandIdea(button);
  } else if (action === "followup") {
    const question = button.dataset.question;
    if (question) runSearch(`${state.topic} ${question}`);
  } else if (action === "retry") {
    const topic = button.dataset.topic || state.topic;
    if (topic) runSearch(topic);
  } else if (action === "reveal-quiz") {
    revealQuiz(button);
  } else if (action === "grade-quiz") {
    gradeQuiz(button);
  } else if (button.dataset.layerTab) {
    switchLayer(button);
  }
}

function handleDocumentClick(event) {
  const cite = event.target.closest(".cite");
  if (cite) {
    openSource(cite.dataset.key);
    return;
  }
  const closeDialog = event.target.closest("[data-close-dialog]");
  if (closeDialog) {
    const dialog = $("#sourceDialog");
    if (typeof dialog.close === "function") dialog.close();
    else dialog.removeAttribute("open");
    return;
  }
  const loadButton = event.target.closest("[data-library-load]");
  if (loadButton) {
    const item = state.library.find((entry) => entry.key === loadButton.dataset.libraryLoad);
    if (item) {
      closeLibrary();
      $("#topicInput").value = item.brief.topic || "";
      $("#hero").classList.add("compact");
      showBrief(item.brief);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
    return;
  }
  const deleteButton = event.target.closest("[data-library-delete]");
  if (deleteButton) {
    const key = deleteButton.dataset.libraryDelete;
    state.library = state.library.filter((entry) => entry.key !== key);
    saveLibrary();
    renderLibrary();
    if (state.brief && briefKey(state.brief) === key) updateSaveButton();
    toast("removed from the vault 📤");
    return;
  }
  const webringButton = event.target.closest("[data-webring]");
  if (webringButton) {
    const lines = {
      SchizoScholar: "← SchizoScholar says: 'we miss GeoCities too'",
      YapCentral: "YapCentral says: 'you yap, therefore you are'",
      CiteOrCry: "CiteOrCry → says: 'receipts or it didn't happen 🧾'",
    };
    toast(lines[webringButton.dataset.webring] || "webring portal goes brrr 🌀");
  }
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) return;
    state.health = await response.json();
    if (!state.health.llm_configured) {
      const note = $("#modeNote");
      note.textContent =
        "🧪 DEMO MODE: GROQ_API_KEY is not set on the server, so briefs are assembled from real sources without AI synthesis. Add the key to .env and restart for the full brainrot treatment.";
      note.classList.remove("hidden");
    }
  } catch {
    /* health is informational only */
  }
}

/* ---------- brainrot widgets ---------- */

function toggleMusic() {
  musicOn = !musicOn;
  document.body.classList.toggle("music-on", musicOn);
  const header = $("#musicBtn");
  if (header) header.setAttribute("aria-pressed", String(musicOn));
  const play = $("#musicPlayBtn");
  if (play) play.setAttribute("aria-pressed", String(musicOn));
  const icon = $("#musicPlayIcon");
  if (icon) icon.textContent = musicOn ? "⏸" : "▶";
  const label = $("#musicPlayLabel");
  if (label) label.textContent = musicOn ? "PAUSE" : "PLAY";
  toast(musicOn ? "now playing: lofi citations to study/larp to 🎧" : "paused. silence is also a vibe 🤫");
}

function setupVisitorCounter() {
  const el = $("#visitorCount");
  if (!el) return;
  let visits = 0;
  try {
    visits = parseInt(localStorage.getItem(STORAGE.visits) || "0", 10) || 0;
  } catch {
    visits = 0;
  }
  visits += 1;
  try {
    localStorage.setItem(STORAGE.visits, String(visits));
  } catch {
    /* storage blocked; still show something */
  }
  const total = 1337 + visits;
  el.textContent = String(total).padStart(6, "0");
}

function startBrainrotClock() {
  const el = $("#brainrotClock");
  if (!el) return;
  const tick = () => {
    const now = new Date();
    const hh = String(now.getHours()).padStart(2, "0");
    const mm = String(now.getMinutes()).padStart(2, "0");
    el.textContent = `brainrot o'clock · ${hh}:${mm}`;
  };
  tick();
  setInterval(tick, 15000);
}

function signGuestbook() {
  const messages = [
    "xX_sigmaSeeker_Xx: 'this site cured my larping, 10/10'",
    "brainrotEnjoyer99: 'came for the vibes, stayed for the citations 💀'",
    "prof_yap: 'I cited this in my actual seminar. help.'",
    "lurker_404: 'signed the guestbook. still no thoughts 🫧'",
    "citationGremlin: 'the receipts go hard ngl 🧾'",
  ];
  const entry = messages[Math.floor(Math.random() * messages.length)];
  toast(`✍️ ${entry}`);
}

function setupCursorTrail() {
  const finePointer = window.matchMedia("(pointer: fine)").matches;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!finePointer || reducedMotion) return;
  const emojis = ["✨", "⭐", "💀", "🧠", "🔥", "💅", "😭", "⚡", "🫠", "🪩"];
  let last = 0;
  document.addEventListener(
    "pointermove",
    (event) => {
      const now = performance.now();
      if (now - last < 55) return;
      last = now;
      const span = document.createElement("span");
      span.className = "trail-emoji";
      span.setAttribute("aria-hidden", "true");
      span.textContent = emojis[Math.floor(Math.random() * emojis.length)];
      span.style.left = `${event.clientX}px`;
      span.style.top = `${event.clientY}px`;
      span.style.fontSize = `${16 + Math.floor(Math.random() * 12)}px`;
      document.body.appendChild(span);
      setTimeout(() => span.remove(), 720);
    },
    { passive: true }
  );
}

function init() {
  state.library = loadLibrary();
  updateLibraryCount();
  renderLibrary();
  setAura(0);

  $("#searchForm").addEventListener("submit", (event) => {
    event.preventDefault();
    runSearch($("#topicInput").value);
  });

  $("#suggestions").addEventListener("click", (event) => {
    const button = event.target.closest("[data-topic]");
    if (!button) return;
    $("#topicInput").value = button.dataset.topic;
    runSearch(button.dataset.topic);
  });

  $("#brandBtn").addEventListener("click", resetHome);
  $("#libraryBtn").addEventListener("click", openLibrary);
  $("#closeLibraryBtn").addEventListener("click", closeLibrary);
  $("#drawerBackdrop").addEventListener("click", closeLibrary);
  $("#briefRoot").addEventListener("click", handleBriefClick);
  document.addEventListener("click", handleDocumentClick);

  const musicBtn = $("#musicBtn");
  if (musicBtn) musicBtn.addEventListener("click", toggleMusic);
  const musicPlayBtn = $("#musicPlayBtn");
  if (musicPlayBtn) musicPlayBtn.addEventListener("click", toggleMusic);
  const guestbookBtn = $("#guestbookBtn");
  if (guestbookBtn) guestbookBtn.addEventListener("click", signGuestbook);

  const dialog = $("#sourceDialog");
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      if (typeof dialog.close === "function") dialog.close();
      else dialog.removeAttribute("open");
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeLibrary();
  });

  setupVisitorCounter();
  startBrainrotClock();
  setupCursorTrail();
  loadHealth();
}

init();
