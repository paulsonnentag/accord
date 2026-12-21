// Stochord trainer: learn the seven finger presses, a few letters at a time.
// The letter groups come from layout.json. Letters only for now: spaces and
// punctuation in the practice text are skipped automatically.
"use strict";

const FINGERS = ["I", "M", "R", "P"];
const FBIT = { I: 1, M: 2, R: 4, P: 8 };
const runMask = (r) => r.split("+").reduce((m, f) => m | FBIT[f], 0);
const LETTER_RUNS = ["I", "M", "R", "P", "I+M", "M+R", "R+P"];
const MASK_RUN = {};
LETTER_RUNS.forEach((r) => { MASK_RUN[runMask(r)] = r; });

// Levels: start with the 4 most frequent letters, then add 2 at a time.
const LEVELS = ["etoa", "in", "sr", "hl", "du", "cy", "mg", "wf", "pb", "vk", "jxqz"];
const SENTENCE_LEVEL = LEVELS.length;      // the last level: real sentences
const PASS_ACC = 0.95;
const STORE_KEY = "stochord-trainer-v2";

const $ = (s) => document.querySelector(s);
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v != null) e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
const pct = (x) => (x == null || isNaN(x) ? "–" : Math.round(100 * x) + "%");
const pick = (a) => a[Math.floor(Math.random() * a.length)];
function weightedPick(items, w) {
  let t = 0;
  for (const x of w) t += x;
  let r = Math.random() * t;
  for (let i = 0; i < items.length; i++) { r -= w[i]; if (r <= 0) return items[i]; }
  return items[items.length - 1];
}

// ------------------------------------------------------------------ storage
const DEFAULTS = { input: matchMedia("(pointer: coarse)").matches ? "touch" : "keyboard", hand: "right", padW: 140, padH: 72, padGap: 8 };
let store = load();
function load() {
  let s = {};
  try { s = JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch (e) { s = {}; }
  return { settings: { ...DEFAULTS, ...(s.settings || {}) }, level: s.level || 0, passed: s.passed || [],
    sessions: s.sessions || [], letters: s.letters || {}, log: s.log || [] };
}
function save() {
  // every press is kept (expected, pressed, timing) for later layout work
  if (store.log.length > 20000) store.log = store.log.slice(-20000);
  try { localStorage.setItem(STORE_KEY, JSON.stringify(store)); } catch (e) { /* storage full */ }
}
const S = () => store.settings;

// ------------------------------------------------------------------ data
let LAYOUT, LETTER_RUN = {}, RUN_LETTERS = {}, WORDS = [], SENTENCES = [];

// ------------------------------------------------------------------ presses
// A press is the set of fingers that were down together; it counts when all are lifted.
const rec = { down: new Map(), chord: 0, first: 0, lastLand: 0, lastEnd: 0 };
function fingerDown(f) {
  const t = performance.now();
  if (rec.down.size === 0) { rec.chord = 0; rec.first = t; }
  rec.down.set(f, (rec.down.get(f) || 0) + 1);
  rec.chord |= FBIT[f];
  rec.lastLand = t;
  padState();
}
function fingerUp(f) {
  if (!rec.down.has(f)) return;
  const c = rec.down.get(f) - 1;
  if (c > 0) { rec.down.set(f, c); return; }
  rec.down.delete(f);
  padState();
  if (rec.down.size) return;
  const t = performance.now();
  const press = { run: MASK_RUN[rec.chord] || null, mask: rec.chord, held: t - rec.first, spread: rec.lastLand - rec.first, gap: rec.first - rec.lastEnd };
  rec.lastEnd = t;
  onPress(press);
}

const KEYS = { right: { KeyJ: "I", KeyK: "M", KeyL: "R", Semicolon: "P" }, left: { KeyF: "I", KeyD: "M", KeyS: "R", KeyA: "P" },
  ctrl: { F13: "I", F14: "M", F15: "R", F16: "P" } };
const keyFinger = (e) => KEYS[S().hand][e.code] || KEYS.ctrl[e.code] || null;
document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  const f = keyFinger(e);
  if (f) { e.preventDefault(); if (!e.repeat) fingerDown(f); return; }
  if (e.code === "Enter" && !$("#view-train").classList.contains("hidden")) {
    e.preventDefault();
    if (session && session.done) afterResult();
    else if (screen === "intro") startTyping();
  }
});
document.addEventListener("keyup", (e) => { const f = keyFinger(e); if (f) { e.preventDefault(); fingerUp(f); } });
window.addEventListener("blur", () => { rec.down.clear(); padState(); });

function buildPads() {
  const box = $("#pads");
  box.innerHTML = "";
  box.append(el("div", { id: "pad-hint", class: "pad-hint hidden" }));
  for (const f of FINGERS) {
    const p = el("div", { class: "pad", "data-f": f }, { I: "index", M: "middle", R: "ring", P: "pinky" }[f]);
    const active = new Set();
    p.addEventListener("pointerdown", (e) => { e.preventDefault(); p.setPointerCapture(e.pointerId); active.add(e.pointerId); fingerDown(f); });
    const up = (e) => { if (active.delete(e.pointerId)) fingerUp(f); };
    p.addEventListener("pointerup", up);
    p.addEventListener("pointercancel", up);
    box.append(p);
  }
  layoutPads();
}
const usePads = () => S().input === "touch";
const typingNow = () => screen === "typing" && session && !session.done && !$("#view-train").classList.contains("hidden");
function layoutPads() {
  const s = S(), box = $("#pads");
  // the pads appear only while a practice text is being typed
  box.classList.toggle("hidden", !(usePads() && typingNow()));
  if (!usePads()) return;
  const g = s.padGap, w = Math.min(s.padW, innerWidth * 0.6), h = Math.min(s.padH, (innerHeight * 0.62 - 5 * g) / 4);
  box.style.height = 4 * h + 5 * g + "px";
  // right hand: fingertips on the left edge of the phone (and vice versa)
  const left = s.hand === "right";
  box.querySelectorAll(".pad").forEach((p, i) => Object.assign(p.style, {
    width: w + "px", height: h + "px", top: g + i * (h + g) + "px", left: left ? g + "px" : "", right: left ? "" : g + "px" }));
  // after a mistake: light the pads to press and show their letters right beside them
  const hint = session && session.help;
  const m = hint ? runMask(hint.run) : 0;
  box.querySelectorAll(".pad").forEach((p) => p.classList.toggle("hint", !!(m & FBIT[p.dataset.f])));
  const lab = $("#pad-hint");
  lab.classList.toggle("hidden", !hint);
  if (hint) {
    const idx = FINGERS.filter((f) => m & FBIT[f]).map((f) => FINGERS.indexOf(f));
    const mid = g + ((idx[0] + idx[idx.length - 1]) / 2) * (h + g) + h / 2;
    lab.innerHTML = "";
    const letter = hint.ch.toLowerCase();
    [...RUN_LETTERS[hint.run]].forEach((c, i) => lab.append(i ? " " : "", c === letter ? el("b", {}, c) : c));
    Object.assign(lab.style, { top: mid + "px", left: left ? w + 2 * g + 8 + "px" : "", right: left ? "" : w + 2 * g + 8 + "px" });
  }
}
window.addEventListener("resize", layoutPads);
// no zooming: iOS ignores user-scalable=no, so block double-tap and pinch gestures
let lastTouchEnd = 0;
document.addEventListener("touchend", (e) => { const t = Date.now(); if (t - lastTouchEnd < 350) e.preventDefault(); lastTouchEnd = t; }, { passive: false });
document.addEventListener("dblclick", (e) => e.preventDefault(), { passive: false });
document.addEventListener("gesturestart", (e) => e.preventDefault(), { passive: false });
function padState() { document.querySelectorAll(".pad[data-f]").forEach((p) => p.classList.toggle("on", rec.down.has(p.dataset.f))); }
function buzz(err) { if (navigator.vibrate) navigator.vibrate(err ? [30, 40, 30] : 6); }

// ------------------------------------------------------------------ practice text
function known(level) { return LEVELS.slice(0, Math.min(level, LEVELS.length - 1) + 1).join(""); }
function errRate(l) { const s = store.letters[l]; return s && s[0] >= 5 ? s[1] / s[0] : 0.1; }

function practiceText(level) {
  if (level >= SENTENCE_LEVEL) {
    const out = [];
    while (out.join(" ").length < 110) out.push(pick(SENTENCES));
    return out.join(" ");
  }
  const letters = known(level), fresh = LEVELS[level], set = new Set(letters);
  const pool = [];
  for (const w of WORDS) {
    if (w.length >= 2 && w.length <= 8 && [...w].every((c) => set.has(c))) pool.push(w);
    if (pool.length >= 400) break;
  }
  // words with the new letters and with often-missed letters come up more
  const weight = (w) => (1 + 3 * [...w].some((c) => fresh.includes(c))) * (1 + 5 * Math.max(...[...w].map(errRate)));
  const ws = pool.map(weight);
  const words = [];
  for (let i = 0; i < 15; i++) {
    // with few real words (first levels), mix in short letter groups
    if (!pool.length || (pool.length < 25 && Math.random() < 0.4)) {
      let s = "";
      const n = 2 + Math.floor(Math.random() * 3);
      for (let k = 0; k < n; k++) s += Math.random() < 0.5 ? pick(fresh) : pick(letters);
      words.push(s);
    } else words.push(weightedPick(pool, ws));
  }
  return words.join(" ");
}

// ------------------------------------------------------------------ session
let session = null;   // current exercise
let screen = "intro"; // intro | typing

function startLevel(level) {
  store.level = level;
  save();
  screen = "intro";
  session = null;
  renderTrain();
}
function startTyping() {
  const text = practiceText(store.level);
  const tokens = [...text].map((ch) => {
    const run = LETTER_RUN[ch.toLowerCase()];
    return run ? { ch, run, state: null } : { ch, skip: true };
  });
  session = { level: store.level, tokens, pos: 0, n: 0, ok: 0, started: 0, help: null, done: false, missed: {} };
  lastShift = 0;
  skip();
  screen = "typing";
  renderTrain();
}
function skip() { while (session.pos < session.tokens.length && session.tokens[session.pos].skip) session.pos++; }

function onPress(p) {
  if (!session || session.done || screen !== "typing" || $("#view-train").classList.contains("hidden")) return;
  const t = session.tokens[session.pos];
  if (!session.started) session.started = performance.now();
  const ok = p.run === t.run;
  const firstTry = t.state === null;
  const l = t.ch.toLowerCase();
  store.log.push({ t: Date.now(), letter: l, exp: t.run, got: p.run || "mask" + p.mask, ok, gap: Math.round(p.gap), held: Math.round(p.held), spread: Math.round(p.spread) });
  if (firstTry) {
    session.n++;
    const ls = (store.letters[l] = store.letters[l] || [0, 0]);
    ls[0]++;
    if (ok) session.ok++;
    else { ls[1]++; session.missed[l] = (session.missed[l] || 0) + 1; }
  }
  if (ok) {
    if (t.state === null) t.state = "ok";
    session.help = null;
    session.pos++;
    skip();
    buzz(false);
    if (session.pos >= session.tokens.length) finish();
  } else {
    t.state = "err";
    session.help = t;      // the press is shown only after a mistake
    buzz(true);
  }
  save();
  renderTrain();
}

function finish() {
  session.done = true;
  const min = Math.max(1e-6, (performance.now() - session.started) / 60000);
  const acc = session.n ? session.ok / session.n : 0;
  const r = { date: new Date().toISOString(), level: session.level, acc, wpm: session.tokens.length / 5 / min, seconds: Math.round(min * 60) };
  r.passed = acc >= PASS_ACC;
  session.result = r;
  store.sessions.push(r);
  if (r.passed && !store.passed.includes(session.level)) store.passed.push(session.level);
  save();
}
function afterResult() {
  if (session.result.passed && session.level < SENTENCE_LEVEL) startLevel(session.level + 1);
  else startTyping();
}
const unlocked = (lv) => lv === 0 || store.passed.includes(lv - 1) || store.passed.includes(lv);

// ------------------------------------------------------------------ rendering
function dots(run) {
  const m = runMask(run);
  return el("span", { class: "fingers", title: run }, FINGERS.map((f) => el("i", { class: m & FBIT[f] ? "on" : "" })));
}
function groupLine(run, letter) {
  return el("span", { class: "group" }, run + "  ", ...[...RUN_LETTERS[run]].flatMap((c, i) => [i ? " " : "", c === letter ? el("b", {}, c) : c]));
}
function levelName(lv) { return lv >= SENTENCE_LEVEL ? "Sentences" : LEVELS[lv].split("").join(" "); }

let lastShift = 0;
function renderTrain() {
  const v = $("#view-train");
  v.innerHTML = "";
  queueMicrotask(layoutPads);
  const bar = el("div", { class: "levels" });
  for (let lv = 0; lv <= SENTENCE_LEVEL; lv++) {
    const b = el("button", { class: (store.passed.includes(lv) ? "passed " : "") + (lv === store.level ? "current" : ""), title: levelName(lv), onclick: () => startLevel(lv) },
      lv >= SENTENCE_LEVEL ? "Sentences" : String(lv + 1));
    if (!unlocked(lv)) b.disabled = true;
    bar.append(b);
  }
  if (screen !== "typing" || !session || session.done) v.append(bar);

  if (screen === "intro" || !session) {
    const lv = store.level;
    const box = el("div", { class: "intro" });
    if (lv >= SENTENCE_LEVEL) {
      box.append(el("div", {}, el("b", {}, "Sentences")), el("p", { class: "muted" }, "All letters. Spaces and punctuation are skipped for you."));
    } else {
      box.append(el("div", {}, el("b", {}, `Level ${lv + 1}`), lv ? ` · ${known(lv - 1).length} letters known, ${LEVELS[lv].length} new` : " · your first letters"));
      box.append(el("div", { class: "new" }, [...LEVELS[lv]].map((c) => el("div", {}, el("b", {}, c), dots(LETTER_RUN[c]), el("span", { class: "muted" }, LETTER_RUN[c])))));
      box.append(el("p", { class: "muted" }, "Remember these presses. While you type, a press is shown only after a mistake."));
    }
    box.append(el("button", { class: "primary", onclick: startTyping }, "Start"));
    v.append(box);
    return;
  }

  const s = session;
  if (s.help && !usePads()) {
    const help = el("div", { class: "help" });
    help.append(dots(s.help.run), groupLine(s.help.run, s.help.ch.toLowerCase()));
    v.append(help);
  }
  const track = el("div", { class: "track" });
  let cur = null;
  s.tokens.forEach((t, i) => {
    const cls = t.skip ? "skip" : i === s.pos && !s.done ? "cur" : i < s.pos ? (t.state === "err" ? "err" : "ok") : "";
    const sp = el("span", { class: cls }, t.ch);
    if (i === Math.min(s.pos, s.tokens.length - 1)) cur = sp;
    track.append(sp);
  });
  const target = el("div", { class: "target" }, track);
  v.append(target);
  // One line that scrolls: keep the current letter at a fixed spot.
  track.style.transform = `translateX(${lastShift}px)`;
  requestAnimationFrame(() => {
    if (!cur) return;
    const shift = Math.round(target.clientWidth * 0.3 - cur.offsetLeft - cur.offsetWidth / 2);
    lastShift = Math.min(0, shift);
    track.style.transition = "transform .12s ease-out";
    track.style.transform = `translateX(${lastShift}px)`;
  });

  if (s.done) {
    const r = s.result, next = r.passed && s.level < SENTENCE_LEVEL;
    v.append(el("div", { class: "result" },
      el("div", { class: "big " + (r.passed ? "pass" : "fail") }, `${pct(r.acc)} · ${Math.round(r.wpm)} wpm`),
      el("div", { class: "muted" }, r.passed ? (next ? "Passed. Next level unlocked." : "Passed.") : `Reach ${pct(PASS_ACC)} to unlock the next level.`),
      Object.keys(s.missed).length ? el("div", { class: "muted" }, "Missed: " + Object.entries(s.missed).sort((a, b) => b[1] - a[1]).map(([l, n]) => `${l} ×${n}`).join(", ")) : null,
      el("div", { class: "row" },
        el("button", { class: "primary", onclick: afterResult }, next ? "Next level (Enter)" : "Again (Enter)"),
        next ? el("button", { onclick: startTyping }, "Repeat this level") : null)));
  }
}

function renderStats() {
  const v = $("#view-stats");
  v.innerHTML = "";
  const ss = store.sessions;
  if (!ss.length) { v.append(el("p", { class: "muted" }, "No sessions yet.")); return; }
  const last = ss.slice(-10);
  const avg = (k) => last.reduce((a, s) => a + s[k], 0) / last.length;
  v.append(el("div", { class: "kpis" },
    el("div", { class: "kpi" }, el("b", {}, ss.length), "sessions"),
    el("div", { class: "kpi" }, el("b", {}, Math.round(ss.reduce((a, s) => a + s.seconds, 0) / 60)), "minutes"),
    el("div", { class: "kpi" }, el("b", {}, avg("wpm").toFixed(1)), "wpm (last 10)"),
    el("div", { class: "kpi" }, el("b", {}, pct(avg("acc"))), "accuracy (last 10)"),
    el("div", { class: "kpi" }, el("b", {}, store.passed.length), "levels passed")));

  const pts = ss.slice(-30);
  if (pts.length > 1) {
    v.append(el("h2", {}, "Speed (line) and accuracy (dots), last 30 sessions"));
    const W = 600, H = 140, maxW = Math.max(10, ...pts.map((p) => p.wpm));
    const x = (i) => 40 + (i / (pts.length - 1)) * (W - 50);
    const yW = (w) => H - 15 - (w / maxW) * (H - 30);
    const yA = (a) => H - 15 - a * (H - 30);
    const path = pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${yW(p.wpm).toFixed(1)}`).join(" ");
    const circles = pts.map((p, i) => `<circle cx="${x(i).toFixed(1)}" cy="${yA(p.acc).toFixed(1)}" r="3" fill="var(--ok)"/>`).join("");
    const div = el("div");
    div.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      <text x="0" y="${yW(maxW) + 4}">${Math.round(maxW)} wpm</text><text x="0" y="${H - 11}">0</text>
      <path d="${path}" fill="none" stroke="var(--accent)" stroke-width="2"/>${circles}</svg>`;
    v.append(div);
  }

  const letters = Object.entries(store.letters).filter(([, s]) => s[0] >= 3).map(([l, s]) => [l, 1 - s[1] / s[0]]).sort((a, b) => a[1] - b[1]);
  if (letters.length) {
    v.append(el("h2", {}, "Letters, weakest first"));
    v.append(el("div", { class: "bars" }, letters.flatMap(([l, a]) => [
      el("b", {}, l), el("div", { class: "bar" }, el("i", { style: `width:${(100 * a).toFixed(0)}%` })), el("span", {}, pct(a))])));
  }
}

function renderSettings() {
  const v = $("#view-settings");
  v.innerHTML = "";
  const s = S();
  const row = (label, input) => el("div", { class: "setting" }, el("label", {}, label), input);
  const sel = (key, opts) => {
    const e = el("select", { onchange: (ev) => { s[key] = ev.target.value; save(); layoutPads(); } }, opts.map(([val, lab]) => el("option", { value: val }, lab)));
    e.value = s[key];
    return e;
  };
  const range = (key, min, max) => {
    const out = el("span", { class: "muted" }, s[key]);
    return el("span", { style: "display:flex;gap:8px;align-items:center" },
      el("input", { type: "range", min, max, value: s[key], oninput: (ev) => { s[key] = Number(ev.target.value); out.textContent = s[key]; save(); layoutPads(); } }), out);
  };
  const confirmBtn = (label, fn) => {
    let armed = false;
    const b = el("button", { onclick: () => { if (armed) { fn(); b.textContent = "Done"; armed = false; return; } armed = true; b.textContent = "Tap again to confirm"; setTimeout(() => { armed = false; b.textContent = label; }, 3000); } }, label);
    return b;
  };
  v.append(
    row("Input", sel("input", [["touch", "touch pads"], ["keyboard", "keyboard"]])),
    row("Hand", sel("hand", [["right", "right"], ["left", "left"]])),
    row("Pad width", range("padW", 60, 260)),
    row("Pad height", range("padH", 40, 140)),
    row("Pad gap", range("padGap", 0, 30)),
    row("Progress", confirmBtn("Reset levels", () => { store.passed = []; store.level = 0; session = null; screen = "intro"; save(); })),
    row("Statistics", confirmBtn("Clear statistics", () => { Object.assign(store, { sessions: [], letters: {}, log: [] }); save(); })),
    el("p", { class: "muted" }, "Keyboard: right hand J K L ; (index, middle, ring, pinky), left hand F D S A. Press keys together for a pair; a press counts when all keys are up. Touch: the pads sit at the bottom of the screen, index at the top."));
}

function show(view) {
  document.querySelectorAll(".view").forEach((x) => x.classList.add("hidden"));
  $("#view-" + view).classList.remove("hidden");
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  if (view === "train") renderTrain(); else layoutPads();
  if (view === "stats") renderStats();
  if (view === "settings") renderSettings();
}
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));

async function getJSON(url) {
  const r = await fetch(url + "?v=" + (window.TRAINER_VERSION || ""), { cache: "no-cache" });
  if (!r.ok) throw new Error(url + ": " + r.status);
  return r.json();
}
async function init() {
  LAYOUT = await getJSON("layout.json");
  for (const [run, letters] of Object.entries(LAYOUT.letters)) { RUN_LETTERS[run] = letters; for (const c of letters) LETTER_RUN[c] = run; }
  WORDS = (await getJSON("words.json")).words;
  SENTENCES = (await getJSON("sentences.json")).sentences.filter((s) => s.length <= 60);
  buildPads();
  show("train");
}
init().catch((e) => {
  $("#view-train").innerHTML = "";
  $("#view-train").append(el("p", {}, "The trainer could not load: " + e.message), el("button", { onclick: () => location.reload() }, "Reload"));
});
