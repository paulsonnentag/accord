// Stochord trainer: learn the presses a few letters at a time. Two modes:
//   groups  7 finger presses, each a group of letters (layout.json). Letters
//           only: spaces and punctuation are skipped automatically.
//   chords  5 keys with the thumb, one chord for every letter (chords.json),
//           then also spaces, punctuation, numbers and symbols.
"use strict";

const FINGERS = ["I", "M", "R", "P"];
const FBIT = { I: 1, M: 2, R: 4, P: 8, T: 16 };
const runMask = (r) => r.split("+").reduce((m, f) => m | FBIT[f], 0);
const MASK_RUN = {};
for (let m = 1; m < 32; m++) MASK_RUN[m] = ["T", ...FINGERS].filter((f) => m & FBIT[f]).join("+");
const chordMode = () => S().mode === "chords";

// Levels: start with the 4 most frequent letters, then add 2 at a time.
const LEVELS = ["etoa", "in", "sr", "hl", "du", "cy", "mg", "wf", "pb", "vk", "jxqz"];
const EXTRA = { groups: ["Sentences"], chords: ["Marks", "Numbers", "Symbols", "Sentences"] };  // after the letters
const extra = (lv) => EXTRA[S().mode][lv - LEVELS.length] || null;
const lastLevel = () => LEVELS.length + EXTRA[S().mode].length - 1;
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
const DEFAULTS = { mode: "groups", input: matchMedia("(pointer: coarse)").matches ? "touch" : "keyboard", hand: "right", padW: 140, padH: 72, padGap: 8 };
let store = load();
function load() {
  let s = {};
  try { s = JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch (e) { s = {}; }
  const progress = (x) => ({ level: x.level || 0, passed: x.passed || [], sessions: x.sessions || [], letters: x.letters || {}, log: x.log || [] });
  // the 7-press progress stays at the top level, where earlier versions kept it
  return { settings: { ...DEFAULTS, ...(s.settings || {}) }, ...progress(s), chords: progress(s.chords || {}) };
}
function save() {
  // every press is kept (expected, pressed, timing) for later layout work
  for (const p of [store, store.chords]) if (p.log.length > 10000) p.log = p.log.slice(-10000);
  try { localStorage.setItem(STORE_KEY, JSON.stringify(store)); } catch (e) { /* storage full */ }
}
const S = () => store.settings;
const P = () => (chordMode() ? store.chords : store);   // progress and statistics of the current mode

// ------------------------------------------------------------------ data
let LAYOUT, CHORDS, LETTER_RUN = {}, RUN_LETTERS = {}, WORDS = [], SENTENCES = [], MARK_SENTENCES = [];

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
const keyFinger = (e) => {
  if (chordMode() && typingNow() && (e.code === "Space" || e.code === "F17")) return "T";
  return KEYS[S().hand][e.code] || KEYS.ctrl[e.code] || null;
};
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
document.addEventListener("keyup", (e) => { const f = keyFinger(e) || (e.code === "Space" && rec.down.has("T") ? "T" : null); if (f) { e.preventDefault(); fingerUp(f); } });
window.addEventListener("blur", () => { rec.down.clear(); padState(); });

function buildPads() {
  const box = $("#pads");
  box.innerHTML = "";
  box.append(el("div", { id: "pad-hint", class: "pad-hint hidden" }));
  for (const f of chordMode() ? [...FINGERS, "T"] : FINGERS) {
    const p = el("div", { class: "pad", "data-f": f }, { I: "index", M: "middle", R: "ring", P: "pinky", T: "thumb" }[f]);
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
  if (!$("#pad-hint")) return;   // not built yet (a resize while loading)
  // the pads appear only while a practice text is being typed
  box.classList.toggle("hidden", !(usePads() && typingNow()));
  if (!usePads()) return;
  const g = s.padGap, w = Math.min(s.padW, innerWidth * (chordMode() ? 0.36 : 0.6)), h = Math.min(s.padH, (innerHeight * 0.62 - 5 * g) / 4);
  box.style.height = 4 * h + 5 * g + "px";
  // right hand: fingertips on the left edge of the phone (and vice versa)
  const left = s.hand === "right";
  box.querySelectorAll(".pad").forEach((p, i) => {
    // the thumb sits on the other edge, across from index and middle
    const th = p.dataset.f === "T", l = th ? !left : left;
    Object.assign(p.style, { width: w + "px", height: (th ? 2 * h + g : h) + "px", top: (th ? g : g + i * (h + g)) + "px",
      left: l ? g + "px" : "", right: l ? "" : g + "px" });
  });
  // after a mistake: light the pads to press and show their letters right beside them
  const hint = session && session.help;
  const m = hint ? runMask(curRun(hint)) : 0;
  box.querySelectorAll(".pad").forEach((p) => p.classList.toggle("hint", !!(m & FBIT[p.dataset.f])));
  const lab = $("#pad-hint");
  lab.classList.toggle("hidden", !hint);
  if (hint) {
    const idx = FINGERS.filter((f) => m & FBIT[f]).map((f) => FINGERS.indexOf(f));
    if (!idx.length) idx.push(0, 1);   // thumb only
    const mid = g + ((idx[0] + idx[idx.length - 1]) / 2) * (h + g) + h / 2;
    lab.innerHTML = "";
    lab.append(hintLabel(hint));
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
function errRate(l) { const s = P().letters[l]; return s && s[0] >= 5 ? s[1] / s[0] : 0.1; }

function numberItem() {
  const n = (lo, hi) => String(lo + Math.floor(Math.random() * (hi - lo + 1)));
  return pick([() => n(2, 99), () => n(100, 999), () => n(1950, 2030), () => n(0, 9) + n(100, 999), () => n(2, 12) + pick(["am", "pm"])])();
}
function symbolItem() {
  const n = (lo, hi) => String(lo + Math.floor(Math.random() * (hi - lo + 1)));
  return pick([() => n(1, 23) + ":" + n(10, 59), () => n(1, 28) + "/" + n(1, 12), () => n(1, 99) + "." + n(10, 99), () => n(5, 100) + "%",
    () => "$" + n(5, 500), () => "€" + n(5, 500), () => n(100, 999) + "-" + n(1000, 9999), () => n(1, 9) + "+" + n(1, 9) + "=" + n(1, 9),
    () => "(" + n(1, 99) + ")", () => n(1, 9) + "*" + n(1, 9), () => "#" + n(1, 99), () => "@" + n(1, 9) + pick(["am", "pm"]), () => n(1, 9) + "&" + n(1, 9)])();
}
const join = (n, item) => { const out = []; while (out.join(" ").length < n) out.push(item()); return out.join(" "); };

function practiceText(level) {
  const kind = extra(level);
  if (kind === "Marks") return join(90, () => pick(MARK_SENTENCES));
  if (kind === "Numbers" || kind === "Symbols") {
    const item = kind === "Numbers" ? numberItem : symbolItem, words = WORDS.slice(0, 300).filter((w) => w.length <= 4);
    return join(60, () => item() + (Math.random() < 0.4 ? " " + pick(words) : ""));
  }
  // in chord mode, some sentences end with a new line
  if (kind) return join(110, () => pick(SENTENCES) + (chordMode() && Math.random() < 0.5 ? "⏎" : "")).replace(/⏎ /g, "⏎").replace(/⏎$/, "");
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
  P().level = level;
  save();
  screen = "intro";
  session = null;
  renderTrain();
}
function startTyping() {
  const text = practiceText(P().level);
  const tokens = chordMode() ? chordTokens(text, !!extra(P().level)) : [...text].map((ch) => {
    const run = LETTER_RUN[ch.toLowerCase()];
    return run ? { ch, steps: [run], step: 0, state: null } : { ch, skip: true };
  });
  session = { level: P().level, tokens, pos: 0, n: 0, ok: 0, started: 0, help: null, done: false, missed: {} };
  lastShift = 0;
  skip();
  screen = "typing";
  renderTrain();
}
// Chord mode: the presses for every character. The number key switches number
// mode on or off, a space ends it, and pressing it twice capitalises the next letter.
function chordTokens(text, marks) {
  const K = CHORDS.keys, out = [];
  let num = false, start = true, afterMark = false;
  for (const ch of text) {
    const l = ch.toLowerCase(), i = ".!?".indexOf(ch), next = text[out.length + 1];
    let steps = null;
    if (CHORDS.letters[l]) {
      steps = [...(num ? [K.number] : []), ...(marks && ch !== l && !start ? [K.number, K.number] : []), CHORDS.letters[l]];
      num = start = false;
    } else if (!marks) { /* letters only: the rest is skipped */
    } else if (ch === "⏎") {
      steps = [K.enter];
      num = afterMark = false;
      start = true;
    } else if (i >= 0 && (next === " " || next === "⏎" || next === undefined)) {
      steps = Array(i + 2).fill(K.space);           // thumb taps; they include the space
      num = false;
      start = afterMark = true;
    } else if (ch === " ") {
      if (!afterMark) steps = [K.space];
      num = afterMark = false;
    } else if (ch === ",") steps = [K.comma];
    else if (ch === "'") {                          // goes straight back to letters
      steps = [...(num ? [] : [K.number]), CHORDS.symbols[ch]];
      num = false;
    }
    else if (CHORDS.digits[ch] || CHORDS.symbols[ch]) {
      steps = [...(num ? [] : [K.number]), CHORDS.digits[ch] || CHORDS.symbols[ch]];
      num = true;
      start = false;
    }
    out.push(steps ? { ch, steps, step: 0, state: null } : { ch, skip: true });
  }
  return out;
}
const curRun = (t) => t.steps[t.step];
function skip() { while (session.pos < session.tokens.length && session.tokens[session.pos].skip) session.pos++; }

function onPress(p) {
  if (!session || session.done || screen !== "typing" || $("#view-train").classList.contains("hidden")) return;
  const t = session.tokens[session.pos];
  if (!session.started) session.started = performance.now();
  const want = curRun(t), ok = p.run === want;
  if (chordMode() && !ok && p.run === CHORDS.keys.backspace) return;   // nothing wrong was typed, so nothing to delete
  const firstTry = t.state === null && t.step === 0;
  const l = t.ch === " " ? "␣" : t.ch.toLowerCase();
  P().log.push({ t: Date.now(), letter: l, exp: want, got: p.run, ok, gap: Math.round(p.gap), held: Math.round(p.held), spread: Math.round(p.spread) });
  if (firstTry) {
    session.n++;
    const ls = (P().letters[l] = P().letters[l] || [0, 0]);
    ls[0]++;
  }
  if (!ok && t.state === null) { P().letters[l][1]++; session.missed[l] = (session.missed[l] || 0) + 1; }
  if (ok && t.step < t.steps.length - 1) {
    t.step++;                // a character with several presses, e.g. two thumb taps for ". "
    buzz(false);
  } else if (ok) {
    if (t.state === null) { t.state = "ok"; session.ok++; }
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
  P().sessions.push(r);
  if (r.passed && !P().passed.includes(session.level)) P().passed.push(session.level);
  save();
}
function afterResult() {
  if (session.result.passed && session.level < lastLevel()) startLevel(session.level + 1);
  else startTyping();
}
const unlocked = (lv) => lv === 0 || P().passed.includes(lv - 1) || P().passed.includes(lv);

// ------------------------------------------------------------------ rendering
function dots(run) {
  const m = runMask(run);
  return el("span", { class: "fingers", title: run }, FINGERS.map((f) => el("i", { class: m & FBIT[f] ? "on" : "" })),
    chordMode() || m & FBIT.T ? el("i", { class: "thumb" + (m & FBIT.T ? " on" : "") }) : null);
}
function groupLine(run, letter) {
  return el("span", { class: "group" }, run + "  ", ...[...RUN_LETTERS[run]].flatMap((c, i) => [i ? " " : "", c === letter ? el("b", {}, c) : c]));
}
const shown = (ch) => (ch === " " ? "␣" : ch);
// what to show for a missed character: its letter group, or the character and which of its presses is next
function hintLabel(t) {
  if (!chordMode()) return groupLine(curRun(t), t.ch.toLowerCase());
  return el("span", { class: "group" }, el("b", {}, shown(t.ch)), t.steps.length > 1 ? el("small", {}, ` ${t.step + 1}/${t.steps.length}`) : null);
}
function levelName(lv) { return extra(lv) || LEVELS[lv].split("").join(" "); }
function setMode(mode) {
  S().mode = mode;
  session = null;
  screen = "intro";
  rec.down.clear();
  save();
  buildPads();
  renderTrain();
}
// the presses introduced by a level: [label, press or presses]
function newPresses(lv) {
  const kind = extra(lv);
  if (!chordMode()) return kind ? [] : [...LEVELS[lv]].map((c) => [c, LETTER_RUN[c]]);
  const K = CHORDS.keys;
  if (!kind) return [...LEVELS[lv]].map((c) => [c, CHORDS.letters[c]]);
  if (kind === "Marks") return [["space", K.space], [",", K.comma], ["123", K.number], ["'", CHORDS.symbols["'"], "after 123"], ["Aa", K.number, "123 twice"], [".", K.space, "2 taps"], ["!", K.space, "3 taps"], ["?", K.space, "4 taps"]];
  if (kind === "Numbers") return [["123", K.number], ...Object.entries(CHORDS.digits).sort((a, b) => (a[0] === "0") - (b[0] === "0"))];
  if (kind === "Symbols") return Object.entries(CHORDS.symbols).filter(([c]) => c !== "'");
  return [["⏎", K.enter, "new line"], ["⌫", K.backspace, "delete"]];
}
const cards = (list, wide) => el("div", { class: "cards" + (wide ? " wide" : "") }, list.map(([c, run, note]) =>
  el("div", { class: "card" }, el("b", {}, c), dots(run), note ? el("small", {}, note) : null)));

// ------------------------------------------------------------------ reference sheet
function renderSheet() {
  const v = $("#view-sheet");
  v.innerHTML = "";
  const part = (title, note, list, wide) => v.append(el("section", {}, el("h2", {}, title, note ? el("span", { class: "muted" }, "  " + note) : null), cards(list, wide)));
  v.append(el("p", { class: "muted" }, (chordMode() ? "26 chords. " : "7 presses. ") + "Dots from top to bottom: index, middle, ring, pinky; the bar is the thumb. Press the filled ones together."));
  const zeroLast = (a, b) => (a[0] === "0") - (b[0] === "0");
  if (chordMode()) {
    const K = CHORDS.keys, sym = CHORDS.symbols;
    part("Letters", "", Object.entries(CHORDS.letters).sort());
    part("Space and marks", "", [["␣", K.space, "1 tap"], [".", K.space, "2 taps"], ["!", K.space, "3 taps"], ["?", K.space, "4 taps"], [",", K.comma], ["'", sym["'"], "after 123"]]);
    part("Keys", "", [["⏎", K.enter, "new line"], ["⌫", K.backspace, "delete"], ["123", K.number, "numbers"], ["Aa", K.number, "twice: capital"]]);
    part("Numbers", "after 123; a space ends it", Object.entries(CHORDS.digits).sort(zeroLast));
    part("Symbols", "after 123", Object.entries(sym).filter(([c]) => c !== "'"));
  } else {
    part("Letters", "", Object.entries(RUN_LETTERS).map(([r, l]) => [[...l].join(" "), r]), true);
    part("Space and marks", "not in the trainer yet", [["␣", "T", "1 tap"], [".", "T", "2 taps"], ["!", "T", "3 taps"], ["?", "T", "4 taps"]]);
    part("Keys", "not in the trainer yet", [["⌫", "I+M+R+P", "delete"], ["↻", "I+M+R", "next word"], ["⏎", "M+R+P", "new line"]]);
    part("Numbers", "hold the thumb; not in the trainer yet", Object.entries(LAYOUT.digits).map(([r, d]) => [d, "T+" + r]).sort(zeroLast));
  }
  v.append(el("button", { class: "noprint", onclick: () => window.print() }, "Print"));
}

const INTRO_TEXT = {
  groups: { Sentences: "All letters. Spaces and punctuation are skipped for you." },
  chords: {
    Marks: "Sentence marks are thumb taps and include the space. The next word gets its capital by itself; for other capitals, press 123 twice before the letter. After an apostrophe you are back at letters.",
    Numbers: "Press 123, then the digits. A space ends number mode; before a letter (as in 3pm), press 123 again.",
    Symbols: "Press 123 first, as for digits.",
    Sentences: "Everything together, now with new lines. Deleting isn't practised here.",
  },
};

let lastShift = 0;
function renderTrain() {
  const v = $("#view-train");
  v.innerHTML = "";
  queueMicrotask(layoutPads);
  const bar = el("div", { class: "levels" });
  for (let lv = 0; lv <= lastLevel(); lv++) {
    const b = el("button", { class: (P().passed.includes(lv) ? "passed " : "") + (lv === P().level ? "current" : ""), title: levelName(lv), onclick: () => startLevel(lv) },
      extra(lv) || String(lv + 1));
    if (!unlocked(lv)) b.disabled = true;
    bar.append(b);
  }
  if (screen !== "typing" || !session || session.done) {
    v.append(el("div", { class: "modes" }, [["groups", "7 presses"], ["chords", "26 chords"]].map(([m, name]) =>
      el("button", { class: S().mode === m ? "current" : "", onclick: () => setMode(m) }, name))), bar);
  }

  if (screen === "intro" || !session) {
    const lv = P().level;
    const box = el("div", { class: "intro" });
    const fresh = el("div", { class: "new" }, newPresses(lv).map(([c, run, note]) => el("div", {}, el("b", {}, c), dots(run), el("span", { class: "muted" }, run + (note ? ", " + note : "")))));
    if (extra(lv)) {
      box.append(el("div", {}, el("b", {}, extra(lv))), el("p", { class: "muted" }, INTRO_TEXT[S().mode][extra(lv)]), cards(newPresses(lv)));
    } else {
      box.append(el("div", {}, el("b", {}, `Level ${lv + 1}`), lv ? ` · ${known(lv - 1).length} letters known, ${LEVELS[lv].length} new` : " · your first letters"));
      box.append(fresh);
      box.append(el("p", { class: "muted" }, "Remember these presses. While you type, a press is shown only after a mistake."));
    }
    box.append(el("button", { class: "primary", onclick: startTyping }, "Start"));
    v.append(box);
    return;
  }

  const s = session;
  if (s.help && !usePads()) {
    const help = el("div", { class: "help" });
    help.append(dots(curRun(s.help)), hintLabel(s.help));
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
    const r = s.result, next = r.passed && s.level < lastLevel();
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
  const ss = P().sessions;
  v.append(el("p", { class: "muted" }, chordMode() ? "26 chords" : "7 presses"));
  if (!ss.length) { v.append(el("p", { class: "muted" }, "No sessions yet.")); return; }
  const last = ss.slice(-10);
  const avg = (k) => last.reduce((a, s) => a + s[k], 0) / last.length;
  v.append(el("div", { class: "kpis" },
    el("div", { class: "kpi" }, el("b", {}, ss.length), "sessions"),
    el("div", { class: "kpi" }, el("b", {}, Math.round(ss.reduce((a, s) => a + s.seconds, 0) / 60)), "minutes"),
    el("div", { class: "kpi" }, el("b", {}, avg("wpm").toFixed(1)), "wpm (last 10)"),
    el("div", { class: "kpi" }, el("b", {}, pct(avg("acc"))), "accuracy (last 10)"),
    el("div", { class: "kpi" }, el("b", {}, P().passed.length), "levels passed")));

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

  const letters = Object.entries(P().letters).filter(([, s]) => s[0] >= 3).map(([l, s]) => [l, 1 - s[1] / s[0]]).sort((a, b) => a[1] - b[1]);
  if (letters.length) {
    v.append(el("h2", {}, chordMode() ? "Characters, weakest first" : "Letters, weakest first"));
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
    row("Progress", confirmBtn("Reset levels", () => { P().passed = []; P().level = 0; session = null; screen = "intro"; save(); })),
    row("Statistics", confirmBtn("Clear statistics", () => { Object.assign(P(), { sessions: [], letters: {}, log: [] }); save(); })),
    el("p", { class: "muted" }, "Keyboard: right hand J K L ; (index, middle, ring, pinky), left hand F D S A; the space bar is the thumb in the 26-chord mode. Press keys together for a pair; a press counts when all keys are up. Touch: the pads sit at the bottom of the screen, index at the top; the thumb pad is on the opposite edge. Resetting applies to the mode you are training."));
}

function show(view) {
  document.querySelectorAll(".view").forEach((x) => x.classList.add("hidden"));
  $("#view-" + view).classList.remove("hidden");
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  if (view === "train") renderTrain(); else layoutPads();
  if (view === "sheet") renderSheet();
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
  CHORDS = await getJSON("chords.json");
  const st = await getJSON("sentences.json");
  SENTENCES = st.sentences.filter((s) => s.length <= 60);
  MARK_SENTENCES = [...st.marks, ...SENTENCES.filter((s) => /[,']/.test(s))].filter((s) => s.length <= 45);
  buildPads();
  show("train");
}
init().catch((e) => {
  $("#view-train").innerHTML = "";
  $("#view-train").append(el("p", {}, "The trainer could not load: " + e.message), el("button", { onclick: () => location.reload() }, "Reload"));
});
