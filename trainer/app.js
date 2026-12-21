// Stochord trainer. Everything letter-related comes from layout.json.
"use strict";

// ---------------------------------------------------------------- constants
const RUNS = ["I", "M", "R", "P", "I+M", "M+R", "R+P", "I+M+R", "M+R+P", "I+M+R+P"];
const FBIT = { I: 1, M: 2, R: 4, P: 8 };
const FINGERS = ["I", "M", "R", "P"];
const runMask = (r) => r.split("+").reduce((m, f) => m | FBIT[f], 0);
const MASK_RUN = {};
RUNS.forEach((r) => { MASK_RUN[runMask(r)] = r; });
const popcount = (m) => ((m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1));
const LETTER_ORDER = ["eta", "oin", "srh", "ldc", "umf", "gypw", "bvk", "jxqz"];
const MARK_TAPS = { " ": 1, ". ": 2, "! ": 3, "? ": 4 };
const TAP_MARK = { 1: " ", 2: ". ", 3: "! ", 4: "? " };
const STORE_KEY = "stochord-trainer-v1";
// Letters only for now: no thumb (spaces are skipped, punctuation is shown but
// not typed, no digits). Set to true to bring back the thumb lessons.
const THUMB = false;
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null) e.setAttribute(k, v);
  }
  for (const c of kids.flat()) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
};
const pct = (x) => (x == null || isNaN(x) ? "–" : (100 * x).toFixed(1) + "%");
const rnd = (n) => Math.floor(Math.random() * n);
const pick = (a) => a[rnd(a.length)];
function weightedPick(items, w) {
  let t = 0;
  for (const x of w) t += x;
  let r = Math.random() * t;
  for (let i = 0; i < items.length; i++) { r -= w[i]; if (r <= 0) return items[i]; }
  return items[items.length - 1];
}

// ---------------------------------------------------------------- state
let LAYOUT, LETTER_RUN, RUN_LETTERS, DIGIT_RUN, RUN_DIGIT, WORDS, COUNTS, SENT;
let wordDecoder = null, netDecoder = null, netHybrid = null;

const DEFAULT_SETTINGS = {
  hand: "right", flip: false, padW: 130, padH: 76, padGap: 6, padPos: 100,
  thumbSize: 150, thumbPos: 100,
  input: matchMedia("(pointer: coarse)").matches ? "touch" : "keyboard",
  fingerPicture: "new3", lightPads: false, stopOnError: true, decoder: "auto",
};
let store = loadStore();

function loadStore() {
  let s = {};
  try { s = JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch (e) { s = {}; }
  return {
    settings: { ...DEFAULT_SETTINGS, ...(s.settings || {}) },
    passed: s.passed || [], bests: s.bests || {}, sessions: s.sessions || [],
    letters: s.letters || {}, presses: s.presses || {}, confusion: s.confusion || {},
    log: s.log || [],
  };
}
function save() {
  if (store.log.length > 20000) store.log = store.log.slice(-20000);
  try { localStorage.setItem(STORE_KEY, JSON.stringify(store)); } catch (e) { /* quota */ }
}
const S = () => store.settings;

// ---------------------------------------------------------------- press recogniser
// Fingers: a chord is the union of fingers pressed until all are lifted.
// Thumb: a tap only if no finger was down while it was; thumb held + run = digit.
class Recogniser {
  constructor(emit) {
    this.emit = emit; this.down = new Map(); this.chord = 0; this.first = 0; this.lastLand = 0;
    this.thumb = 0; this.thumbUsed = false; this.taps = 0; this.lastEnd = performance.now(); this.lastWasTap = false;
  }
  fingerDown(f) {
    const t = performance.now();
    if (this.down.size === 0) { this.chord = 0; this.first = t; }
    this.down.set(f, (this.down.get(f) || 0) + 1);
    this.chord |= FBIT[f]; this.lastLand = t;
    if (this.thumb) this.thumbUsed = true;
    padState();
  }
  fingerUp(f) {
    if (!this.down.has(f)) return;
    const c = this.down.get(f) - 1;
    if (c > 0) { this.down.set(f, c); return; }
    this.down.delete(f);
    padState();
    if (this.down.size) return;
    const t = performance.now();
    const run = MASK_RUN[this.chord] || null;
    const info = { run, mask: this.chord, held: t - this.first, spread: this.lastLand - this.first, gap: this.first - this.lastEnd };
    this.lastEnd = t; this.lastWasTap = false; this.taps = 0;
    if (this.thumb) {
      this.thumbUsed = true;
      return this.emit(run ? { type: "digit", d: RUN_DIGIT[run], ...info } : { type: "invalid", ...info });
    }
    if (!run) return this.emit({ type: "invalid", ...info });
    const ed = LAYOUT.editing[run];
    if (ed) return this.emit({ type: ed, ...info });
    this.emit({ type: "letter", ...info });
  }
  thumbDown() {
    if (this.thumb++) return;
    this.thumbStart = performance.now();
    this.thumbUsed = this.down.size > 0;
    padState();
  }
  thumbUp() {
    if (!this.thumb) return;
    if (--this.thumb) return;
    padState();
    if (this.thumbUsed) return;            // digits or overlap: no space
    const t = performance.now();
    this.taps = this.lastWasTap ? Math.min(this.taps + 1, 4) : 1;
    this.lastWasTap = true;
    const info = { held: t - this.thumbStart, gap: this.thumbStart - this.lastEnd, spread: 0, mask: 0, run: "T" };
    this.lastEnd = t;
    this.emit({ type: "thumb", taps: this.taps, replace: this.taps > 1, ...info });
  }
  reset() { this.down.clear(); this.thumb = 0; this.lastWasTap = false; this.taps = 0; padState(); }
}
const rec = new Recogniser((ev) => onPress(ev));

// keyboard + controller input
const KEYMAP = {
  right: { KeyJ: "I", KeyK: "M", KeyL: "R", Semicolon: "P" },
  left: { KeyF: "I", KeyD: "M", KeyS: "R", KeyA: "P" },
  controller: { F13: "I", F14: "M", F15: "R", F16: "P" },
};
function keyFinger(e) {
  if (S().input === "controller") return KEYMAP.controller[e.code] || null;
  return KEYMAP[S().hand][e.code] || KEYMAP.controller[e.code] || null;
}
function isThumbKey(e) { return THUMB && (e.code === "Space" || e.code === "F17"); }
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
  const f = keyFinger(e);
  if (f || isThumbKey(e)) e.preventDefault();
  if (e.repeat) return;
  if (f) rec.fingerDown(f); else if (isThumbKey(e)) rec.thumbDown();
  else if (e.code === "Enter" && exercise && exercise.done) nextExercise();
});
document.addEventListener("keyup", (e) => {
  const f = keyFinger(e);
  if (f) { e.preventDefault(); rec.fingerUp(f); } else if (isThumbKey(e)) { e.preventDefault(); rec.thumbUp(); }
});
window.addEventListener("blur", () => rec.reset());

// touch pads
function buildPads() {
  const box = $("#finger-pads");
  box.innerHTML = "";
  FINGERS.forEach((f) => {
    const p = el("div", { class: "pad", "data-f": f }, f);
    const active = new Set();
    p.addEventListener("pointerdown", (e) => { e.preventDefault(); p.setPointerCapture(e.pointerId); active.add(e.pointerId); rec.fingerDown(f); });
    const up = (e) => { if (active.delete(e.pointerId)) rec.fingerUp(f); };
    p.addEventListener("pointerup", up); p.addEventListener("pointercancel", up);
    box.append(p);
  });
  const tp = $("#thumb-pad");
  const act = new Set();
  tp.onpointerdown = (e) => { e.preventDefault(); tp.setPointerCapture(e.pointerId); act.add(e.pointerId); rec.thumbDown(); };
  tp.onpointerup = tp.onpointercancel = (e) => { if (act.delete(e.pointerId)) rec.thumbUp(); };
  layoutPads();
}
function layoutPads() {
  const s = S(), touch = s.input === "touch";
  $("#pads").classList.toggle("hidden", !touch);
  document.body.classList.toggle("touch", touch);
  if (!touch) return;
  const W = innerWidth, H = innerHeight;
  const w = Math.min(s.padW, W * 0.45), h = Math.min(s.padH, (H - 3 * s.padGap) / 4);
  const total = 4 * h + 3 * s.padGap;
  const top = Math.max(0, Math.min(H - total, (H - total) * s.padPos / 100));
  // keep the text clear of the pads: reserve the screen below the pads' top edge
  document.body.style.setProperty("--pads-space", Math.max(0, H - top + 12) + "px");
  let left = s.hand === "right";            // right hand: fingers on the left edge
  if (s.flip) left = !left;
  [...$("#finger-pads").children].forEach((p, i) => {
    Object.assign(p.style, { width: w + "px", height: h + "px", top: top + i * (h + s.padGap) + "px",
      left: left ? "0px" : "", right: left ? "" : "0px" });
  });
  $("#thumb-pad").classList.toggle("hidden", !THUMB);
  const tp = $("#thumb-pad"), ts = Math.min(s.thumbSize, W * 0.45, H * 0.6);
  Object.assign(tp.style, { width: ts + "px", height: ts + "px",
    top: Math.max(0, Math.min(H - ts, (H - ts) * s.thumbPos / 100)) + "px",
    left: left ? "" : "8px", right: left ? "8px" : "" });
}
window.addEventListener("resize", layoutPads);
function padState() {
  document.querySelectorAll("#finger-pads .pad").forEach((p) => p.classList.toggle("on", rec.down.has(p.dataset.f)));
  $("#thumb-pad").classList.toggle("on", rec.thumb > 0);
}
function buzz(err) { if (navigator.vibrate) navigator.vibrate(err ? [35, 40, 35] : 8); }

// ---------------------------------------------------------------- target text
function tokenize(text, opts = {}) {
  const toks = [];
  for (let i = 0; i < text.length; i++) {
    const c = text[i], lc = c.toLowerCase();
    if (LETTER_RUN[lc]) { toks.push({ kind: "letter", ch: c, run: LETTER_RUN[lc] }); continue; }
    if (!THUMB) { toks.push(c === " " ? { kind: "gap", ch: " " } : { kind: "free", ch: c }); continue; }
    else if (/\d/.test(c)) toks.push({ kind: "digit", ch: c, run: DIGIT_RUN[c] });
    else if (".!?".includes(c)) {
      const sp = text[i + 1] === " ";
      toks.push({ kind: "mark", ch: c + (sp ? " " : ""), taps: MARK_TAPS[c + " "] });
      if (sp) i++;
    } else if (c === " ") toks.push(opts.noSpaces ? { kind: "gap", ch: " " } : { kind: "mark", ch: " ", taps: 1 });
    else toks.push({ kind: "free", ch: c });          // commas, apostrophes: the network adds them
  }
  return toks;
}
const skippable = (t) => t.kind === "free" || t.kind === "gap";

// ---------------------------------------------------------------- exercise engine
let exercise = null;

class Exercise {
  constructor(def) {
    this.def = def;
    this.tokens = def.tokens || tokenize(def.text, def);
    this.pos = 0; this.started = 0; this.done = false;
    this.n = 0; this.firstOk = 0; this.slips = 0; this.thumbN = 0; this.thumbOk = 0; this.fixN = 0; this.fixOk = 0;
    this.missed = {}; this.errAt = new Set(); this.attempted = new Set(); this.partialTaps = 0;
    this.pressed = this.tokens.map(() => null); // run actually pressed at each token
    this.decoded = [];                           // per word: {target, cands, idx, presses_ok}
    this.lastWordIdx = -1;
    this.decoded = [];
    this.timer = def.seconds ? setTimeout(() => this.finish(), def.seconds * 1000) : null;
    this.skip();
  }
  get tok() { return this.tokens[this.pos]; }
  skip() { while (this.pos < this.tokens.length && skippable(this.tokens[this.pos])) this.pos++; if (this.pos >= this.tokens.length && !this.def.free) this.finish(); }
  record(ok, tok, ev, kind) {
    const first = !this.attempted.has(this.pos);
    this.attempted.add(this.pos);
    if (first) { this.n++; if (ok) this.firstOk++; }
    if (!ok) this.errAt.add(this.pos);
    const exp = tok.kind === "mark" ? "T" + tok.taps : tok.kind === "next" ? "I+M+R" : tok.run;
    const got = ev.type === "thumb" ? "T" + ev.taps : ev.type === "next" ? "I+M+R" : (ev.run || "invalid:" + ev.mask);
    store.log.push({ t: Date.now(), exp, got, ok, gap: Math.round(ev.gap || 0), held: Math.round(ev.held || 0), spread: Math.round(ev.spread || 0), kind: kind || null, lesson: this.def.id || null });
    if (first) {
      const c = (store.confusion[exp] = store.confusion[exp] || {});
      c[got] = (c[got] || 0) + 1;
      const ps = (store.presses[exp] = store.presses[exp] || [0, 0]); ps[0]++; if (!ok) ps[1]++;
      if (tok.kind === "letter") {
        const l = tok.ch.toLowerCase(), ls = (store.letters[l] = store.letters[l] || [0, 0]);
        ls[0]++; if (!ok) { ls[1]++; this.missed[l] = (this.missed[l] || 0) + 1; }
      }
    }
    if (kind === "split" || kind === "merge" || kind === "extra finger") this.slips++;
  }
  handle(ev) {
    if (this.done) { if (ev.type === "enter") nextExercise(); return; }
    if (!this.started) this.started = performance.now();
    if (ev.type === "backspace") return this.backspace();
    const tok = this.tok;
    if (!tok) { if (this.def.free) this.freePress(ev); return; }
    if (this.def.free) return this.freePress(ev);

    if (ev.type === "next" && tok.kind !== "next") { this.cycleCandidate(); return; }
    if (ev.type === "enter") return;

    // thumb taps that replace the mark just graded (overshoot: one tap too many)
    if (ev.type === "thumb" && ev.replace && this.lastMarkPos === this.pos - 1 && this.tokens[this.lastMarkPos]) {
      const mt = this.tokens[this.lastMarkPos];
      if (ev.taps > mt.taps) { this.errAt.add(this.lastMarkPos); this.thumbOk -= this.lastMarkOk ? 1 : 0; this.lastMarkOk = false; showError("one thumb tap too many"); buzz(true); render(); }
      return;
    }

    if (tok.kind === "mark") {
      if (ev.type === "thumb") {
        if (ev.taps < tok.taps) { this.partialTaps = ev.taps; render(); return; }
        const ok = ev.taps === tok.taps;
        this.gradeMark(tok, ev, ok);
        return;
      }
      // a finger press while a mark was expected
      if (this.partialTaps) { this.gradeMark(tok, { ...ev, type: "thumb", taps: this.partialTaps }, false); if (!S().stopOnError) return this.handle(ev); return; }
      this.wrong(tok, ev, "expected a thumb tap");
      return;
    }
    if (tok.kind === "next") {
      const ok = ev.type === "next";
      if (ok) this.cycleCandidate();
      this.record(ok, tok, ev, ok ? null : "wrong press");
      if (ok) { tok.left--; if (tok.left <= 0) { this.fixN++; if (!this.errAt.has(this.pos)) this.fixOk++; this.advance(); } else render(); }
      else this.afterWrong(tok, "expected next candidate (I+M+R)");
      return;
    }
    if (tok.kind === "letter" || tok.kind === "press") {
      const ok = ev.type === "letter" && ev.run === tok.run;
      if (ok) { this.pressed[this.pos] = ev.run; this.record(true, tok, ev); buzz(false); this.advance(); }
      else this.wrong(tok, ev);
      return;
    }
    if (tok.kind === "digit") {
      const ok = ev.type === "digit" && ev.d === tok.ch;
      if (ok) { this.pressed[this.pos] = tok.ch; this.record(true, tok, ev); buzz(false); this.advance(); }
      else this.wrong(tok, ev, ev.type === "letter" ? "hold the thumb for digits" : null);
    }
  }
  gradeMark(tok, ev, ok) {
    this.thumbN++; if (ok) this.thumbOk++;
    this.record(ok, tok, ev, ok ? null : "wrong mark");
    this.partialTaps = 0;
    if (!ok) { buzz(true); showError(`expected ${tok.taps} thumb tap${tok.taps > 1 ? "s" : ""}`); if (S().stopOnError) { render(); return; } }
    else buzz(false);
    this.lastMarkPos = this.pos; this.lastMarkOk = ok;
    this.advance();
  }
  wrong(tok, ev, msg) {
    const kind = classify(tok, ev, this.tokens[this.pos + 1]);
    this.record(false, tok, ev, kind);
    if (ev.type === "letter" || ev.type === "digit") this.pressed[this.pos] = ev.type === "digit" ? ev.d : ev.run;
    this.afterWrong(tok, msg || kind);
  }
  afterWrong(tok, msg) {
    buzz(true); showError(msg);
    if (S().stopOnError) { render(); return; }
    this.advance();
  }
  advance() {
    const prev = this.pos;
    this.pos++;
    this.skip();
    const crossedGap = this.tokens.slice(prev + 1, this.pos).some((t) => t.kind === "gap");
    if (!this.def.noSpaces && (this.tok == null || this.tok.kind === "mark" || this.tok.kind === "next" || this.tokens[prev].kind === "mark" || crossedGap)) this.decodeWords();
    if (this.tokens[prev].kind !== "mark") showError("");
    render();
    if (this.pos >= this.tokens.length) this.finish();
  }
  backspace() {
    let p = this.pos - 1;
    while (p >= 0 && skippable(this.tokens[p])) p--;
    if (p < 0) return;
    this.pos = p; this.pressed[p] = null; this.partialTaps = 0;
    if (this.tokens[p].kind === "next") this.tokens[p].left = this.tokens[p].count;
    this.decodeWords(); render();
  }
  // words of the target (by token ranges) whose presses are finished
  wordRanges() {
    const out = []; let s = null;
    this.tokens.forEach((t, i) => {
      const inWord = t.kind === "letter" || t.kind === "digit" || t.kind === "free";
      if (inWord && s === null) s = i;
      if (!inWord && s !== null) { out.push([s, i]); s = null; }
    });
    if (s !== null) out.push([s, this.tokens.length]);
    return out;
  }
  decodeWords() {
    const ranges = this.wordRanges().filter(([s, e]) => e <= this.pos || (e === this.tokens.length && this.pos >= e));
    const words = [], marks = [], info = [];
    for (const [s, e] of ranges) {
      const runs = [];
      let target = "", allOk = true;
      for (let i = s; i < e; i++) {
        const t = this.tokens[i];
        if (t.kind === "letter") { runs.push(this.pressed[i] || t.run); target += t.ch.toLowerCase(); if (this.errAt.has(i)) allOk = false; }
        else if (t.kind === "digit") { runs.push(this.pressed[i] || t.ch); target += t.ch; }
      }
      const m = this.tokens[e];
      words.push(runs); marks.push(m && m.kind === "mark" ? m.ch : " ");
      info.push({ target, allOk, runs });
    }
    const letterWords = words.map((r) => r.filter((x) => !/^\d$/.test(x)));
    let cands;
    const dec = this.def.forceWordList ? wordDecoder : activeDecoder();
    try {
      cands = dec === wordDecoder ? letterWords.map((r) => (r.length ? wordDecoder.candidates(r) : [""])) : dec.decodeLine(words, marks);
    } catch (e) { console.error(e); cands = letterWords.map((r) => (r.length ? wordDecoder.candidates(r) : [""])); }
    const old = this.decoded;
    this.decoded = info.map((w, i) => {
      const digits = w.runs.filter((x) => /^\d$/.test(x)).join("");
      const c = cands[i].map((x) => (digits && !x ? digits : x));
      const prev = old[i];
      const idx = prev && prev.target === w.target && prev.cands.join() === c.join() ? prev.idx : 0;
      return { ...w, cands: c, idx };
    });
  }
  cycleCandidate() {
    const w = this.decoded[this.decoded.length - 1];
    if (!w) return;
    w.idx = (w.idx + 1) % Math.max(1, w.cands.length);
    render();
  }
  freePress(ev) {
    // free typing: everything pressed is appended and decoded live
    const f = (this.freeWords = this.freeWords || [[]]);
    const marks = (this.freeMarks = this.freeMarks || []);
    this.n++;
    store.log.push({ t: Date.now(), exp: null, got: ev.type === "thumb" ? "T" + ev.taps : ev.run, ok: null, gap: Math.round(ev.gap || 0), held: Math.round(ev.held || 0), spread: Math.round(ev.spread || 0), lesson: "free" });
    if (ev.type === "letter") f[f.length - 1].push(ev.run);
    else if (ev.type === "digit") f[f.length - 1].push(ev.d);
    else if (ev.type === "thumb") {
      if (ev.replace && marks.length) marks[marks.length - 1] = TAP_MARK[ev.taps];
      else if (f[f.length - 1].length) { marks.push(TAP_MARK[ev.taps]); f.push([]); }
    } else if (ev.type === "backspace") {
      if (f[f.length - 1].length) f[f.length - 1].pop();
      else if (f.length > 1) { f.pop(); marks.pop(); }
    } else if (ev.type === "next") { this.cycleCandidate(); return; }
    else if (ev.type === "enter") { this.freeWords = [[]]; this.freeMarks = []; this.decoded = []; render(); return; }
    const words = f.filter((w, i) => w.length || i < f.length - 1);
    const letterWords = words.map((r) => r.filter((x) => !/^\d$/.test(x)));
    const dec = activeDecoder();
    let cands;
    try { cands = dec === wordDecoder ? letterWords.map((r) => (r.length ? wordDecoder.candidates(r) : [""])) : dec.decodeLine(words, marks); }
    catch (e) { cands = letterWords.map((r) => (r.length ? wordDecoder.candidates(r) : [""])); }
    const old = this.decoded || [];
    this.decoded = words.map((runs, i) => {
      const digits = runs.filter((x) => /^\d$/.test(x)).join("");
      const c = cands[i].map((x) => x || digits);
      return { target: null, allOk: true, runs, cands: c, idx: old[i] && old[i].cands.join() === c.join() ? old[i].idx : 0 };
    });
    this.decoded.marks = marks;
    render();
  }
  finish() {
    if (this.done) return;
    this.done = true;
    clearTimeout(this.timer);
    if (!this.def.noSpaces) this.decodeWords();
    const minutes = Math.max(1e-6, ((performance.now() - (this.started || performance.now())) / 60000));
    const chars = this.tokens.slice(0, this.pos).filter((t) => t.kind !== "free").reduce((a, t) => a + t.ch.length, 0);
    const words = this.decoded.filter((w) => w.target);
    const wordOk = words.filter((w) => w.cands[w.idx] === w.target).length;
    const r = {
      date: new Date().toISOString(), lesson: this.def.id || this.def.kind, title: this.def.title, kind: this.def.kind,
      acc: this.n ? this.firstOk / this.n : 0, wpm: chars / 5 / minutes, ppm: this.n / minutes,
      wordAcc: words.length ? wordOk / words.length : null, slipRate: this.n ? this.slips / this.n : 0,
      thumbAcc: this.thumbN ? this.thumbOk / this.thumbN : null, fixAcc: this.fixN ? this.fixOk / this.fixN : null,
      seconds: Math.round(minutes * 60), presses: this.n,
      missed: Object.entries(this.missed).sort((a, b) => b[1] - a[1]).slice(0, 5),
    };
    r.passed = this.def.pass ? this.def.pass(r) : null;
    if (r.passed && this.def.id && !store.passed.includes(this.def.id)) store.passed.push(this.def.id);
    if (this.def.id && this.n) {
      const b = (store.bests[this.def.id] = store.bests[this.def.id] || { wpm: 0, acc: 0 });
      b.wpm = Math.max(b.wpm, r.wpm); b.acc = Math.max(b.acc, r.acc);
    }
    if (this.n) store.sessions.push(r);
    save();
    this.result = r;
    render();
  }
}

function classify(tok, ev, next) {
  if (ev.type === "invalid") return "not a finger run (skip)";
  if (ev.type === "thumb") return "thumb instead of a finger press";
  if (ev.type !== "letter" || !tok.run || !FBIT[tok.run[0]]) return "wrong press";
  const e = runMask(tok.run), g = ev.mask;
  if (popcount(e) === 2 && (g & e) === g && popcount(g) === 1) return "split";
  if (next && (next.kind === "letter" || next.kind === "press") && popcount(e) === 1 && g === (e | runMask(next.run)) && popcount(g) === 2) return "merge";
  if ((e & g) === e && popcount(g) > popcount(e)) return "extra finger";
  return "wrong group";
}

function activeDecoder() {
  const d = S().decoder;
  if (d === "wordlist" || !netDecoder) return wordDecoder;
  if (d === "network") return netDecoder;
  return netHybrid || netDecoder;                    // auto / hybrid
}

// ---------------------------------------------------------------- curriculum
function lettersUpTo(k) { return LETTER_ORDER.slice(0, k + 1).join(""); }
function wordsFrom(letters, n = 400, minLen = 2) {
  const set = new Set(letters);
  const out = [];
  for (const w of WORDS) {
    if ((w.length >= minLen || w === "a" || w === "i") && [...w].every((c) => set.has(c))) out.push(w);
    if (out.length >= n) break;
  }
  return out;
}
function errRate(l) { const s = store.letters[l]; return s && s[0] >= 3 ? s[1] / s[0] : 0.1; }
function wordWeight(w) { let m = 0; for (const c of w) m = Math.max(m, errRate(c)); return 1 + 6 * m; }

function pressDrill(runs, n = 30) { const tokens = []; for (let i = 0; i < n; i++) tokens.push({ kind: "press", ch: "", run: pick(runs) }); return tokens; }
function letterDrill(newL, known, n = 30) {
  const pool = [...new Set(known + newL)];
  const w = pool.map((c) => (newL.includes(c) ? 3 : 1) * (1 + 6 * errRate(c)));
  const parts = [];
  let left = n;
  while (left > 0) { const k = Math.min(left, 3 + rnd(3)); let s = ""; for (let i = 0; i < k; i++) s += weightedPick(pool, w); parts.push(s); left -= k; }
  return parts.join(" ");
}
function wordDrill(pool, n = 12) {
  const w = pool.map(wordWeight);
  const out = [];
  for (let i = 0; i < n; i++) out.push(weightedPick(pool, w));
  return out.join(" ");
}
function sentences(list, n) { const out = []; for (let i = 0; i < n; i++) out.push(pick(list)); return out.join(" "); }
function collisionPairs(limit = 2000) {
  const pairs = [];
  for (const [code, ws] of wordDecoder.byCode) {
    if (ws.length < 2) continue;
    const top = WORDS.indexOf(ws[0]);
    if (top > limit) continue;
    for (let k = 1; k < Math.min(ws.length, 3); k++) if (WORDS.indexOf(ws[k]) < limit * 3) pairs.push([ws[0], ws[k], k]);
  }
  return pairs;
}
function collisionDrill(n = 8) {
  const pairs = collisionPairs();
  const tokens = [];
  for (let i = 0; i < n; i++) {
    const [, w, k] = pick(pairs);
    for (const c of w) tokens.push({ kind: "letter", ch: c, run: LETTER_RUN[c] });
    tokens.push({ kind: "next", ch: "↻".repeat(k), count: k, left: k });
    if (i < n - 1) tokens.push(THUMB ? { kind: "mark", ch: " ", taps: 1 } : { kind: "gap", ch: " " });
  }
  return tokens;
}
function digitDrill(n = 8) {
  const parts = [];
  for (let i = 0; i < n; i++) {
    const t = rnd(4);
    parts.push(t === 0 ? String(rnd(10)) : t === 1 ? String(10 + rnd(90)) : t === 2 ? String(1900 + rnd(130)) : `${1 + rnd(12)} ${rnd(60).toString().padStart(2, "0")}`);
  }
  return parts.join(" ");
}

const pass = (acc, speed) => (r) => r.acc >= acc && (!speed || (speed.wpm ? r.wpm >= speed.wpm : r.ppm >= speed.ppm));

function curriculum() {
  const top = WORDS.filter((w) => w.length >= 2 || w === "a" || w === "i").slice(0, 200);
  const st = [];
  st.push({ title: "1. Presses", info: "The 4 singles, then the 3 pairs. Cued by finger dots only.", lessons: [
    { id: "p-single", title: "Singles", make: () => ({ tokens: pressDrill(["I", "M", "R", "P"]), dots: true }), pass: pass(0.95, { ppm: 60 }), goal: "95% at 60 presses/min" },
    { id: "p-pairs", title: "Pairs", make: () => ({ tokens: pressDrill(["I+M", "M+R", "R+P"]), dots: true }), pass: pass(0.95, { ppm: 60 }), goal: "95% at 60 presses/min" },
    { id: "p-all", title: "All seven", make: () => ({ tokens: pressDrill(RUNS.slice(0, 7), 40), dots: true }), pass: pass(0.95, { ppm: 60 }), goal: "95% at 60 presses/min" },
  ] });
  st.push({ title: "2. Letters", info: "Three letters per lesson, most frequent first. A letter's card shows its whole group.", lessons:
    LETTER_ORDER.map((g, k) => ({
      id: "l-" + g, title: g.split("").join(" "), newLetters: g,
      make: () => {
        const known = lettersUpTo(k);
        const ws = wordsFrom(known, 200);
        const text = letterDrill(g, lettersUpTo(k - 1) || "", 24) + (ws.length >= 5 ? " " + wordDrill(ws, 6) : "");
        return { text, noSpaces: true };
      },
      pass: pass(0.95), goal: "95%",
    })) });
  st.push({ title: "3. Words", info: "Fluent press sequences for the 200 most common words. The decoded word is shown" + (THUMB ? "." : "; spaces are skipped for you."), lessons:
    [0, 1, 2, 3].map((q) => ({ id: "w-" + q, title: `Words ${q * 50 + 1}–${q * 50 + 50}`,
      make: () => ({ text: wordDrill(top.slice(q * 50, q * 50 + 50), 14) }), pass: pass(0.95, { wpm: 15 }), goal: "95%, 15 wpm" })) });
  if (THUMB) st.push({ title: "4. Thumb", info: "Space between words; 2 / 3 / 4 taps for . ! ?", lessons: [
    { id: "t-space", title: "Spaces", make: () => ({ text: wordDrill(top.slice(0, 100), 14) }), pass: (r) => r.thumbAcc >= 0.95, goal: "95% on thumb marks" },
    { id: "t-marks", title: "Sentence ends", make: () => ({ text: sentences(SENT.marks.filter((s) => s.length < 40).concat(SENT.sentences.filter((s) => s.length < 35)), 4) }), pass: (r) => r.thumbAcc >= 0.95, goal: "95% on thumb marks" },
  ] });
  st.push({ title: "5. Corrections", info: "Word pairs that share presses: type the word, then I+M+R (next candidate) until it is right.", lessons: [
    { id: "c-next", title: "Next candidate", make: () => ({ tokens: collisionDrill(8), forceWordList: true }), pass: (r) => r.acc >= 0.9 && (r.fixAcc == null || r.fixAcc >= 0.95), goal: "fix each mis-guess with the right number of presses" },
  ] });
  st.push({ title: "6. Sentences", info: THUMB ? "Whole sentences. The network adds commas and capitals." : "Whole sentences, letters only: spaces and punctuation are skipped for you.", lessons:
    [0, 1, 2].map((q) => ({ id: "s-" + q, title: ["Short", "Medium", "Long"][q],
      make: () => ({ text: sentences(SENT.sentences.filter((s) => (q === 0 ? s.length < 30 : q === 1 ? s.length < 50 : s.length >= 40)), 3) }),
      pass: pass(0.95, { wpm: 20 }), goal: "95%, 20 wpm" })) });
  if (THUMB) st.push({ title: "7. Digits", info: "Hold the thumb and press a run: I=1 M=2 R=3 P=4 I+M=5 M+R=6 R+P=7 I+M+R=8 M+R+P=9 squeeze=0.", lessons: [
    { id: "d-drill", title: "Numbers", make: () => ({ text: digitDrill(8) }), pass: pass(0.95), goal: "95%" },
    { id: "d-sent", title: "In sentences", make: () => ({ text: sentences(SENT.digits, 3) }), pass: pass(0.95), goal: "95%" },
  ] });
  if (THUMB) st.push({ title: "8. Free typing", info: "Your own text, decoded live. Timed tests and weak-press review are under Practice.", lessons: [
    { id: "f-free", title: "Free text", make: () => ({ tokens: [], free: true }), goal: "no target" },
  ] });
  st.forEach((x, i) => { x.title = `${i + 1}. ${x.title.replace(/^\d+\. /, "")}`; });
  return st;
}
let STAGES = [];
function allLessons() { return STAGES.flatMap((s) => s.lessons); }
function unlocked(lesson) {
  const all = allLessons(), i = all.indexOf(lesson);
  return i <= 0 || store.passed.includes(all[i - 1].id) || store.passed.includes(lesson.id);
}

// ---------------------------------------------------------------- views
let current = null;   // {lesson} or practice def
function show(view) {
  document.querySelectorAll(".view").forEach((v) => v.classList.add("hidden"));
  $("#view-" + view).classList.remove("hidden");
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  if (view !== "exercise" && exercise) { clearTimeout(exercise.timer); exercise = null; }
  if (view === "lessons") renderLessons();
  if (view === "practice") renderPractice();
  if (view === "stats") renderStats();
  if (view === "settings") renderSettings();
}
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));
$("#ex-back").addEventListener("click", () => show(current && current.practice ? "practice" : "lessons"));

function renderLessons() {
  const v = $("#view-lessons");
  v.innerHTML = "";
  v.append(el("p", { class: "muted" }, `Layout “${LAYOUT.name}”. Each lesson unlocks the next at its goal; passed lessons stay open for review.`));
  v.append(chordChart());
  for (const s of STAGES) {
    const box = el("div", { class: "stage" }, el("h3", {}, s.title), el("div", { class: "muted" }, s.info));
    const row = el("div", { class: "lessons" });
    for (const l of s.lessons) {
      const b = store.bests[l.id];
      const btn = el("button", { class: "lesson" + (store.passed.includes(l.id) ? " passed" : ""), title: l.goal, onclick: () => startLesson(l) },
        l.title, b ? el("span", { class: "best" }, `${Math.round(b.wpm)} wpm · ${pct(b.acc)}`) : "");
      if (!unlocked(l)) btn.disabled = true;
      row.append(btn);
    }
    box.append(row);
    v.append(box);
  }
}
function chordChart() {
  const t = el("table", { class: "grid" });
  t.append(el("tr", {}, RUNS.slice(0, 7).map((r) => el("th", {}, fingerDots(r, true), " ", r))));
  t.append(el("tr", {}, RUNS.slice(0, 7).map((r) => el("td", { style: "text-align:center;font-family:ui-monospace,monospace" }, RUN_LETTERS[r]))));
  return el("div", { style: "overflow-x:auto;margin-bottom:12px" }, t);
}
function fingerDots(run, small) {
  const m = run && FBIT[run[0]] ? runMask(run) : 0;
  return el("span", { class: "fingers" + (small ? " small" : "") }, FINGERS.map((f) => el("i", { class: m & FBIT[f] ? "on" : "" })));
}

function renderPractice() {
  const v = $("#view-practice");
  v.innerHTML = "";
  const known = store.passed.filter((id) => id.startsWith("l-")).map((id) => id.slice(2)).join("") || LETTER_ORDER[0];
  const items = [
    { kind: "weak", title: "Weak presses", info: "Words rich in your most-missed letters.", make: () => ({ text: wordDrill(wordsFrom(known.length >= 9 ? "abcdefghijklmnopqrstuvwxyz" : known, 1500), 14) }) },
    { kind: "timed1", title: "Timed test · 1 min", info: "Sentences for one minute.", make: () => ({ text: sentences(SENT.sentences, 12), seconds: 60 }) },
    { kind: "timed3", title: "Timed test · 3 min", info: "Sentences for three minutes.", make: () => ({ text: sentences(SENT.sentences, 30), seconds: 180 }) },
    { kind: "collide", title: "Collision drill", info: "Word pairs that share presses.", make: () => ({ tokens: collisionDrill(10), forceWordList: true }) },
    { kind: "free", title: "Free text", info: "Type anything; decoded live.", make: () => ({ tokens: [], free: true }) },
  ].filter((it) => THUMB || it.kind !== "free");
  for (const it of items) {
    v.append(el("div", { class: "stage" }, el("h3", {}, it.title), el("div", { class: "muted" }, it.info),
      el("button", { class: "primary", style: "margin-top:6px", onclick: () => startPractice(it) }, "Start")));
  }
}

function startLesson(l) { current = { lesson: l }; nextExercise(); }
function startPractice(p) { current = { practice: p }; nextExercise(); }
function nextExercise() {
  const src = current.lesson || current.practice;
  const def = { ...src.make(), id: current.lesson ? src.id : null, kind: current.lesson ? "lesson" : src.kind, title: src.title, pass: src.pass, newLetters: src.newLetters };
  exercise = new Exercise(def);
  show("exercise");
  $("#ex-title").textContent = (current.lesson ? STAGES.find((s) => s.lessons.includes(src)).title + " · " : "") + src.title;
  showError("");
  render();
}

function showError(msg) { $("#error-name").textContent = msg || ""; }

function render() {
  if (!exercise) return;
  const ex = exercise, def = ex.def;
  $("#decoder-name").textContent = "· " + (def.forceWordList ? "word list" : activeDecoder() === wordDecoder ? "word list" : activeDecoder() === netHybrid ? "network + word list" : "network");
  // target line
  const t = $("#target");
  t.innerHTML = "";
  if (def.free) t.append(el("span", { class: "muted", style: "font-size:16px" }, "Free typing: press anything. Enter (M+R+P) clears."));
  ex.tokens.forEach((tok, i) => {
    let cls = i === ex.pos ? "cur" : "";
    if (i < ex.pos) cls = ex.errAt.has(i) ? "err" : "ok";
    if (skippable(tok)) cls += " skip";
    if (tok.kind === "press") return t.append(el("span", { class: cls }, fingerDots(tok.run)));
    if (tok.kind === "mark") {
      const label = tok.ch === " " ? "\u00a0" : tok.ch;
      const span = el("span", { class: cls + " mark" }, label);
      if (i === ex.pos && ex.partialTaps) span.append(el("sup", {}, "·".repeat(ex.partialTaps)));
      return t.append(span);
    }
    if (tok.kind === "next") return t.append(el("span", { class: cls + " mark", title: "next candidate (I+M+R)" }, "↻".repeat(tok.count - (i === ex.pos ? tok.count - tok.left : 0))));
    t.append(el("span", { class: cls }, tok.ch === " " ? "\u00a0" : tok.ch));
  });
  // decoded line
  const d = $("#decoded");
  d.innerHTML = "";
  (ex.decoded || []).forEach((w, i) => {
    const word = w.cands[w.idx] || "";
    let cls = "w-ok";
    if (w.target != null && word !== w.target) cls = w.allOk ? "w-net" : "w-err";
    d.append(el("span", { class: cls, title: w.cands.slice(0, 6).join(", ") }, word));
    const m = ex.decoded.marks ? ex.decoded.marks[i] : " ";
    d.append(document.createTextNode(m ? m : " "));
  });
  // hint
  const h = $("#hint");
  h.innerHTML = "";
  const tok = ex.tok;
  document.querySelectorAll("#finger-pads .pad").forEach((p) => p.classList.remove("hinted"));
  $("#thumb-pad").classList.remove("hinted");
  if (tok && !ex.done) {
    const show = wantHint(ex, tok);
    if (show) {
      if (tok.kind === "mark") h.append(el("span", { class: "group-card" }, `thumb × ${tok.taps}`));
      else if (tok.kind === "next") h.append(fingerDots("I+M+R"), el("span", { class: "group-card" }, "next candidate"));
      else if (tok.kind === "digit") h.append(el("span", { class: "group-card" }, "hold thumb + "), fingerDots(tok.run), el("span", { class: "group-card" }, tok.run));
      else {
        h.append(fingerDots(tok.run));
        if (tok.kind === "letter") h.append(el("span", { class: "group-card" }, tok.run + " = ", ...[...RUN_LETTERS[tok.run]].map((c) => (c === tok.ch.toLowerCase() ? el("b", {}, c) : c + "")).flatMap((x, i) => (i ? [" ", x] : [x]))));
        else h.append(el("span", { class: "group-card" }, tok.run));
      }
      if (S().lightPads && S().input === "touch") {
        if (tok.kind === "mark") $("#thumb-pad").classList.add("hinted");
        const r = tok.kind === "next" ? "I+M+R" : tok.run;
        if (r && FBIT[r[0]]) document.querySelectorAll("#finger-pads .pad").forEach((p) => { if (runMask(r) & FBIT[p.dataset.f]) p.classList.add("hinted"); });
      }
    }
  }
  // live numbers
  $("#ex-live").textContent = ex.n ? `${pct(ex.firstOk / ex.n)} · ${ex.n} presses` + (def.seconds && ex.started ? ` · ${Math.max(0, Math.round(def.seconds - (performance.now() - ex.started) / 1000))} s` : "") : (def.seconds ? `${def.seconds} s, starts with your first press` : "");
  // result
  const r = $("#result");
  if (ex.done && ex.result) {
    const x = ex.result;
    r.classList.remove("hidden");
    r.innerHTML = "";
    r.append(el("table", {},
      el("tr", {}, el("td", {}, "Press accuracy"), el("td", {}, pct(x.acc))),
      el("tr", {}, el("td", {}, "Speed"), el("td", {}, `${x.wpm.toFixed(1)} wpm · ${Math.round(x.ppm)} presses/min`)),
      x.wordAcc != null ? el("tr", {}, el("td", {}, "Word accuracy (network)"), el("td", {}, pct(x.wordAcc))) : "",
      x.thumbAcc != null ? el("tr", {}, el("td", {}, "Thumb marks"), el("td", {}, pct(x.thumbAcc))) : "",
      el("tr", {}, el("td", {}, "Slips"), el("td", {}, pct(x.slipRate))),
      x.missed.length ? el("tr", {}, el("td", {}, "Most missed"), el("td", {}, x.missed.map(([l, n]) => `${l} (${n})`).join(", "))) : ""));
    if (x.passed != null) r.append(el("p", { class: x.passed ? "pass" : "fail" }, x.passed ? "Passed — next lesson unlocked." : `Not yet: goal is ${(current.lesson || {}).goal}.`));
    r.append(el("button", { class: "primary", onclick: nextExercise }, "Again (Enter)"), " ",
      el("button", { onclick: () => show(current.practice ? "practice" : "lessons") }, "Back"));
  } else r.classList.add("hidden");
}
function wantHint(ex, tok) {
  if (ex.def.dots || tok.kind !== "letter") return tok.kind === "press" || tok.kind === "next" || (tok.kind === "mark" && ex.errAt.has(ex.pos)) || (tok.kind === "digit" && (S().fingerPicture === "always" || ex.errAt.has(ex.pos)));
  const mode = S().fingerPicture, l = tok.ch.toLowerCase();
  const seen = (store.letters[l] || [0])[0];
  const isNew = seen <= 3;   // first 3 appearances (this one is already counted)
  const err = ex.errAt.has(ex.pos);
  return mode === "always" || (mode === "new3" && isNew) || (mode === "newerr" && (isNew || err)) || (mode === "err" && err);
}

function renderStats() {
  const v = $("#view-stats");
  v.innerHTML = "";
  const ss = store.sessions;
  const last10 = ss.slice(-10);
  const avg = last10.length ? last10.reduce((a, s) => a + s.wpm, 0) / last10.length : 0;
  const mins = ss.reduce((a, s) => a + (s.seconds || 0), 0) / 60;
  v.append(el("div", { class: "kpis" },
    el("div", { class: "kpi" }, el("b", {}, ss.length), "sessions"),
    el("div", { class: "kpi" }, el("b", {}, Math.round(mins)), "minutes practised"),
    el("div", { class: "kpi" }, el("b", {}, avg.toFixed(1)), "wpm, last 10"),
    el("div", { class: "kpi" }, el("b", {}, store.log.length), "presses logged")));
  // speed chart (last 30)
  const pts = ss.slice(-30);
  if (pts.length > 1) {
    const max = Math.max(...pts.map((p) => p.wpm), 10);
    const W = 600, H = 120;
    const path = pts.map((p, i) => `${i ? "L" : "M"}${(i / (pts.length - 1)) * (W - 20) + 10},${H - 10 - (p.wpm / max) * (H - 20)}`).join(" ");
    const svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><path d="${path}" fill="none" stroke="currentColor" stroke-width="2"/></svg>`;
    v.append(el("h2", {}, "Speed, last 30 sessions (max " + max.toFixed(0) + " wpm)"));
    const div = el("div"); div.innerHTML = svg; v.append(div);
  }
  // per-letter accuracy, worst first
  const letters = Object.entries(store.letters).filter(([, s]) => s[0]).map(([l, s]) => [l, 1 - s[1] / s[0], s[0]]).sort((a, b) => a[1] - b[1]);
  if (letters.length) {
    v.append(el("h2", {}, "Letters, worst first"));
    const t = el("table", { class: "grid" }, el("tr", {}, el("th", {}, "letter"), el("th", {}, "press"), el("th", {}, "accuracy"), el("th", {}, "n")));
    for (const [l, a, n] of letters) t.append(el("tr", {}, el("td", {}, l), el("td", {}, LETTER_RUN[l]), el("td", {}, pct(a)), el("td", {}, n)));
    v.append(t);
  }
  // confusion matrix
  const exps = Object.keys(store.confusion);
  if (exps.length) {
    const cols = [...new Set(exps.flatMap((e) => Object.keys(store.confusion[e])))].sort((a, b) => RUNS.indexOf(a) - RUNS.indexOf(b));
    const rows = exps.sort((a, b) => RUNS.indexOf(a) - RUNS.indexOf(b));
    v.append(el("h2", {}, "Confusion: expected press (rows) × registered press (columns)"));
    const t = el("table", { class: "grid" }, el("tr", {}, el("th", {}, ""), cols.map((c) => el("th", {}, c))));
    for (const r of rows) t.append(el("tr", {}, el("th", {}, r), cols.map((c) => el("td", { style: r === c ? "font-weight:600" : "" }, store.confusion[r][c] || ""))));
    v.append(el("div", { style: "overflow-x:auto" }, t));
  }
  v.append(el("h2", {}, "Export"),
    el("p", { class: "muted" }, "Copies the press log and confusion matrix as JSON, for the layout optimiser."),
    el("button", { class: "primary", onclick: exportData }, "Copy JSON"), el("span", { id: "copied", class: "muted" }, ""));
}
async function exportData() {
  const data = JSON.stringify({ layout: LAYOUT, exported: new Date().toISOString(), log: store.log, confusion: store.confusion, letters: store.letters, presses: store.presses, sessions: store.sessions });
  try { await navigator.clipboard.writeText(data); $("#copied").textContent = " copied (" + Math.round(data.length / 1024) + " KB)"; }
  catch (e) {
    const ta = el("textarea", { style: "width:100%;height:120px" }); ta.value = data;
    $("#view-stats").append(ta); ta.select(); $("#copied").textContent = " select and copy the text below";
  }
}

function renderSettings() {
  const v = $("#view-settings");
  v.innerHTML = "";
  const s = S();
  const row = (label, input) => el("div", { class: "setting" }, el("label", {}, label), input);
  const sel = (key, opts) => {
    const e = el("select", { onchange: (ev) => { s[key] = ev.target.value === "true" ? true : ev.target.value === "false" ? false : ev.target.value; save(); layoutPads(); } },
      opts.map(([val, lab]) => el("option", { value: String(val) }, lab)));
    e.value = String(s[key]);
    return e;
  };
  const range = (key, min, max) => {
    const out = el("span", { class: "muted" }, s[key]);
    const e = el("input", { type: "range", min, max, value: s[key], oninput: (ev) => { s[key] = Number(ev.target.value); out.textContent = s[key]; save(); layoutPads(); } });
    return el("span", { style: "display:flex;gap:8px;align-items:center" }, e, out);
  };
  v.append(
    row("Hand", sel("hand", [["right", "right"], ["left", "left"]])),
    row("Flip pad side", sel("flip", [[false, "off"], [true, "on"]])),
    row("Pad width (px)", range("padW", 60, 240)),
    row("Pad height (px)", range("padH", 40, 160)),
    row("Pad gap (px)", range("padGap", 0, 30)),
    row("Pad position (%)", range("padPos", 0, 100)),
    ...(THUMB ? [row("Thumb pad size (px)", range("thumbSize", 70, 300)), row("Thumb pad position (%)", range("thumbPos", 0, 100))] : []),
    row("Input mode", sel("input", [["touch", "touch pads"], ["keyboard", THUMB ? "computer keyboard (J K L ; or F D S A, Space)" : "computer keyboard (J K L ; or F D S A)"], ["controller", THUMB ? "controller (F13–F16 fingers, F17 thumb)" : "controller (F13–F16)"]])),
    row("Finger picture", sel("fingerPicture", [["new3", "new letters (first 3)"], ["newerr", "new letters + after a mistake"], ["err", "only after a mistake"], ["always", "always"], ["never", "never"]])),
    row("Light up pads", sel("lightPads", [[false, "off"], [true, "on"]])),
    row("Stop on mistakes", sel("stopOnError", [[true, "on"], [false, "off"]])),
    row("Decoder", sel("decoder", [["auto", "network + word list" + (netDecoder ? "" : " (network not loaded)")], ["network", "network only"], ["wordlist", "word list only"]])),
  );
  const confirmBtn = (label, fn) => {
    let armed = false;
    const b = el("button", { onclick: () => { if (!armed) { armed = true; b.textContent = "Tap again to confirm"; setTimeout(() => { armed = false; b.textContent = label; }, 3000); } else { fn(); b.textContent = "Done"; } } }, label);
    return b;
  };
  v.append(row("Reset progress", confirmBtn("Reset progress", () => { store.passed = []; store.bests = {}; save(); })),
    row("Clear stats", confirmBtn("Clear stats", () => { Object.assign(store, { sessions: [], letters: {}, presses: {}, confusion: {}, log: [] }); save(); })));
  v.append(el("p", { class: "muted" }, "Keyboard: right hand J K L ; = index middle ring pinky, left hand F D S A" + (THUMB ? "; Space = thumb" : "") + ". Press keys together for pairs; a press counts when all keys are released."));
}

// ---------------------------------------------------------------- press dispatch
function onPress(ev) {
  if (!exercise) return;
  exercise.handle(ev);
  save();
}

// ---------------------------------------------------------------- start
async function init() {
  LAYOUT = await (await fetch("layout.json")).json();
  LETTER_RUN = {}; RUN_LETTERS = {};
  for (const [run, letters] of Object.entries(LAYOUT.letters)) { RUN_LETTERS[run] = letters; for (const c of letters) LETTER_RUN[c] = run; }
  RUN_DIGIT = LAYOUT.digits; DIGIT_RUN = {};
  for (const [r, d] of Object.entries(RUN_DIGIT)) DIGIT_RUN[d] = r;
  const w = await (await fetch("words.json")).json();
  WORDS = w.words; COUNTS = w.counts;
  SENT = await (await fetch("sentences.json")).json();
  wordDecoder = new WordListDecoder(WORDS, COUNTS, LETTER_RUN);
  STAGES = curriculum();
  buildPads();
  show("lessons");
  try {
    const spec = await fetch("model/model.json", { method: "HEAD" });
    if (spec.ok) {
      netDecoder = await NetDecoder.load("model/", null);
      netHybrid = Object.assign(Object.create(Object.getPrototypeOf(netDecoder)), netDecoder, { wordList: wordDecoder, name: "network + word list" });
      if (exercise) render();
    }
  } catch (e) { console.warn("network not loaded", e); }
}
init();
