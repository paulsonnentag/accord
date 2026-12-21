// Decoders: turn letter presses into words.
//
// WordListDecoder: the most frequent word with the same presses (no context).
// NetDecoder: the trained network (models/accord.pt exported to model/),
//   run in plain JavaScript. It reads the whole line, so it uses context, and
//   it spells letter by letter, so unknown words are possible. With a word
//   list it also prefers listed words whose presses match (hybrid).
"use strict";

class WordListDecoder {
  constructor(words, counts, letterRun) {
    this.name = "word list";
    this.letterRun = letterRun;          // letter -> run name
    this.byCode = new Map();
    this.freq = new Map();
    let total = 0;
    for (const c of counts) total += c;
    words.forEach((w, i) => {
      const code = this.code(w);
      if (!this.byCode.has(code)) this.byCode.set(code, []);
      this.byCode.get(code).push(w);     // words are sorted by frequency already
      this.freq.set(w, counts[i] / total);
    });
    // fallback spelling for unknown press codes: most frequent letter per run
    const order = "etaoinshrdlcumwfgypbvkjxqz";
    this.fallback = {};
    for (const ch of order) {
      const r = letterRun[ch];
      if (!(r in this.fallback)) this.fallback[r] = ch;
    }
  }
  code(word) { return [...word].map((c) => this.letterRun[c]).join(" "); }
  // runs: array of run names for one word -> candidate words, best first
  candidates(runs, k = 8) {
    const list = this.byCode.get(runs.join(" ")) || [];
    const out = list.slice(0, k);
    if (!out.length) out.push(runs.map((r) => this.fallback[r]).join(""));
    return out;
  }
  // words: array of run arrays (one per word, in order) -> array of candidate lists
  decodeLine(words) { return words.map((runs) => this.candidates(runs)); }
}

// ---- network ---------------------------------------------------------------

function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) out[i] = s * Math.pow(2, -14) * (m / 1024);
    else if (e === 31) out[i] = m ? NaN : s * Infinity;
    else out[i] = s * Math.pow(2, e - 15) * (1 + m / 1024);
  }
  return out;
}

function erf(x) { // Abramowitz-Stegun 7.1.26
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}

// y[n,out] = x[n,in] * W[out,in]^T + b
function linear(x, n, inDim, W, b, outDim) {
  const y = new Float32Array(n * outDim);
  for (let i = 0; i < n; i++) {
    const xo = i * inDim, yo = i * outDim;
    for (let o = 0; o < outDim; o++) {
      let s = b ? b[o] : 0;
      const wo = o * inDim;
      for (let k = 0; k < inDim; k++) s += x[xo + k] * W[wo + k];
      y[yo + o] = s;
    }
  }
  return y;
}

function layerNorm(x, n, d, g, b) {
  const y = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    let m = 0, v = 0;
    for (let k = 0; k < d; k++) m += x[i * d + k];
    m /= d;
    for (let k = 0; k < d; k++) { const t = x[i * d + k] - m; v += t * t; }
    const r = 1 / Math.sqrt(v / d + 1e-5);
    for (let k = 0; k < d; k++) y[i * d + k] = (x[i * d + k] - m) * r * g[k] + b[k];
  }
  return y;
}

class NetDecoder {
  constructor(spec, buf, wordList) {
    this.name = "network";
    this.cfg = spec.config;
    this.pressOrder = spec.press_order;         // run names of tokens 1..7
    this.groups = spec.groups;                  // letters of tokens 1..7
    this.t = {};
    const all = new Uint16Array(buf);
    for (const [name, [off, shape]] of Object.entries(spec.tensors)) {
      const len = shape.reduce((a, b) => a * b, 1);
      this.t[name] = f16ToF32(all.subarray(off, off + len));
    }
    this.wordList = wordList;                   // optional, for the hybrid
    this.alpha = 0.3;
    this.logOov = -14;
  }

  static async load(url, wordList) {
    const spec = await (await fetch(url + "model.json")).json();
    const buf = await (await fetch(url + "model.bin")).arrayBuffer();
    return new NetDecoder(spec, buf, wordList);
  }

  // ids: token ids (0 pad, 1..7 letters, 8 space, 9-11 . ! ?, 12-21 digits)
  // returns per-position letter log-probs (Float32Array n*26), upper and after argmax
  forward(ids) {
    const { d, layers, heads } = this.cfg;
    const n = ids.length, T = this.t, hd = d / heads;
    let x = new Float32Array(n * d);
    for (let i = 0; i < n; i++)
      for (let k = 0; k < d; k++) x[i * d + k] = T["emb.weight"][ids[i] * d + k] + T["pos.weight"][i * d + k];
    for (let l = 0; l < layers; l++) {
      const p = `enc.layers.${l}.`;
      const h = layerNorm(x, n, d, T[p + "norm1.weight"], T[p + "norm1.bias"]);
      const qkv = linear(h, n, d, T[p + "self_attn.in_proj_weight"], T[p + "self_attn.in_proj_bias"], 3 * d);
      const att = new Float32Array(n * d);
      const sc = new Float32Array(n);
      const scale = 1 / Math.sqrt(hd);
      for (let hh = 0; hh < heads; hh++) {
        for (let i = 0; i < n; i++) {
          let mx = -Infinity;
          for (let j = 0; j < n; j++) {
            let s = 0;
            for (let k = 0; k < hd; k++) s += qkv[i * 3 * d + hh * hd + k] * qkv[j * 3 * d + d + hh * hd + k];
            s *= scale; sc[j] = s; if (s > mx) mx = s;
          }
          let z = 0;
          for (let j = 0; j < n; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
          for (let k = 0; k < hd; k++) {
            let s = 0;
            for (let j = 0; j < n; j++) s += sc[j] * qkv[j * 3 * d + 2 * d + hh * hd + k];
            att[i * d + hh * hd + k] = s / z;
          }
        }
      }
      const ao = linear(att, n, d, T[p + "self_attn.out_proj.weight"], T[p + "self_attn.out_proj.bias"], d);
      for (let i = 0; i < x.length; i++) x[i] += ao[i];
      const h2 = layerNorm(x, n, d, T[p + "norm2.weight"], T[p + "norm2.bias"]);
      const ff = this.cfg.ff;
      const u = linear(h2, n, d, T[p + "linear1.weight"], T[p + "linear1.bias"], ff);
      for (let i = 0; i < u.length; i++) u[i] = 0.5 * u[i] * (1 + erf(u[i] / Math.SQRT2));
      const o = linear(u, n, ff, T[p + "linear2.weight"], T[p + "linear2.bias"], d);
      for (let i = 0; i < x.length; i++) x[i] += o[i];
    }
    x = layerNorm(x, n, d, T["norm.weight"], T["norm.bias"]);
    const lg = linear(x, n, d, T["head_letter.weight"], T["head_letter.bias"], 26);
    const ug = linear(x, n, d, T["head_upper.weight"], T["head_upper.bias"], 2);
    const ag = linear(x, n, d, T["head_after.weight"], T["head_after.bias"], 4);
    const lp = new Float32Array(n * 26), upper = [], after = [];
    for (let i = 0; i < n; i++) {
      const t = ids[i];
      let mx = -Infinity;
      for (let c = 0; c < 26; c++) {
        const allowed = t >= 1 && t <= 7 ? this.groups[t - 1].includes(String.fromCharCode(97 + c)) : true;
        const v = allowed ? lg[i * 26 + c] : -Infinity;
        lp[i * 26 + c] = v; if (v > mx) mx = v;
      }
      let z = 0;
      for (let c = 0; c < 26; c++) z += Math.exp(lp[i * 26 + c] - mx);
      const lz = mx + Math.log(z);
      for (let c = 0; c < 26; c++) lp[i * 26 + c] -= lz;
      upper.push(ug[i * 2 + 1] > ug[i * 2] ? 1 : 0);
      let best = 0;
      for (let a = 1; a < 4; a++) if (ag[i * 4 + a] > ag[i * 4 + best]) best = a;
      after.push(best);
    }
    return { lp, upper, after };
  }

  // Top spellings of the word at positions pos (letter presses), best first.
  wordCandidates(lp, ids, pos, k = 8) {
    let beams = [["", 0]];
    for (const j of pos) {
      const g = this.groups[ids[j] - 1];
      const nb = [];
      for (const [s, sc] of beams) for (const c of g) nb.push([s + c, sc + lp[j * 26 + c.charCodeAt(0) - 97]]);
      nb.sort((a, b) => b[1] - a[1]);
      beams = nb.slice(0, 16);
    }
    if (this.wordList) {
      // hybrid: add listed words with these presses, score with word frequency
      const runs = pos.map((j) => this.pressOrder[ids[j] - 1]);
      const listed = this.wordList.byCode.get(runs.join(" ")) || [];
      const scored = new Map();
      for (const [s, sc] of beams) {
        const f = this.wordList.freq.get(s);
        scored.set(s, sc + this.alpha * (f ? Math.log(f) : this.logOov));
      }
      for (const w of listed.slice(0, 50)) {
        let sc = 0;
        pos.forEach((j, q) => { sc += lp[j * 26 + w.charCodeAt(q) - 97]; });
        scored.set(w, sc + this.alpha * Math.log(this.wordList.freq.get(w)));
      }
      return [...scored.entries()].sort((a, b) => b[1] - a[1]).slice(0, k).map((e) => e[0]);
    }
    return beams.slice(0, k).map((b) => b[0]);
  }

  // words: array of run arrays; marks: what follows each word (" ", ". ", ...)
  decodeLine(words, marks) {
    const runIndex = {};
    this.pressOrder.forEach((r, i) => { runIndex[r] = i + 1; });
    const markId = { " ": 8, ". ": 9, "! ": 10, "? ": 11 };
    let ids = [], spans = [];
    words.forEach((runs, w) => {
      const pos = [];
      for (const r of runs) {
        if (/^\d$/.test(r)) ids.push(12 + Number(r));
        else { pos.push(ids.length); ids.push(runIndex[r]); }
      }
      spans.push(pos);
      if (w < words.length - 1 || marks[w]) ids.push(markId[marks[w] || " "] || 8);
    });
    // keep the network fast: only the last 64 tokens of context
    const cut = Math.max(0, ids.length - 64);
    const sub = ids.slice(cut);
    const { lp } = this.forward(sub);
    return spans.map((pos) => {
      if (!pos.length) return [""];
      if (pos[0] < cut) return this.wordList ? this.wordList.candidates(pos.map((j) => this.pressOrder[ids[j] - 1])) : ["?"];
      return this.wordCandidates(lp, sub, pos.map((j) => j - cut));
    });
  }
}

window.WordListDecoder = WordListDecoder;
window.NetDecoder = NetDecoder;
