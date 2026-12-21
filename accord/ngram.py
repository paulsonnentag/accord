"""Word n-gram scorer for layouts (the fast proxy used in the layout search).

For a layout every vocabulary word gets a press code. A dev-set word is
decoded correctly if no other vocabulary word with the same code scores
higher in its context. Two scores:

  S0  unigram: frequency only, no context
  S1  bigram on both sides: log P(w | previous word) + log P(next word | w)
      (interpolated absolute discounting), i.e. the decoder may look at the
      word after the current one before committing.

Out-of-vocabulary dev words can never be decoded by this scorer; they are
counted separately (layout-independent).
"""
import collections
import os

import numba as nb
import numpy as np

from .text import letters_only

BOUND = "<b>"   # segment / sentence boundary
NUM = "<num>"
MAXLEN = 21     # words up to 21 letters fit a 63-bit code (3 bits per letter)
DISCOUNT = 0.75


def tokenize_segment(seg: str):
    """Words of a segment as letter strings, with boundaries at sentence marks."""
    out = [BOUND]
    for raw in seg.split(" "):
        w = letters_only(raw)
        if w:
            out.append(w)
        elif any(c.isdigit() for c in raw):
            out.append(NUM)
        if raw and raw[-1] in ".!?":
            out.append(BOUND)
    if out[-1] != BOUND:
        out.append(BOUND)
    return out


def iter_tokens(paths, max_chars=None):
    n = 0
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                n += len(line)
                yield tokenize_segment(line)
                if max_chars and n >= max_chars:
                    break


def build(train_paths, out_path, vocab_size=80000, max_chars=None):
    uni = collections.Counter()
    for toks in iter_tokens(train_paths, max_chars):
        uni.update(toks)
    special = [BOUND, NUM]
    words = [w for w, _ in uni.most_common() if w not in special and len(w) <= MAXLEN][:vocab_size]
    vocab = special + words
    idx = {w: i for i, w in enumerate(vocab)}
    unk = len(vocab)  # context id for unknown words
    big = collections.Counter()
    for toks in iter_tokens(train_paths, max_chars):
        ids = [idx.get(t, unk) for t in toks]
        big.update(a * (unk + 1) + b for a, b in zip(ids, ids[1:]))
    keys = np.fromiter(big.keys(), dtype=np.int64, count=len(big))
    vals = np.fromiter(big.values(), dtype=np.int64, count=len(big))
    unic = np.array([uni[w] for w in vocab] + [0], dtype=np.int64)
    np.savez_compressed(out_path, vocab=np.array(vocab), keys=keys, vals=vals, uni=unic)


# --- open addressing hash table for bigram counts ---------------------------

def _make_table(keys, vals):
    size = 1
    while size < 2 * len(keys):
        size *= 2
    tk = np.full(size, -1, dtype=np.int64)
    tv = np.zeros(size, dtype=np.int64)
    _fill(tk, tv, keys, vals)
    return tk, tv


@nb.njit(cache=True)
def _fill(tk, tv, keys, vals):
    mask = len(tk) - 1
    for i in range(len(keys)):
        h = (keys[i] * 0x9E3779B97F4A7C15) & mask
        while tk[h] != -1:
            h = (h + 1) & mask
        tk[h] = keys[i]
        tv[h] = vals[i]


@nb.njit(cache=True, inline="always")
def _get(tk, tv, key):
    mask = len(tk) - 1
    h = (key * 0x9E3779B97F4A7C15) & mask
    while True:
        k = tk[h]
        if k == key:
            return tv[h]
        if k == -1:
            return 0
        h = (h + 1) & mask


@nb.njit(cache=True, inline="always")
def _logp(tk, tv, ctx, w, stride, ctxcount, lam, puni):
    c = ctxcount[ctx]
    if c == 0:
        return np.log(puni[w])
    b = _get(tk, tv, ctx * stride + w)
    p = max(b - 0.75, 0.0) / c + lam[ctx] * puni[w]
    return np.log(p)


@nb.njit(cache=True)
def _codes(letters, lengths, grp):
    n = lengths.shape[0]
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        c = np.int64(0)
        for j in range(lengths[i]):
            c = c * 8 + grp[letters[i, j]] + 1
        out[i] = c
    return out


@nb.njit(cache=True)
def _class_index(codes):
    """For each word: start/end of its class in `order`."""
    order = np.argsort(codes, kind="quicksort")
    n = len(codes)
    start = np.empty(n, dtype=np.int64)
    end = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and codes[order[j + 1]] == codes[order[i]]:
            j += 1
        for k in range(i, j + 1):
            start[order[k]] = i
            end[order[k]] = j + 1
        i = j + 1
    return order, start, end


@nb.njit(cache=True)
def _true_scores(tp, tw, tn, tk, tv, stride, ctxcount, lam, puni):
    m = len(tw)
    out = np.empty(m)
    for t in range(m):
        out[t] = (_logp(tk, tv, tp[t], tw[t], stride, ctxcount, lam, puni)
                  + _logp(tk, tv, tw[t], tn[t], stride, ctxcount, lam, puni))
    return out


@nb.njit(cache=True)
def _err_bigram(order, start, end, tp, tw, tn, tc, tbest, tk, tv, stride, ctxcount, lam, puni):
    m = len(tw)
    errs = np.zeros(m, dtype=np.int64)
    for t in range(m):
        w = tw[t]
        s, e = start[w], end[w]
        if e - s == 1:
            continue
        p, nx = tp[t], tn[t]
        best = tbest[t]
        for k in range(s, e):
            c = order[k]
            if c == w:
                continue
            sc = _logp(tk, tv, p, c, stride, ctxcount, lam, puni) + _logp(tk, tv, c, nx, stride, ctxcount, lam, puni)
            if sc > best:
                errs[t] = tc[t]
                break
    return errs.sum()


@nb.njit(cache=True)
def _err_unigram(order, start, end, wcount, uni):
    """Errors when each code decodes to its most frequent word."""
    n = len(order)
    err = 0
    i = 0
    while i < n:
        j = end[order[i]]
        if j - i > 1:
            tot = 0
            best = -1
            bu = -1
            for k in range(i, j):
                tot += wcount[order[k]]
                if uni[order[k]] > bu:
                    bu = uni[order[k]]
                    best = order[k]
            err += tot - wcount[best]
        i = j
    return err


class Scorer:
    def __init__(self, model_path, dev_paths, max_dev_tokens=None, vocab_limit=None):
        """vocab_limit: only the most frequent words are decoding candidates
        (dev words outside count as out-of-vocabulary). Makes scoring faster."""
        z = np.load(model_path)
        self.vocab = [str(w) for w in z["vocab"]]
        self.vlim = min(vocab_limit or len(self.vocab), len(self.vocab))
        V = len(self.vocab)
        self.unk = V
        self.stride = V + 1
        self.idx = {w: i for i, w in enumerate(self.vocab)}
        uni = z["uni"].astype(np.float64)
        self.uni_counts = z["uni"]
        keys, vals = z["keys"], z["vals"]
        ctx = keys // self.stride
        ctxcount = np.bincount(ctx, weights=vals, minlength=self.stride)
        n1 = np.bincount(ctx, minlength=self.stride).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where(ctxcount > 0, DISCOUNT * n1 / np.maximum(ctxcount, 1), 1.0)
        self.ctxcount, self.lam = ctxcount, lam
        self.puni = (uni + 0.5) / (uni.sum() + 0.5 * len(uni))
        self.tk, self.tv = _make_table(keys, vals)
        # letters of vocab words (special tokens get a code that never matches)
        L = np.zeros((self.vlim, MAXLEN), dtype=np.int64)
        lens = np.zeros(self.vlim, dtype=np.int64)
        for i, w in enumerate(self.vocab[: self.vlim]):
            if w.startswith("<"):
                continue
            lens[i] = len(w)
            L[i, : len(w)] = [ord(c) - 97 for c in w]
        self.L, self.lens = L, lens
        self._load_dev(dev_paths, max_dev_tokens)

    def _load_dev(self, paths, max_tokens):
        trip = collections.Counter()
        n_tok = n_oov = 0
        # equal share of tokens from every dev file (one file per source)
        share = max_tokens // len(paths) if max_tokens else None
        for path in paths:
            n_file = 0
            for toks in iter_tokens([path]):
                ids = [self.idx.get(t, self.unk) for t in toks]
                for i in range(1, len(toks) - 1):
                    t = toks[i]
                    if t in (BOUND, NUM):
                        continue
                    n_tok += 1
                    n_file += 1
                    if ids[i] >= self.vlim:
                        n_oov += 1
                        continue
                    trip[(ids[i - 1], ids[i], ids[i + 1])] += 1
                if share and n_file >= share:
                    break
        a = np.array(list(trip.keys()), dtype=np.int64).reshape(-1, 3)
        self.tp, self.tw, self.tn = a[:, 0], a[:, 1], a[:, 2]
        self.tc = np.array(list(trip.values()), dtype=np.int64)
        self.n_tok, self.n_oov = n_tok, n_oov
        self.tbest = _true_scores(self.tp, self.tw, self.tn, self.tk, self.tv, self.stride,
                                  self.ctxcount, self.lam, self.puni)
        self.wcount = np.bincount(self.tw, weights=self.tc, minlength=self.vlim).astype(np.int64)

    def classes(self, grp):
        codes = _codes(self.L, self.lens, np.asarray(grp, dtype=np.int64))
        # special tokens: unique negative codes
        codes[: 2] = -1 - np.arange(2)
        codes[self.lens == 0] = -10 - np.nonzero(self.lens == 0)[0]
        return _class_index(codes)

    def errors(self, grp, kind="bigram"):
        """Number of in-vocabulary dev tokens decoded wrongly."""
        order, start, end = self.classes(grp)
        if kind == "unigram":
            return int(_err_unigram(order, start, end, self.wcount, self.uni_counts[: self.vlim]))
        return int(_err_bigram(order, start, end, self.tp, self.tw, self.tn, self.tc, self.tbest,
                               self.tk, self.tv, self.stride, self.ctxcount, self.lam, self.puni))

    def accuracy(self, grp, kind="bigram"):
        """(known-word accuracy, all-word accuracy)."""
        e = self.errors(grp, kind)
        known = self.n_tok - self.n_oov
        return 1 - e / known, (known - e) / self.n_tok

    def confusions(self, grp, top=30):
        """Most frequent (intended, decoded) word confusions under S1."""
        order, start, end = self.classes(grp)
        out = collections.Counter()
        for t in range(len(self.tw)):
            w = self.tw[t]
            s, e = start[w], end[w]
            if e - s == 1:
                continue
            def sc(c):
                return (_logp(self.tk, self.tv, self.tp[t], c, self.stride, self.ctxcount, self.lam, self.puni)
                        + _logp(self.tk, self.tv, c, self.tn[t], self.stride, self.ctxcount, self.lam, self.puni))
            cands = [order[k] for k in range(s, e)]
            best = max(cands, key=sc)
            if best != w:
                out[(self.vocab[w], self.vocab[best])] += int(self.tc[t])
        return out.most_common(top)
