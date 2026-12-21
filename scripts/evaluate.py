"""Evaluate a trained network (and the dictionary baseline) on test text.

Usage:
  python scripts/evaluate.py --model models/accord7.pt --ngram W/ngram.npz \
      --data W/corpus --split test --out results/accord7.json

Metrics (per source and overall):
  word_acc        letters of the word right (case/punctuation ignored)
  word_acc_known  same, only words in the 80k word list
  word_acc_oov    same, only words not in the word list (names, slang ...)
  exact_word_acc  letters, case, commas and apostrophes all right
  segment_acc     every word of the segment right (letters)
  top3_acc        right word among the network's 3 best spellings
  comma / apostrophe precision and recall, case accuracy
  streaming_*     word decoded from the text typed so far, i.e. without
                  seeing any later word (what is shown right after typing
                  the space), and with one word of lookahead
  baseline_*      dictionary + word bigram (Viterbi over whole segments)
"""
import argparse
import collections
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from accord.model import DIGIT0 as DIG, PAD, SPACE, MARK_CHARS, load_model, pad_batch  # noqa: E402
from accord.ngram import Scorer, BOUND  # noqa: E402
from accord.text import LETTERS, letters_only  # noqa: E402

SOURCES = ["web", "reddit", "subs", "email", "blog", "brown"]


def words(text):
    return text.split(" ")


def word_spans(ids):
    """[start, end) press spans of the words (letters/digits) in a press sequence."""
    spans, s = [], None
    for i, t in enumerate(ids):
        if t == SPACE or t in MARK_CHARS:
            if s is not None:
                spans.append((s, i))
                s = None
        elif s is None:
            s = i
    if s is not None:
        spans.append((s, len(ids)))
    return spans


@torch.no_grad()
def forward_all(model, seqs, bs=64):
    """Argmax outputs and letter log-probs for many sequences."""
    out = []
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    res = [None] * len(seqs)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        ids = pad_batch([seqs[j] for j in idx], PAD)
        lg, ug, ag = model(ids)
        lp = lg.log_softmax(-1)
        L, U, A = lg.argmax(-1), ug.argmax(-1), ag.argmax(-1)
        for b, j in enumerate(idx):
            n = len(seqs[j])
            res[j] = (L[b, :n].numpy(), U[b, :n].numpy(), A[b, :n].numpy(), lp[b, :n].numpy())
    return res


def topk_words(lp, ids, enc, s, e, k=3, beam=12):
    beams = [("", 0.0)]
    for j in range(s, e):
        t = ids[j]
        if not (1 <= t <= 7):
            beams = [(b + "#", sc) for b, sc in beams]
            continue
        nb = [(b + c, sc + lp[j, ord(c) - 97]) for b, sc in beams for c in enc.groups[t - 1]]
        nb.sort(key=lambda x: -x[1])
        beams = nb[:beam]
    return [b.replace("#", "") for b, _ in beams[:k]]


class Baseline:
    """Dictionary + word bigram decoder (Viterbi over the words of a segment)."""

    def __init__(self, scorer: Scorer, groups):
        self.S = scorer
        press = {c: g for g, letters in enumerate(groups) for c in letters}
        self.press = press
        self.by_code = collections.defaultdict(list)
        for i, w in enumerate(scorer.vocab):
            if not w.startswith("<"):
                self.by_code[tuple(press[c] for c in w)].append(i)
        self.cache = {}

    def logp(self, a, b):
        key = (a, b)
        v = self.cache.get(key)
        if v is None:
            S = self.S
            c = S.ctxcount[a]
            if c == 0:
                v = math.log(S.puni[b])
            else:
                from accord.ngram import _get
                cnt = _get(S.tk, S.tv, a * S.stride + b)
                v = math.log(max(cnt - 0.75, 0) / c + S.lam[a] * S.puni[b])
            if len(self.cache) < 5_000_000:
                self.cache[key] = v
        return v

    def decode(self, target_words):
        """Decode from the press codes of the target words; returns letter strings."""
        b = self.S.idx[BOUND]
        out = []
        cur = []  # list of (word code or None, letters) for one sentence
        sents, sent = [], []
        for w in target_words:
            sent.append(w)
            if w and w[-1] in ".!?":
                sents.append(sent)
                sent = []
        if sent:
            sents.append(sent)
        for sent in sents:
            lat = []  # per position: list of candidate ids (or a fixed string)
            for w in sent:
                lw = letters_only(w)
                if not lw:
                    lat.append(None)
                    continue
                cands = self.by_code.get(tuple(self.press[c] for c in lw), [])
                lat.append(cands[:200] if cands else [])
            # Viterbi; positions without candidates / digits act as boundaries
            prev = {b: (0.0, [])}
            for cands in lat:
                if not cands:
                    best = max(prev.values(), key=lambda x: x[0])
                    prev = {b: (best[0], best[1] + [None])}
                    continue
                nxt = {}
                for c in cands:
                    sc, path = max(((s + self.logp(p, c), pth) for p, (s, pth) in prev.items()),
                                   key=lambda x: x[0])
                    nxt[c] = (sc, path + [c])
                prev = nxt
            best = max(((s + self.logp(p, b), pth) for p, (s, pth) in prev.items()), key=lambda x: x[0])[1]
            out += [self.S.vocab[i] if i is not None else None for i in best]
        return out


def hybrid_word(lp, ids, enc, s, e, baseline, alpha, log_oov):
    """Network + word list: pick the best of the network's own spelling and
    the word-list words with the same presses, scoring
    network log-prob + alpha * log word frequency (log_oov if not listed)."""
    pos = [j for j in range(s, e) if 1 <= ids[j] <= 7]
    if not pos:
        return None
    own = "".join(LETTERS[int(lp[j].argmax())] for j in pos)
    S = baseline.S
    own_id = S.idx.get(own)
    best = (lp[pos].max(-1).sum() + alpha * (math.log(S.puni[own_id]) if own_id is not None else log_oov), own)
    code = tuple(enc.press_of[c] - 1 for c in own)
    for wid in baseline.by_code.get(code, []):
        w = S.vocab[wid]
        sc = sum(lp[j, ord(c) - 97] for j, c in zip(pos, w)) + alpha * math.log(S.puni[wid])
        if sc > best[0]:
            best = (sc, w)
    return best[1]


def evaluate_source(model, enc, segs, vocab, baseline=None, stream_segs=300, alpha=0.3, log_oov=-14.0):
    ids_list = [enc.presses(s) for s in segs]
    res = forward_all(model, ids_list)
    C = collections.Counter()
    conf = collections.Counter()
    for seg, ids, (L, U, A, lp) in zip(segs, ids_list, res):
        pred = enc.decode(ids, L.tolist(), U.tolist(), A.tolist())
        tw, pw = words(seg), words(pred)
        spans = word_spans(ids)
        assert len(tw) == len(pw) == len(spans), (seg, pred)
        seg_ok = True
        for k, (t, p) in enumerate(zip(tw, pw)):
            lt, lpw = letters_only(t), letters_only(p)
            if not lt:
                continue
            ok = lt == lpw
            known = lt in vocab
            C["words"] += 1
            C["right"] += ok
            C["known" if known else "oov"] += 1
            C["known_right" if known else "oov_right"] += ok
            tstrip, pstrip = t.rstrip(".!?"), p.rstrip(".!?")
            C["exact_right"] += tstrip == pstrip
            if ok:
                C["case_total"] += 1
                C["case_right"] += [c.isupper() for c in tstrip if c.isalpha()] == [c.isupper() for c in pstrip if c.isalpha()]
            else:
                seg_ok = False
                conf[(lt, lpw)] += 1
            C["comma_true"] += "," in tstrip
            C["comma_pred"] += "," in pstrip
            C["comma_both"] += ("," in tstrip) and ("," in pstrip)
            C["apos_true"] += "'" in tstrip
            C["apos_pred"] += "'" in pstrip
            C["apos_both"] += ("'" in tstrip) and ("'" in pstrip) and ok and tstrip.replace(",", "") == pstrip.replace(",", "")
            s, e = spans[k]
            C["top3"] += lt in topk_words(lp, ids, enc, s, e)
            if baseline is not None and not any(DIG <= ids[j] for j in range(s, e)):
                hw = hybrid_word(lp, ids, enc, s, e, baseline, alpha, log_oov)
                C["hyb_words"] += 1
                C["hyb_right"] += hw == lt
                C["hyb_known" if known else "hyb_oov"] += 1
                C["hyb_known_right" if known else "hyb_oov_right"] += hw == lt
        C["segments"] += 1
        C["segments_right"] += seg_ok
    # streaming: decode word k from presses up to the end of word k (+ its space)
    prefixes, targets = [], []
    for seg, ids in list(zip(segs, ids_list))[:stream_segs]:
        spans = word_spans(ids)
        tws = words(seg)
        for k, (s, e) in enumerate(spans):
            lt = letters_only(tws[k])
            if not lt:
                continue
            cut0 = min(e + 1, len(ids))
            cut1 = min(spans[k + 1][1] + 1, len(ids)) if k + 1 < len(spans) else len(ids)
            for mode, cut in (("stream0", cut0), ("stream1", cut1)):
                prefixes.append(ids[:cut])
                targets.append((mode, s, e, lt))
    C2 = collections.Counter()
    for (mode, s, e, lt), pre, (L, _, _, _) in zip(targets, prefixes, forward_all(model, prefixes)):
        guess = "".join(LETTERS[L[j]] for j in range(s, e) if 1 <= pre[j] <= 7)
        C2[mode + "_words"] += 1
        C2[mode + "_right"] += guess == lt
    if baseline is not None:
        for seg in segs:
            tw = words(seg)
            dec = baseline.decode(tw)
            for t, d in zip([w for w in tw], dec):
                lt = letters_only(t)
                if not lt:
                    continue
                C2["base_words"] += 1
                C2["base_right"] += d == lt
                if lt in vocab:
                    C2["base_known"] += 1
                    C2["base_known_right"] += d == lt
    C.update(C2)
    return C, conf


def summarize(C):
    def r(a, b):
        return round(C[a] / C[b], 5) if C[b] else None
    return {
        "words": C["words"],
        "word_acc": r("right", "words"),
        "word_acc_known": r("known_right", "known"),
        "word_acc_oov": r("oov_right", "oov"),
        "oov_rate": r("oov", "words"),
        "exact_word_acc": r("exact_right", "words"),
        "segment_acc": r("segments_right", "segments"),
        "top3_acc": r("top3", "words"),
        "case_acc": r("case_right", "case_total"),
        "comma_precision": r("comma_both", "comma_pred"),
        "comma_recall": r("comma_both", "comma_true"),
        "apostrophe_precision": r("apos_both", "apos_pred"),
        "apostrophe_recall": r("apos_both", "apos_true"),
        "streaming_no_lookahead_acc": r("stream0_right", "stream0_words"),
        "streaming_one_word_lookahead_acc": r("stream1_right", "stream1_words"),
        "baseline_word_acc": r("base_right", "base_words"),
        "baseline_word_acc_known": r("base_known_right", "base_known"),
        "hybrid_word_acc": r("hyb_right", "hyb_words"),
        "hybrid_word_acc_known": r("hyb_known_right", "hyb_known"),
        "hybrid_word_acc_oov": r("hyb_oov_right", "hyb_oov"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngram", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--segments", type=int, default=2000, help="segments per source")
    ap.add_argument("--stream-segments", type=int, default=300)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.3, help="word-list weight of the hybrid decoder")
    ap.add_argument("--log-oov", type=float, default=-14.0, help="log frequency given to unlisted words")
    ap.add_argument("--sources", nargs="*", default=SOURCES)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model, enc, ck = load_model(a.model)
    scorer = Scorer(a.ngram, [os.path.join(a.data, "web.dev.txt")], 1000)
    vocab = set(w for w in scorer.vocab if not w.startswith("<"))
    base = None if a.no_baseline else Baseline(scorer, enc.groups)
    out = {"model": os.path.basename(a.model), "groups": enc.groups, "layout": ck.get("layout"),
           "steps": ck.get("steps"), "sources": {}}
    total = collections.Counter()
    allconf = collections.Counter()
    for src in a.sources:
        split = "test" if src == "brown" else a.split
        path = os.path.join(a.data, f"{src}.{split}.txt")
        if not os.path.exists(path):
            continue
        segs = [l.rstrip("\n") for l in open(path) if l.strip()]
        rng = np.random.default_rng(0)
        segs = [segs[i] for i in sorted(rng.choice(len(segs), min(a.segments, len(segs)), replace=False))]
        segs = [s for s in segs if len(enc.presses(s)) <= model.config["max_len"]]
        C, conf = evaluate_source(model, enc, segs, vocab, base, a.stream_segments, a.alpha, a.log_oov)
        out["sources"][src] = summarize(C)
        print(src, json.dumps(out["sources"][src]), flush=True)
        if src != "brown":
            total.update(C)
            allconf.update(conf)
    out["overall"] = summarize(total)
    out["top_confusions"] = [[t, p, n] for (t, p), n in allconf.most_common(40)]
    print("overall", json.dumps(out["overall"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
