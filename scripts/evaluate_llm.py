"""Compare the language-model decoder with the dictionary baseline and the
trained network, on the same segments.

  python scripts/evaluate_llm.py --llm 135m --ngram W/ngram.npz --data W/corpus \
      --segments 60 --out results/llm_135m.json

Runs --workers single-threaded processes. Metrics are the ones of
evaluate.py; "typing" is the word shown right after it was typed, before any
later word can correct it.
"""
import argparse
import collections
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from accord.llm import LLMDecoder  # noqa: E402
from accord.model import Encoder, load_model, predict  # noqa: E402
from accord.ngram import Scorer  # noqa: E402
from accord.text import letters_only  # noqa: E402
from evaluate import SOURCES, Baseline  # noqa: E402


def work(args):
    dec, jobs = args
    torch.set_num_threads(1)
    out = []
    for src, seg in jobs:
        t, trace, f = time.time(), [], dec.forwards
        text = dec.decode(dec.enc.presses(seg), trace)
        out.append((src, seg, text, trace, time.time() - t, dec.forwards - f))
    return out


def count(C, seg, text, vocab, name):
    tw, pw = seg.split(" "), text.split(" ")
    assert len(tw) == len(pw), (seg, text)
    for t, p in zip(tw, pw):
        lt = letters_only(t)
        if not lt:
            continue
        ok = letters_only(p) == lt
        t, p = t.rstrip(".!?"), p.rstrip(".!?")
        C[name + "words"] += 1
        C[name + "right"] += ok
        k = "known" if lt in vocab else "oov"
        C[name + k] += 1
        C[name + k + "_right"] += ok
        C[name + "exact"] += t == p
        C[name + "case"] += ok and [c.isupper() for c in t if c.isalpha()] == [c.isupper() for c in p if c.isalpha()]
        for mark, m in ((",", "comma"), ("'", "apos")):
            C[name + m + "_true"] += mark in t
            C[name + m + "_pred"] += mark in p
            C[name + m + "_both"] += mark in t and mark in p


def rates(C, name):
    def r(a, b):
        return round(C[name + a] / C[name + b], 5) if C[name + b] else None
    return dict(words=C[name + "words"], word_acc=r("right", "words"), word_acc_known=r("known_right", "known"),
                word_acc_oov=r("oov_right", "oov"), exact_word_acc=r("exact", "words"), case_acc=r("case", "right"),
                comma_precision=r("comma_both", "comma_pred"), comma_recall=r("comma_both", "comma_true"),
                apostrophe_precision=r("apos_both", "apos_pred"), apostrophe_recall=r("apos_both", "apos_true"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="135m")
    ap.add_argument("--layout", default="layouts/accord.json")
    ap.add_argument("--network", default="models/accord.pt")
    ap.add_argument("--ngram", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--segments", type=int, default=60, help="segments per source")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--margin", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(1)
    enc = Encoder(json.load(open(a.layout))["presses"].values())
    jobs = []
    for src in SOURCES:
        path = os.path.join(a.data, f"{src}.{'test' if src == 'brown' else a.split}.txt")
        segs = [l.rstrip("\n") for l in open(path) if l.strip()]
        rng = np.random.default_rng(1)
        jobs += [(src, segs[i]) for i in rng.permutation(len(segs))[:a.segments] if len(enc.presses(segs[i])) <= 384]
    jobs.sort(key=lambda j: -len(j[1]))
    dec = LLMDecoder(a.llm, enc, a.beam, a.margin)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = [r for rs in pool.imap_unordered(work, [(dec, [j]) for j in jobs]) for r in rs]
    wall = time.time() - t0

    scorer = Scorer(a.ngram, [os.path.join(a.data, "web.dev.txt")], 1000)
    vocab = set(w for w in scorer.vocab if not w.startswith("<"))
    base = Baseline(scorer, enc.groups)
    net, nenc, _ = load_model(a.network)
    per, conf, pair = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
    for src, seg, text, trace, _, _ in res:
        bt = " ".join(d or "-" for d in base.decode(seg.split(" ")))
        nt = predict(net, nenc, [nenc.presses(seg)])[0]
        typing = " ".join(t.split(" ")[k] for k, t in enumerate(trace))
        for key in (src, "all"):
            for name, t in (("llm_", text), ("typing_", typing), ("dict_", bt), ("net_", nt)):
                count(per[key], seg, t, vocab, name)
        for t, p, b in zip(seg.split(" "), text.split(" "), bt.split(" ")):
            t, p = letters_only(t), letters_only(p)
            if t:
                pair[(p == t, b == t)] += 1
                if p != t:
                    conf[(t, p)] += 1
    n = per["all"]["llm_words"]
    out = dict(llm=a.llm, split=a.split, beam=a.beam, margin=a.margin,
               seconds_per_word_one_core=round(sum(r[4] for r in res) / n, 4),
               model_calls_per_word=round(sum(r[5] for r in res) / n, 2), wall_seconds=round(wall),
               only_llm_right=pair[(True, False)], only_dictionary_right=pair[(False, True)],
               sources={k: {m: rates(C, m + "_") for m in ("llm", "typing", "dict", "net")} for k, C in per.items()},
               confusions=[[t, p, c] for (t, p), c in conf.most_common(40)])
    print(json.dumps({k: v for k, v in out.items() if k not in ("sources", "confusions")}))
    for k, v in out["sources"].items():
        print(f"{k:7}{v['llm']['words']:6}", " ".join(f"{m} {v[m]['word_acc']:.4f}" for m in v))
    print("llm all", out["sources"]["all"]["llm"])
    print(out["confusions"][:20])
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
