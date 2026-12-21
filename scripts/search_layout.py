"""Simulated annealing over letter groupings, scored with the n-gram scorer.

Usage:
  python scripts/search_layout.py --model W/ngram.npz --dev W/corpus/*.dev.txt \
      --groups 7 --restarts 16 --steps 6000 --out W/search/k7.json

Every restart starts from a random grouping. The result file lists all final
groupings (best first) with their dev error counts.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

_S = None


def _init(model, dev, max_dev, vocab_limit):
    global _S
    from accord.ngram import Scorer
    _S = Scorer(model, dev, max_dev, vocab_limit)


def _neighbour(grp, k, rng):
    g = list(grp)
    sizes = [g.count(i) for i in range(k)]
    if rng.random() < 0.5:
        # move one letter (keep groups non-empty)
        while True:
            a = rng.randrange(26)
            if sizes[g[a]] > 1:
                break
        b = rng.randrange(k - 1)
        g[a] = b if b < g[a] else b + 1
    else:
        while True:
            a, b = rng.randrange(26), rng.randrange(26)
            if g[a] != g[b]:
                break
        g[a], g[b] = g[b], g[a]
    return g


def anneal(args):
    seed, k, steps, kind, t0, t1, start = args
    rng = random.Random(seed)
    if start is None:
        grp = list(range(k)) + [rng.randrange(k) for _ in range(26 - k)]
        rng.shuffle(grp)
    else:
        grp = list(start)
    known = _S.n_tok - _S.n_oov
    cur = _S.errors(grp, kind) / known
    best, best_grp = cur, grp
    for i in range(steps):
        t = t0 * (t1 / t0) ** (i / max(1, steps - 1))
        cand = _neighbour(grp, k, rng)
        e = _S.errors(cand, kind) / known
        if e <= cur or rng.random() < math.exp((cur - e) / t):
            grp, cur = cand, e
            if cur < best:
                best, best_grp = cur, grp
    return best, best_grp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--max-dev-tokens", type=int, default=300000)
    ap.add_argument("--vocab-limit", type=int, default=50000)
    ap.add_argument("--groups", type=int, default=7)
    ap.add_argument("--restarts", type=int, default=16)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--kind", default="bigram", choices=["bigram", "unigram"])
    ap.add_argument("--t0", type=float, default=0.004)
    ap.add_argument("--t1", type=float, default=0.00002)
    ap.add_argument("--start", nargs="*", help="start groupings (JSON file from an earlier run)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from accord.layout import grp_to_groups
    starts = [None] * a.restarts
    if a.start:
        prev = []
        for f in a.start:
            prev += json.load(open(f))["results"]
        prev.sort(key=lambda r: r["error"])
        from accord.layout import groups_to_grp
        starts = [groups_to_grp(r["groups"]) for r in prev[: a.restarts]]
    jobs = [(a.seed * 1000 + i, a.groups, a.steps, a.kind, a.t0, a.t1, s) for i, s in enumerate(starts)]
    t = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.model, a.dev, a.max_dev_tokens, a.vocab_limit)) as pool:
        res = []
        for best, grp in pool.imap_unordered(anneal, jobs):
            res.append({"error": best, "groups": grp_to_groups(grp, a.groups)})
            print(f"{best:.5f} {' '.join(res[-1]['groups'])}  ({time.time() - t:.0f}s)", flush=True)
    res.sort(key=lambda r: r["error"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"groups": a.groups, "kind": a.kind, "steps": a.steps, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    main()
