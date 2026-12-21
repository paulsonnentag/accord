"""Exhaustive search over *alphabetical* layouts (groups are runs of the
alphabet, like abc / def on a phone keypad), which are easy to learn.

All C(25, k-1) ways to cut the alphabet into k runs are scored with the
unigram scorer; the best ones are re-scored with the bigram scorer.

Usage: python scripts/search_alphabetical.py --model W/ngram.npz \
          --dev W/corpus/*.dev.txt --groups 7 --out W/search/alpha7.json
"""
import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from accord.text import LETTERS  # noqa: E402

_S = None


def _init(model, dev, max_dev):
    global _S
    from accord.ngram import Scorer
    _S = Scorer(model, dev, max_dev, 50000)


def _groups(cuts):
    b = (0,) + cuts + (26,)
    return [LETTERS[b[i]:b[i + 1]] for i in range(len(b) - 1)]


def _grp(cuts):
    b = (0,) + cuts + (26,)
    g = []
    for i in range(len(b) - 1):
        g += [i] * (b[i + 1] - b[i])
    return g


def _score_chunk(chunk):
    return [(_S.errors(_grp(c), "unigram"), c) for c in chunk]


def _rescore(c):
    known = _S.n_tok - _S.n_oov
    return _S.errors(_grp(c), "bigram") / known, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--max-dev-tokens", type=int, default=300000)
    ap.add_argument("--groups", type=int, default=7)
    ap.add_argument("--rescore", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allc = list(itertools.combinations(range(1, 26), a.groups - 1))
    chunks = [allc[i:i + 2000] for i in range(0, len(allc), 2000)]
    with Pool(4, initializer=_init, initargs=(a.model, a.dev, a.max_dev_tokens)) as pool:
        res = [r for ch in pool.imap_unordered(_score_chunk, chunks) for r in ch]
        res.sort()
        top = [c for _, c in res[: a.rescore]]
        bi = sorted(pool.map(_rescore, top))
    out = [{"error": e, "groups": _groups(c)} for e, c in bi]
    for r in out[:5]:
        print(f"{r['error']:.5f} {' '.join(r['groups'])}")
    json.dump({"groups": a.groups, "kind": "bigram", "alphabetical": True, "results": out},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    main()
