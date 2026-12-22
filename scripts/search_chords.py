"""Find the exact layout: one chord of five keys (thumb + four fingers) per letter.

  python scripts/search_chords.py W/corpus layouts/chords26.json trainer/chords.json

Fixed: thumb alone = space, all five keys = backspace.
Digits (number mode) use the ten chords of neighbouring fingers without the
thumb, as in the 7-press layout. Comma, Enter and the number key must
work in number mode too, so they may not use those ten chords.
Simulated annealing puts the 26 letters and these three keys on the other 29
chords, minimising
    effort of each chord  x  how often it is used
  + REUSE per finger that two consecutive, different chords share.
The efforts are assumptions (no timing data yet), like PRESS_COST in layout.py.
"""
import collections
import json
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from accord.text import LETTERS  # noqa: E402

KEYS = ["T", "I", "M", "R", "P"]
BIT = {"I": 1, "M": 2, "R": 4, "P": 8, "T": 16}
FINGER_EFFORT = {"I": 1.0, "M": 1.0, "R": 1.15, "P": 1.3, "I+M": 1.3, "M+R": 1.4, "R+P": 1.8,
                 "I+M+R": 1.6, "M+R+P": 1.9, "I+M+R+P": 1.6,                      # neighbours
                 "I+P": 2.6, "I+R": 2.8, "I+M+P": 2.9, "M+P": 3.0, "I+R+P": 3.1}  # skip a finger
THUMB = 0.5
REUSE = 0.15
RUNS = ["I", "M", "R", "P", "I+M", "M+R", "R+P", "I+M+R", "M+R+P", "I+M+R+P"]
SPACE, BACKSPACE = "T", "T+I+M+R+P"
MIX = {"web": 0.38, "reddit": 0.25, "subs": 0.15, "email": 0.08, "blog": 0.14}
# number mode, most useful first; the apostrophe goes straight back to letters
SYMBOLS = ["'", ".", ":", "-", "/", "(", ")", "@", "%", "$", "€", "+", "&", "=", "*", "#"]


def mask(chord):
    return sum(BIT[k] for k in chord.split("+"))


def keys_of(text, number="NUM"):
    """The keys typed for a text line (space " ", letters, comma, number key, Enter)."""
    out, digits, start = [], False, True
    for i, c in enumerate(text):
        if c.isalpha():
            if digits:
                out.append(number)
                digits = False
            elif c.isupper() and not start:
                out += [number, number]
            out.append(c.lower())
            start = False
        elif c.isdigit():
            if not digits:
                out.append(number)
            digits, start = True, False
            out.append(None)
        elif c == ",":
            out.append(c)
        elif c == "'":
            out += [None] if digits else [number, None]
            digits = False
        elif c in ".!?":
            out += [" "] * (".!?".index(c) + 2)
            digits, start = False, True
        elif c == " ":
            if i and text[i - 1] not in ".!?":
                out.append(" ")
            digits = False
    return out + ["ENTER"]


@njit(cache=True)
def anneal(uni, big, eff, share, allowed, perm, steps, t0, t1, seed):
    np.random.seed(seed)
    n = len(perm)
    m = big.shape[0]

    def cost(p):
        c = 0.0
        for a in range(m):
            c += uni[a] * eff[p[a]]
            for b in range(m):
                c += big[a, b] * share[p[a], p[b]]
        return c
    cur = cost(perm)
    best, bestp = cur, perm.copy()
    for s in range(steps):
        t = t0 * (t1 / t0) ** (s / steps)
        i, j = np.random.randint(1, n), np.random.randint(1, n)   # 0 = space, fixed
        if i == j or not allowed[i, perm[j]] or not allowed[j, perm[i]]:
            continue
        d = uni[i] * (eff[perm[j]] - eff[perm[i]]) + uni[j] * (eff[perm[i]] - eff[perm[j]])
        for q in (0, 1):
            sign = -1.0 if q == 0 else 1.0
            for b in range(m):
                d += sign * (big[i, b] * share[perm[i], perm[b]] + big[j, b] * share[perm[j], perm[b]])
                if b != i and b != j:
                    d += sign * (big[b, i] * share[perm[b], perm[i]] + big[b, j] * share[perm[b], perm[j]])
            if q == 0:
                perm[i], perm[j] = perm[j], perm[i]
        if d <= 0 or np.random.random() < np.exp(-d / t):
            cur += d
            if cur < best - 1e-12:
                best, bestp = cur, perm.copy()
        else:
            perm[i], perm[j] = perm[j], perm[i]
    return cost(bestp), bestp


def main(corpus, out, trainer_out):
    symbols = [" "] + list(LETTERS) + [",", "ENTER", "NUM"]
    idx = {s: i for i, s in enumerate(symbols)}
    n = len(symbols)
    uni, big, letters_typed = np.zeros(n), np.zeros((n, n)), 0
    for src, w in MIX.items():
        u, b = collections.Counter(), collections.Counter()
        with open(os.path.join(corpus, f"{src}.train.txt")) as f:
            for line in f.read(4_000_000).split("\n")[:-1]:
                k = keys_of(line)
                u.update(k)
                b.update(zip(k, k[1:]))
        tot = sum(u.values())
        for s, c in u.items():
            if s is not None:
                uni[idx[s]] += w * c / tot
        for (x, y), c in b.items():
            if x is not None and y is not None:
                big[idx[x], idx[y]] += w * c / tot

    effort = {}
    for c, e in FINGER_EFFORT.items():
        effort[c] = e
        effort["T+" + c] = round(e + THUMB, 2)
    effort[SPACE] = 0.9
    chords = [SPACE] + sorted((c for c in effort if c not in (SPACE, BACKSPACE)), key=lambda c: effort[c])
    assert len(chords) == n
    eff = np.array([effort[c] for c in chords])
    share = np.array([[0.0 if a == b else REUSE * bin(mask(a) & mask(b)).count("1") for b in chords] for a in chords])
    allowed = np.ones((n, n), dtype=np.bool_)
    for s in (",", "ENTER", "NUM"):
        for j, c in enumerate(chords):
            allowed[idx[s], j] = c not in RUNS
    # start: letters by frequency on the easy chords, the special keys on allowed ones
    free = list(range(1, n))
    start = np.zeros(n, dtype=np.int64)
    for s in sorted([",", "ENTER", "NUM"], key=lambda s: -uni[idx[s]]):
        j = [j for j in free if allowed[idx[s], j]][-1]
        start[idx[s]] = j
        free.remove(j)
    for s in sorted(LETTERS, key=lambda s: -uni[idx[s]]):
        start[idx[s]] = free.pop(0)
    runs = [anneal(uni, big, eff, share, allowed, start.copy(), 3_000_000, 0.01, 1e-6, seed) for seed in range(12)]
    runs.sort(key=lambda r: r[0])
    print("cost of the 12 restarts:", [round(r[0], 5) for r in runs])
    perm = runs[0][1]
    if os.path.exists(out):   # don't make people relearn chords for nothing
        old = json.load(open(out))
        k = old["keys"]
        now = {**old["letters"], " ": k["space"], ",": k["comma"], "ENTER": k["enter"], "NUM": k["number"]}
        p = np.array([chords.index(now[s]) for s in symbols])
        c = anneal(uni, big, eff, share, allowed, p, 0, 1.0, 1.0, 0)[0]
        print(f"existing layout: {c:.5f}")
        if c < 1.001 * runs[0][0]:
            print("kept, it is within 0.1% of the best")
            perm = p
    chord = {s: chords[perm[idx[s]]] for s in symbols}

    lu = np.array([uni[idx[c]] for c in LETTERS])
    lu = lu / lu.sum()
    le = float(sum(p * effort[chord[c]] for p, c in zip(lu, LETTERS)))
    easy7 = float(sum(p for p, c in zip(lu, LETTERS) if chord[c] in RUNS[:7]))
    skip = {c for c in effort if c.replace("T+", "") in ("I+P", "I+R", "I+M+P", "M+P", "I+R+P")}
    hard = float(sum(p for p, c in zip(lu, LETTERS) if chord[c] in skip))
    thumb = float(sum(p for p, c in zip(lu, LETTERS) if "T" in chord[c]))
    special = {chord[","], chord["ENTER"], chord["NUM"], SPACE, BACKSPACE}
    left = sorted((c for c in effort if c not in special and c not in RUNS), key=lambda c: effort[c])
    assert len(left) == len(SYMBOLS)
    res = {
        "name": "chords26",
        "letters": {c: chord[c] for c in LETTERS},
        "keys": {"space": SPACE, "comma": chord[","], "enter": chord["ENTER"], "number": chord["NUM"], "backspace": BACKSPACE},
        "digits": {str((i + 1) % 10): r for i, r in enumerate(RUNS)},
        "symbols": dict(zip(SYMBOLS, left)),
        "thumb_taps": {"1": " ", "2": ". ", "3": "! ", "4": "? "},
        "stats": {"mean_letter_effort": round(le, 3), "share_on_the_7_easiest": round(easy7, 3),
                  "share_skipping_a_finger": round(hard, 3), "share_with_thumb": round(thumb, 3)},
    }
    used = [*res["letters"].values(), *res["keys"].values()]
    assert len(set(used)) == 31
    for p in (out, trainer_out):
        json.dump(res, open(p, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("frequency:", " ".join(f"{s}:{100 * uni[idx[s]]:.2f}" for s in sorted(symbols, key=lambda s: -uni[idx[s]])))


if __name__ == "__main__":
    main(*sys.argv[1:4])
