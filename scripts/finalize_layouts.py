"""Turn search results into layout files and a comparison table.

For each grouping, the busiest group goes on the cheapest press (see
accord/layout.py for the assumed press costs). Every layout is re-scored on
more dev text with the full 80k word list.

Usage: python scripts/finalize_layouts.py W/corpus W/ngram.npz W/search layouts results/layouts.json
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from accord.layout import PRESS_COST, PRESSES, assign_presses, groups_to_grp, mapping_groups, save  # noqa: E402
from accord.ngram import Scorer  # noqa: E402


def letter_freq(paths):
    c = collections.Counter()
    for p in paths:
        with open(p) as f:
            for line in f:
                c.update(ch for ch in line.lower() if "a" <= ch <= "z")
    tot = sum(c.values())
    return {k: v / tot for k, v in c.items()}


def stats(mapping, freq, S):
    groups = mapping_groups(mapping)
    grp = groups_to_grp(groups)
    load = {p: round(sum(freq[c] for c in g), 4) for p, g in mapping.items()}
    uni = S.accuracy(grp, "unigram")
    bi = S.accuracy(grp, "bigram")
    return {
        "unigram_known": round(uni[0], 5),
        "bigram_known": round(bi[0], 5),
        "bigram_all": round(bi[1], 5),
        "load": load,
        "single_press_share": round(sum(load.get(p, 0) for p in ("I", "M", "R", "P")), 4),
        "effort": round(sum(load[p] * PRESS_COST[p] for p in load), 4),
        "confusions": [[a, b, n] for (a, b), n in S.confusions(grp, 15)],
    }


def main(corpus, ngram, search_dir, layout_dir, out):
    os.makedirs(layout_dir, exist_ok=True)
    dev = sorted(glob.glob(os.path.join(corpus, "*.dev.txt")))
    freq = letter_freq(dev)
    S = Scorer(ngram, dev, 400000)
    rows = []

    def add(name, groups, note):
        mapping = assign_presses(groups, freq)
        st = stats(mapping, freq, S)
        rows.append({"name": name, "note": note, "presses": {p: mapping[p] for p in PRESSES if p in mapping}, **st})
        save(os.path.join(layout_dir, f"{name}.json"), name, mapping,
             {"note": note, "dev_word_accuracy_bigram": st["bigram_known"]})
        print(name, st["unigram_known"], st["bigram_known"], st["single_press_share"], mapping, flush=True)

    add("previous", ["biks", "egm", "htv", "cloqx", "adfj", "nuw", "pryz"], "layout from the earlier short optimisation run")
    for k in (7,):
        f = os.path.join(search_dir, f"bi{k}.json")
        if not os.path.exists(f):
            continue
        res = json.load(open(f))["results"]
        add(f"best{k}", res[0]["groups"], f"best of the {k}-group search")
        # a few distinct runner-ups for 7 groups
        if k == 7:
            for i, r in enumerate(res[1:3], 2):
                add(f"best7_alt{i}", r["groups"], "runner-up of the 7-group search")
    f = os.path.join(search_dir, "alpha7.json")
    if os.path.exists(f):
        add("alpha7", json.load(open(f))["results"][0]["groups"], "best alphabetical 7-group layout (easy to learn)")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"letter_freq": freq, "dev_tokens": S.n_tok, "dev_oov": S.n_oov, "layouts": rows}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:6])
