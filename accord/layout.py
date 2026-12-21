"""Layouts: letter groups and their assignment to finger presses."""
import json

from .text import LETTERS

# The 7 letter presses, from cheapest to most expensive (assumed effort).
# Singles before pairs; index/middle before ring/pinky; ring+pinky last.
PRESSES = ["I", "M", "R", "P", "I+M", "M+R", "R+P"]
PRESS_COST = {"I": 1.0, "M": 1.0, "R": 1.15, "P": 1.3, "I+M": 1.3, "M+R": 1.4, "R+P": 1.8}
PRESS_ORDER = sorted(PRESSES, key=lambda p: (PRESS_COST[p], PRESSES.index(p)))


def groups_to_grp(groups):
    """List of letter strings -> array letter index -> group index."""
    grp = [-1] * 26
    for g, letters in enumerate(groups):
        for c in letters:
            grp[ord(c) - 97] = g
    assert all(x >= 0 for x in grp), "every letter needs a group"
    return grp


def grp_to_groups(grp, k=None):
    k = k or max(grp) + 1
    return ["".join(c for i, c in enumerate(LETTERS) if grp[i] == g) for g in range(k)]


def assign_presses(groups, letter_freq):
    """Give the busiest group the cheapest press (optimal for a linear cost)."""
    load = [sum(letter_freq.get(c, 0) for c in g) for g in groups]
    ranked = sorted(range(len(groups)), key=lambda i: -load[i])
    presses = PRESS_ORDER if len(groups) == 7 else [p for p in PRESS_ORDER if p != "R+P"][: len(groups)]
    return {presses[j]: groups[i] for j, i in enumerate(ranked)}


def save(path, name, mapping, extra=None):
    d = {"name": name, "presses": {p: mapping[p] for p in PRESSES if p in mapping}}
    if extra:
        d.update(extra)
    with open(path, "w") as f:
        json.dump(d, f, indent=2)
        f.write("\n")


def load(path):
    with open(path) as f:
        d = json.load(f)
    return d


def mapping_groups(mapping):
    return [mapping[p] for p in PRESSES if p in mapping]
