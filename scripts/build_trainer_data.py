"""Write the data files of the web trainer (trainer/).

Usage: python scripts/build_trainer_data.py W/ngram.npz W/corpus layouts/accord.json trainer

  trainer/layout.json     letter groups + editing runs + digit map
  trainer/words.json      the 30k most frequent words with counts (word-list decoder,
                       word drills, collision drills)
  trainer/sentences.json  short practice sentences from the dev split (never test text)
"""
import json
import os
import random
import re
import sys

import numpy as np

RUNS = ["I", "M", "R", "P", "I+M", "M+R", "R+P", "I+M+R", "M+R+P", "I+M+R+P"]


def main(ngram, corpus, layout_path, out):
    os.makedirs(out, exist_ok=True)
    lay = json.load(open(layout_path))
    layout = {
        "name": lay["name"],
        "letters": lay["presses"],
        "editing": {"I+M+R": "next", "M+R+P": "enter", "I+M+R+P": "backspace"},
        "digits": {r: str((i + 1) % 10) for i, r in enumerate(RUNS)},
        "thumb_taps": {"1": " ", "2": ". ", "3": "! ", "4": "? "},
    }
    json.dump(layout, open(os.path.join(out, "layout.json"), "w"), indent=2)

    z = np.load(ngram)
    vocab = [str(w) for w in z["vocab"]]
    uni = z["uni"]
    words = [(w, int(c)) for w, c in zip(vocab, uni) if not w.startswith("<")][:30000]
    # drop single letters other than a / i (mostly noise from initials)
    words = [(w, c) for w, c in words if len(w) > 1 or w in ("a", "i")]
    json.dump({"words": [w for w, _ in words], "counts": [c for _, c in words]},
              open(os.path.join(out, "words.json"), "w"), separators=(",", ":"))

    common = set(w for w, _ in words[:15000])
    rng = random.Random(0)
    plain, marks, digits = [], [], []
    for src in ("reddit", "subs", "email", "blog", "web"):
        for line in open(os.path.join(corpus, f"{src}.dev.txt")):
            for s in re.split(r"(?<=[.!?]) ", line.strip()):
                if not (15 <= len(s) <= 70) or s[-1] not in ".!?":
                    continue
                ws = re.sub(r"[^a-z ]", "", s.lower()).split()
                if any(c.isdigit() for c in s):
                    if len(digits) < 400 and all(w in common for w in ws):
                        digits.append(s)
                    continue
                if len(ws) < 3 or not all(w in common for w in ws):
                    continue
                (marks if s[-1] in "!?" else plain).append(s)
    for lst in (plain, marks, digits):
        rng.shuffle(lst)
    json.dump({"sentences": plain[:1500], "marks": marks[:500], "digits": digits[:300]},
              open(os.path.join(out, "sentences.json"), "w"), indent=0)
    print(len(words), len(plain), len(marks), len(digits))


if __name__ == "__main__":
    main(*sys.argv[1:5])
