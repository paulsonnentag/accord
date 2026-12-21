"""Try the keyboard without the hardware.

  python -m accord.try_it                 # simulate: type normal text, see what
                                          # the controller would produce
  python -m accord.try_it --presses       # type finger presses on a normal keyboard
  python -m accord.try_it --words my_words.txt   # with custom words (one per line)

Press mode keys (one line = what you typed; Enter decodes):
  j k l ;      index, middle, ring, pinky
  u i o        index+middle, middle+ring, ring+pinky
  space        thumb tap (space)
  . ! ?        thumb 2 / 3 / 4 taps (sentence end)
  0-9          digits (thumb held + finger run)
"""
import argparse
import os
import sys

from .model import load_model, predict, word_candidates
from .userwords import UserWords

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "..", "models", "accord.pt")
KEYS = {"j": "I", "k": "M", "l": "R", ";": "P", "u": "I+M", "i": "M+R", "o": "R+P"}


def presses_from_keys(line, enc, layout):
    from .model import SPACE, MARKS, DIGIT0
    press_index = {p: i + 1 for i, p in enumerate(layout["presses"])}
    ids = []
    for ch in line:
        if ch in KEYS:
            ids.append(press_index[KEYS[ch]])
        elif ch == " ":
            ids.append(SPACE)
        elif ch in MARKS:
            ids.append(MARKS[ch])
        elif ch.isdigit():
            ids.append(DIGIT0 + int(ch))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--presses", action="store_true")
    ap.add_argument("--words", help="file with custom words, one per line")
    ap.add_argument("--bonus", type=float, default=4.0, help="how strongly custom words are preferred")
    a = ap.parse_args()
    model, enc, ck = load_model(a.model)
    layout = ck["layout"]
    user = UserWords.from_file(enc, a.words, a.bonus) if a.words else None
    print("Layout:", "  ".join(f"{p}={g}" for p, g in layout["presses"].items()))
    print("Type a line and press Enter (Ctrl-D to quit).")
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line:
            continue
        if a.presses:
            ids = presses_from_keys(line, enc, layout)
        else:
            ids = enc.presses(line)
            names = list(layout["presses"])
            shown = []
            for t in ids:
                shown.append(names[t - 1] if 1 <= t <= 7 else "_")
            print("presses:", " ".join(shown))
        if not ids:
            continue
        out = user.decode(model, ids) if user else predict(model, enc, [ids])[0]
        print("decoded:", out)
        # alternatives for the last word (what "next candidate" cycles through)
        end = len(ids)
        while end > 0 and not (1 <= ids[end - 1] <= 7):
            end -= 1
        start = end
        while start > 0 and 1 <= ids[start - 1] <= 7:
            start -= 1
        if end > start:
            cands = word_candidates(model, enc, ids, start, end, k=4)
            if user:
                cands = [w.lower() for w in user.candidates(ids, start, end)] + cands
                cands = list(dict.fromkeys(cands))[:5]
            print("last word candidates:", ", ".join(cands))


if __name__ == "__main__":
    main()
