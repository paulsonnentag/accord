"""Custom words (names, jargon) without retraining the network.

The network gives a probability for every letter of every press, so any
spelling that fits the presses can be scored. For each typed word whose press
code matches a word from the user's list, the user word's score plus a bonus
is compared with the network's own best spelling; the user word wins if it is
not much less likely. The user word's capitalisation is used as written.

    words = UserWords(encoder, ["Sonnentag", "Accord", "Kubernetes"])
    text = words.decode(model, ids)
"""
import collections

import torch

from .model import PAD, pad_batch


class UserWords:
    def __init__(self, encoder, words, bonus=4.0):
        """bonus: log-probability head start of a user word (in nats)."""
        self.enc = encoder
        self.bonus = bonus
        self.by_code = collections.defaultdict(list)
        for w in words:
            w = w.strip()
            letters = [c for c in w if c.isalpha()]
            if not letters or not all("a" <= c.lower() <= "z" for c in letters):
                continue
            code = tuple(encoder.press_of[c.lower()] for c in letters)
            self.by_code[code].append(w)

    @classmethod
    def from_file(cls, encoder, path, bonus=4.0):
        with open(path) as f:
            return cls(encoder, [l for l in f if l.strip() and not l.startswith("#")], bonus)

    def candidates(self, ids, start, end):
        """User words matching the letter presses ids[start:end]."""
        code = tuple(t for t in ids[start:end] if 1 <= t <= 7)
        return self.by_code.get(code, [])

    @torch.no_grad()
    def decode(self, model, ids):
        model.eval()
        lg, ug, ag = model(pad_batch([ids], PAD))
        lp = lg[0].log_softmax(-1)
        L = lg[0].argmax(-1).tolist()
        U = ug[0].argmax(-1).tolist()
        A = ag[0].argmax(-1).tolist()
        # word spans: runs of letter presses
        i, n = 0, len(ids)
        while i < n:
            if not (1 <= ids[i] <= 7):
                i += 1
                continue
            j = i
            while j < n and 1 <= ids[j] <= 7:
                j += 1
            cands = self.candidates(ids, i, j)
            if cands:
                best = sum(lp[k].max().item() for k in range(i, j))
                scored = []
                for w in cands:
                    letters = [c for c in w if c.isalpha()]
                    s = sum(lp[i + k, ord(c.lower()) - 97].item() for k, c in enumerate(letters))
                    scored.append((s, letters))
                s, letters = max(scored, key=lambda x: x[0])
                if s + self.bonus >= best:
                    for k, c in enumerate(letters):
                        L[i + k] = ord(c.lower()) - 97
                        U[i + k] = int(c.isupper())
            i = j
        return self.enc.decode(ids, L, U, A)
