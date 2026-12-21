"""Press sequence -> text network.

The keyboard produces about one press per letter, so decoding is framed as
tagging: for every press the network predicts
  - which letter of the press's group was meant (letter presses only),
  - its case,
  - what follows it: nothing, a comma, an apostrophe, or apostrophe + comma
    (so "dont" -> "don't", "word" -> "word,").
Space, sentence marks and digits are typed exactly and are given as input.

The model is a small bidirectional transformer encoder. During training,
inputs are sometimes cut off at a random point so the model also works on
unfinished text while typing.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import LETTERS

# input token ids
PAD, SPACE, DOT, EXCL, QUEST = 0, 8, 9, 10, 11
DIGIT0 = 12           # 12..21 = digits 0..9
N_TOKENS = 22         # 1..7 = letter presses (index into the layout's groups + 1)
MARKS = {".": DOT, "!": EXCL, "?": QUEST}
MARK_CHARS = {v: k for k, v in MARKS.items()}
AFTER = ["", ",", "'", "',"]


class Encoder:
    """Text <-> (press ids, targets) for one layout (list of letter groups)."""

    def __init__(self, groups):
        self.groups = list(groups)
        self.press_of = {}
        for g, letters in enumerate(self.groups):
            for c in letters:
                self.press_of[c] = g + 1
        assert len(self.press_of) == 26
        # rows of non-letter tokens stay 0 (unmasked) to avoid all -inf rows (NaN)
        mask = torch.zeros((N_TOKENS, 26))
        for g, letters in enumerate(self.groups):
            mask[g + 1] = float("-inf")
            for c in letters:
                mask[g + 1, ord(c) - 97] = 0.0
        self.letter_mask = mask

    def encode(self, text):
        """Returns (ids, letter, upper, after) lists; -100 where not applicable."""
        ids, letter, upper, after = [], [], [], []
        i, n = 0, len(text)
        while i < n:
            c = text[i]
            lc = c.lower()
            if "a" <= lc <= "z":
                ids.append(self.press_of[lc]); letter.append(ord(lc) - 97)
                upper.append(int(c != lc)); after.append(0)
            elif c.isdigit():
                ids.append(DIGIT0 + int(c)); letter.append(-100); upper.append(-100); after.append(0)
            elif c in "',":
                if after:
                    after[-1] = after[-1] | (1 if c == "," else 2)
                    # apostrophe+comma is the only allowed combination order
            elif c in MARKS:
                ids.append(MARKS[c]); letter.append(-100); upper.append(-100); after.append(-100)
                if i + 1 < n and text[i + 1] == " ":
                    i += 1  # ". " is one thumb gesture
            elif c == " ":
                ids.append(SPACE); letter.append(-100); upper.append(-100); after.append(-100)
            i += 1
        after = [{0: 0, 1: 1, 2: 2, 3: 3}[a] if a >= 0 else a for a in after]
        return ids, letter, upper, after

    def presses(self, text):
        return self.encode(text)[0]

    def decode(self, ids, letter, upper, after):
        out = []
        for k, t in enumerate(ids):
            if 1 <= t <= 7:
                ch = LETTERS[letter[k]]
                out.append(ch.upper() if upper[k] else ch)
                out.append(AFTER[after[k]])
            elif DIGIT0 <= t < DIGIT0 + 10:
                out.append(str(t - DIGIT0))
                out.append(AFTER[after[k]])
            elif t == SPACE:
                out.append(" ")
            elif t in MARK_CHARS:
                out.append(MARK_CHARS[t] + " ")
        return "".join(out).rstrip(" ")


class PressModel(nn.Module):
    def __init__(self, d=256, layers=6, heads=4, ff=1024, max_len=384, dropout=0.1):
        super().__init__()
        self.config = dict(d=d, layers=layers, heads=heads, ff=ff, max_len=max_len, dropout=dropout)
        self.emb = nn.Embedding(N_TOKENS, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head_letter = nn.Linear(d, 26)
        self.head_upper = nn.Linear(d, 2)
        self.head_after = nn.Linear(d, 4)
        self.register_buffer("letter_mask", torch.zeros(N_TOKENS, 26), persistent=True)

    def set_layout(self, encoder: Encoder):
        self.letter_mask.copy_(encoder.letter_mask)

    def forward(self, ids):
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.emb(ids) + self.pos(pos)[None]
        x = self.enc(x, src_key_padding_mask=ids == PAD)
        x = self.norm(x)
        letter = self.head_letter(x) + self.letter_mask[ids]
        return letter, self.head_upper(x), self.head_after(x)


def loss_fn(model, ids, letter, upper, after):
    lg, ug, ag = model(ids)
    l1 = F.cross_entropy(lg.reshape(-1, 26), letter.reshape(-1), ignore_index=-100)
    l2 = F.cross_entropy(ug.reshape(-1, 2), upper.reshape(-1), ignore_index=-100)
    l3 = F.cross_entropy(ag.reshape(-1, 4), after.reshape(-1), ignore_index=-100)
    return l1 + 0.3 * l2 + 0.3 * l3, (l1.item(), l2.item(), l3.item())


def pad_batch(seqs, value):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (L - len(s)) for s in seqs], dtype=torch.long)


@torch.no_grad()
def predict(model, encoder, ids_list):
    """Decode a batch of press sequences into text."""
    model.eval()
    ids = pad_batch(ids_list, PAD)
    lg, ug, ag = model(ids)
    L, U, A = lg.argmax(-1), ug.argmax(-1), ag.argmax(-1)
    out = []
    for b, s in enumerate(ids_list):
        n = len(s)
        out.append(encoder.decode(s, L[b, :n].tolist(), U[b, :n].tolist(), A[b, :n].tolist()))
    return out


@torch.no_grad()
def word_candidates(model, encoder, ids, start, end, k=3, beam=16):
    """Top-k spellings (lower case letters) for the word at presses [start, end)."""
    model.eval()
    lg, _, _ = model(torch.tensor([ids]))
    logp = lg[0, start:end].log_softmax(-1)
    beams = [("", 0.0)]
    for j in range(end - start):
        allowed = encoder.groups[ids[start + j] - 1]
        nb = [(s + c, sc + logp[j, ord(c) - 97].item()) for s, sc in beams for c in allowed]
        nb.sort(key=lambda x: -x[1])
        beams = nb[:beam]
    return [s for s, _ in beams[:k]]


def save_model(path, model, groups, extra=None):
    torch.save({"config": model.config, "groups": list(groups), "state": model.state_dict(),
                **(extra or {})}, path)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PressModel(**ck["config"])
    m.load_state_dict(ck["state"])
    enc = Encoder(ck["groups"])
    m.eval()
    return m, enc, ck
