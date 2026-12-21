"""Text normalisation and press encoding shared by all scripts.

The target text alphabet is what the keyboard can produce:
  letters a-z / A-Z, digits, space, comma, apostrophe, and the sentence
  marks . ! ? (always followed by a space or end of text).
"""
import re
import unicodedata

LETTERS = "abcdefghijklmnopqrstuvwxyz"

_TRANS = {
    "\u2018": "'", "\u2019": "'", "\u02bc": "'", "`": "'", "\u00b4": "'",
    "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2026": "...",
    "\u00a0": " ",
}
_DROP = re.compile(r'["()\[\]*_~#]')
_HYPHEN_IN_WORD = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")
_MARK_RUN = re.compile(r"([!?])[!?]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
# a clean sentence: words separated by single spaces, optional comma after a
# word, ending in one sentence mark (or nothing, only allowed at segment end)
_WORD = r"(?:[A-Za-z0-9]+(?:'[A-Za-z]+)*'?)"
_SENT_OK = re.compile(rf"^{_WORD},?(?: {_WORD},?)*[.!?]?$")


def ascii_fold(s: str) -> str:
    s = "".join(_TRANS.get(c, c) for c in s)
    s = unicodedata.normalize("NFKD", s)
    return s.encode("ascii", "ignore").decode("ascii")


def clean_paragraph(par: str):
    """Return a list of clean sentences (possibly empty) for a paragraph.

    Sentences that contain anything the keyboard cannot type are dropped and
    break the paragraph (we return runs of consecutive clean sentences).
    """
    s = ascii_fold(par)
    s = _DROP.sub("", s)
    s = _HYPHEN_IN_WORD.sub(" ", s)
    s = _MARK_RUN.sub(r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return []
    runs, cur = [], []
    sents = _SENT_SPLIT.split(s)
    for i, sent in enumerate(sents):
        sent = sent.strip()
        ok = bool(_SENT_OK.match(sent)) and len(sent) >= 2
        if ok and sent[-1] not in ".!?" and i != len(sents) - 1:
            ok = False
        if ok:
            letters = [c for c in sent if c.isalpha()]
            if not letters:
                ok = False
            elif sum(c.isupper() for c in letters) > 0.4 * len(letters) and len(letters) > 4:
                ok = False  # shouting / headings
        if ok:
            # the thumb mark capitalises the next word: make that deterministic
            if sent[0].isalpha():
                sent = sent[0].upper() + sent[1:]
            cur.append(sent)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def letters_only(word: str) -> str:
    """The letters a user actually presses for a word (lower case)."""
    return "".join(c for c in word.lower() if "a" <= c <= "z")


def word_tokens(text: str):
    """Lower-case letter-only words of a text (digits / marks removed)."""
    out = []
    for w in text.split(" "):
        lw = letters_only(w)
        if lw:
            out.append(lw)
    return out
