# accord

A one-hand chord keyboard: a grip held in the fist, one key under each finger
and one under the thumb. You type a word by pressing one finger key (or two
neighbouring keys together) per letter. Every press stands for a small group
of letters, and a language model works out from the context which word you
meant, much like predictive text on old phone keypads, but using the whole
sentence.

## The keys

```
  I = index   M = middle   R = ring   P = pinky   T = thumb
```

Your fingers never move between keys. A press counts when you let go, and
keys held down together count as one press.

## Typing letters

Each letter is one press. Seven presses carry letters:

| Press | Fingers | Letters |
|-------|---------|---------|
| I     | index                | **a h t** |
| M     | middle               | **e g m x** |
| R     | ring                 | **f i p v y z** |
| P     | pinky                | **c d o** |
| I+M   | index + middle       | **b l n** |
| M+R   | middle + ring        | **k s u** |
| R+P   | ring + pinky         | **j q r w** |

For example, *the* is `I I M`, and *you* is `R P M+R`.

Just press the group of each letter. You never pick the letter itself. A small
language model chooses it from the surrounding words, and may rewrite earlier
words as you type more. It also adds capitals, apostrophes (`dont` becomes
*don't*) and many commas. Words that are in no word list, such as names, can
still be typed, but come out right less often (about 7 in 10).

About 69% of all typing is single-finger presses. The weakest combination,
ring + pinky, carries only 8%.

## Space, sentence ends and digits (thumb)

Tap the thumb with no finger pressed:

| Thumb taps | Result |
|------------|--------|
| 1 | space |
| 2 | `. ` |
| 3 | `! ` |
| 4 | `? ` |

Each extra tap replaces the previous mark. After `.`, `!` or `?` the next
word starts with a capital.

**Digits:** hold the thumb and press a finger run:

| I | M | R | P | I+M | M+R | R+P | I+M+R | M+R+P | I+M+R+P |
|---|---|---|---|-----|-----|-----|-------|-------|---------|
| 1 | 2 | 3 | 4 | 5   | 6   | 7   | 8     | 9     | 0       |

Keep the thumb down to type several digits. Letting go of the thumb after
digits does not add a space.

## Editing

| Press | Action |
|-------|--------|
| I+M+R+P (squeeze all four) | backspace |
| I+M+R | next suggestion for the last word |
| M+R+P | Enter |

If a word comes out wrong, for example *look* instead of *book* (both are
`I+M P P M+R`), press I+M+R to step through the alternatives.

## How well it works

Measured on held-out English text (web pages, Reddit comments, film subtitles,
emails and blogs): see [REPORT.md](REPORT.md) for the full numbers, the
layout search and the remaining word confusions.

## Your own words

Names and special words can be added to a word list (one per line) without
retraining. The decoder then prefers them whenever they match what you
pressed:

```
python -m accord.try_it --words my_words.txt
```

## Learn it: the trainer

**https://paulsonnentag.github.io/accord/** teaches the presses a few letters
at a time:

- Level 1 starts with the four most frequent letters (e t o a). Each level
  adds two more, in order of how often they're used.
- You practise real words made only of the letters you already know.
- A level passes at 95% of presses right the first time, and that unlocks the
  next one. The last level is whole sentences.
- New letters are shown once, when a level starts. While you type, the press
  is shown only after a mistake.
- The Stats page shows your speed, accuracy and your weakest letters.

The **Sheet** tab shows all presses on one page, for the mode you're in. It
can be printed.

It runs on a phone held like the grip (four touch pads under your fingertips)
or on a computer keyboard (J K L ; for the right hand, F D S A for the left).
For now it covers letters only: spaces and punctuation are skipped for you.

### The second mode: 26 chords

The trainer also teaches an exact alternative to the 7 presses: all five keys,
with **one chord for every letter**. Nothing has to be guessed, so names and
codes come out exactly as typed, but there is more to learn and the presses
are harder. T is the thumb.

| | | | | | | |
|---|---|---|---|---|---|---|
| **a** P | **b** I+R | **c** M+R+P | **d** R+P | **e** I | **f** T+M+R+P | **g** T+R+P |
| **h** T+R | **i** T+I | **j** T+I+R | **k** I+R+P | **l** I+M+R | **m** T+M+R | **n** I+M |
| **o** R | **p** I+P | **q** T+I+R+P | **r** T+M | **s** M+R | **t** M | **u** T+P |
| **v** M+P | **w** T+I+M+R | **x** T+M+P | **y** I+M+R+P | **z** T+I+M+P | | |

- **Space and sentence ends** are thumb taps, as above.
- **Comma** I+M+P, **Enter** T+I+P, **backspace** all five keys.
- **123** (T+I+M) switches to numbers. The digits are the finger runs from the
  table above, without the thumb. A space ends number mode; before a letter,
  as in *3pm*, press 123 again.
- **Symbols** are chords in number mode; see the Sheet tab.
- **Apostrophe:** press 123, then T+I. That takes you straight back to letters.
- **Capitals:** automatic after a sentence end, otherwise press 123 twice
  before the letter.

After the eleven letter levels come levels for marks, numbers, symbols and
whole sentences. Progress and statistics are kept separately for each mode. On
a phone the thumb pad is on the opposite edge; on a computer the thumb is the
space bar. Many keyboards can't register four or five keys at once, so the
phone is the better choice here.

## Try it on a normal keyboard

You don't need the hardware to try the decoder either:

```
pip install -r requirements.txt   # torch: see requirements.txt
python -m accord.try_it --llm 360m  # type normal English; see the presses and
                                  # what the keyboard would decode
                                  # (135m: smaller and faster; without --llm:
                                  # our own network, less accurate)
python -m accord.try_it --llm 360m --presses  # type the presses yourself:
                                  #   j k l ;  = index middle ring pinky
                                  #   u i o    = I+M  M+R  R+P
                                  #   space . ! ?  and digits as usual
```

After each line it shows the decoded text and the alternatives for the last
word.

## Files

| Path | What it is |
|------|------------|
| `layouts/accord.json` | the layout above |
| `layouts/chords26.json` | the 26-chord layout |
| `models/accord.pt` | our own network (PyTorch) |
| `accord/` | language-model decoder, network, word list support, try-it tool |
| `scripts/` | corpus preparation, layout search, training, evaluation |
| `REPORT.md` | how the layout was chosen and how well it decodes |

To rebuild everything from scratch (downloads ~4.5 GB of text and takes several
hours on a CPU):

```
scripts/setup.sh work        # dependencies + raw corpora
scripts/reproduce.sh work    # corpus, layout search, training, evaluation
```
