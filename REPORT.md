# Report: letter layout and decoder

_December 2026. All numbers can be regenerated with `scripts/setup.sh` and
`scripts/reproduce.sh` (see the end of this report)._

## Result

**Chosen layout** (`layouts/accord.json`):

| Press | I | M | R | P | I+M | M+R | R+P |
|---|---|---|---|---|---|---|---|
| Letters | a h t | e g m x | f i p v y z | c d o | b l n | k s u | j q r w |
| Share of typing | 22.3% | 16.8% | 15.1% | 14.6% | 12.6% | 10.6% | 8.1% |

- 68.8% of all letters are single-finger presses. Ring + pinky, the weakest
  pair, carries the least: 8.1%.
- The five vowels are on five different presses.
- With a word-bigram decoder it gets **98.68% of known words** right on mixed
  English dev text, against 98.55% for the previous layout (9% fewer errors).
  The best layout found by accuracy alone scores 98.71%, a difference within
  measurement noise. It puts more load on ring + pinky, though.
- The remaining confusions are pairs of real words with the same presses:
  *dr/or*, *book/look*, *cut/out*, *met/get*, *haha/that*.

**Decoder** (test set, 213k words from five sources, Brown not included, `results/final_test.json`):

| Decoder | Words right | Known words | Unknown words |
|---|---|---|---|
| Dictionary + word bigrams | **97.4%** | **98.4%** | 0% |
| Network + word list | 90.1% | 91.0% | 10.3% |
| Network alone | 87.7% | 88.5% | 10.4% |

Our own network, trained for only 2.5 hours on a CPU, is clearly worse than the
dictionary (section 4). A **pretrained small language model**, restricted to
texts that fit the presses, beats both without any training (section 5). It was
tested on a smaller sample (4,642 words), with all decoders on the same text:

| Decoder | Words right | Known words | Unknown words | Case, commas and apostrophes right too |
|---|---|---|---|---|
| SmolLM2-360M | **98.0%** | **98.4%** | **70.7%** | **91.5%** |
| SmolLM2-135M | 97.4% | 98.1% | 53.7% | 91.2% |
| Dictionary + word bigrams | 96.4% | 98.1% | 0% | 76.6% |
| Our network | 87.0% | 88.4% | 8.5% | 80.7% |

## 1. Corpus

The layout should suit what people type on a phone-like device: messages,
notes and emails, not newspaper or encyclopaedia text. So the corpus mixes
five sources from the Hugging Face hub:

| Source | Dataset | Training text |
|---|---|---|
| web | FineWeb, sample-10BT, first shard | 160 M characters |
| reddit | REDDIT_comments: relationship_advice, tifu, socialskills, personalfinance, travel, gaming | 110 M |
| subs | OpenSubtitles (cleaned), first shard | 60 M |
| email | Enron emails, sent mail only | 10 M |
| blog | Blog Authorship Corpus | 60 M |
| brown | Brown corpus (test only, for comparison with older results) | – |

Cleaning (`accord/text.py`, `scripts/prepare_corpus.py`):
- Text is reduced to what the keyboard can type: letters, digits, spaces,
  commas, apostrophes and `. ! ?`.
- Curly quotes and accents are folded to plain ASCII. Hyphenated words are
  split into two words. Parentheses and quote marks are dropped.
- A sentence that still contains anything else (URLs, colons, `...`) is
  dropped. So is all-caps text.
- The first word after a sentence end is always capitalised, because the
  keyboard does this itself.

Splits are by document, not by sentence. 1% of documents go to dev and 1% to
test. The layout search and all model choices use dev text only; test text is
used only for the final numbers.

## 2. Scoring a layout

A layout is scored by how many words a decoder gets wrong when it sees only
the presses (`accord/ngram.py`):

- **Unigram score:** each press sequence decodes to its most frequent word
  (the previous 96% figure measured this).
- **Bigram score:** the decoder picks, among all words with the same presses,
  the one that fits best between the previous and the next word, using word
  bigram counts from the training text. That's closer to a decoder that reads
  the sentence. It's slightly optimistic, because the neighbouring words are
  taken as given.

Both use an 80k word list built from the training text. Words outside the list
(1% of dev words) can't be decoded this way and are reported separately.

For speed, the search used 135k dev words and the 50k most frequent words as
candidates (unigram: 7 ms per layout, bigram: 70 ms). Final candidates were
re-scored on 335k dev words with the full list.

## 3. Search

Simulated annealing over all ways to split 26 letters into 7 non-empty groups.
Each step moves one letter to another group or swaps two letters.

1. 24 restarts with the unigram score, 20,000 steps each. Several restarts end
   at the same grouping, which suggests the search has converged:
   `egm · cdjo · htu · bnx · lrw · aks · fipqvy` (error 3.19%; z moves around
   freely).
2. Two rounds of bigram refinement (8 restarts each, starting from the best
   results so far). The bigram score prefers different groupings. The top of
   the landscape is flat: the eight results all lie between 1.22% and 1.29%
   error, with quite different groups.

A separate **exhaustive** search over *alphabetical* layouts, where groups are
runs of the alphabet like on a phone keypad (177,100 layouts), finds
`abcd · efgh · ijklm · nop · qrs · t · uvwxyz` at 98.08%. Easier to learn, but
about 45% more errors than the chosen layout (*mr/is*, *no/on*, *must/just*).

Since 7 presses was a fixed requirement, 5 and 6 groups weren't searched in
this run. `scripts/search_layout.py --groups K` does it.

### Candidates (dev text, 335k words, bigram score)

| Layout | Groups (I · M · R · P · I+M · M+R · R+P) | Unigram | Bigram (known words) | Single presses | R+P load | Effort* |
|---|---|---|---|---|---|---|
| previous | egm · biks · cloqx · htv · adfj · nuw · pryz | 96.27% | 98.55% | 63.7% | 10.3% | 1.242 |
| best7 | ipt · efjqvwx · aks · cdo · hlyz · bnu · gmr | 96.67% | **98.71%** | 65.8% | 10.6% | 1.234 |
| **accord** (best7_alt2) | **aht · egmx · fipvyz · cdo · bln · ksu · jqrw** | 96.58% | 98.68% | **68.8%** | **8.1%** | **1.211** |
| best7_alt3 | hqtu · cejvx · isw · afpy · kloz · bdn · gmr | 96.09% | 98.70% | 63.8% | 10.6% | 1.240 |
| alpha7 | efgh · nop · abcd · ijklm · qrs · uvwxyz · t | 94.24% | 98.08% | 69.4% | 9.3% | 1.218 |

\*Effort = average press cost per letter, with assumed costs I 1.0, M 1.0,
R 1.15, P 1.3, I+M 1.3, M+R 1.4, R+P 1.8. These are guesses. The trainer logs
real press times and slips, which can replace them.

**Which group goes on which press** doesn't change accuracy: only the
grouping matters. So the busiest group is put on the cheapest press, the next
busiest on the next cheapest, and so on (optimal for this kind of cost).

**Why accord over best7:** the 0.03% accuracy difference is about 100 words
in 335k, below what the scorer can resolve. accord puts 3 points more typing
on single presses and 2.5 points less on ring + pinky.

## 4. The network

`accord/model.py`. A press sequence has (almost) one press per letter, so
decoding is framed as **tagging** rather than translation. For each press the
network predicts:

- the letter, chosen only among the letters of that press's group;
- upper or lower case;
- what follows: nothing, a comma, an apostrophe (`dont` → `don't`), or both.

Space, sentence marks and digits are typed exactly and are given to the
network as input.

- **Architecture:** a transformer encoder (4 layers, width 256, 4 heads,
  3.3 M parameters) that reads the presses in both directions, so it uses the
  words after the current one too.
- **Training data:** generated on the fly from the corpus text with the
  layout, so any layout can be trained from the same text.
- **Unfinished text:** 30% of training sequences are cut off at a random
  point, so the network also works on text that is still being typed.
- **Unknown words:** it spells letter by letter, so it can produce words that
  are in no list (names, slang). A subword tokenizer would make this harder:
  each output token would have to fit several presses at once.

Three decoders are compared (`scripts/evaluate.py`):

1. **Dictionary baseline:** an 80k word list plus word bigrams, Viterbi over
   the whole sentence. Can't produce unknown words.
2. **Network:** the network's most likely letter for each press.
3. **Network + word list:** for each word, the network's own spelling competes
   with listed words with the same presses. Score = network log-probability
   + 0.3 × log word frequency (−14 for unlisted spellings).

**Custom words** (`accord/userwords.py`) work the same way: a user word with
the right presses wins unless the network strongly prefers something else. No
retraining is needed.

Test results by source (words right; full metrics in `results/final_test.json`):

| Source | Dictionary + bigrams | Network + word list | Network | Network top 3 |
|---|---|---|---|---|
| web | 96.3% | 87.3% | 84.4% | 90.5% |
| reddit | 98.6% | 93.7% | 91.6% | 95.7% |
| subtitles | 97.6% | 89.9% | 87.6% | 92.4% |
| email | 97.6% | 90.6% | 88.2% | 93.6% |
| blogs | 97.1% | 89.7% | 87.3% | 92.1% |
| Brown (held-out genre) | 96.4% | 87.9% | 85.6% | 91.6% |
| **all** | **97.4%** | **90.1%** | **87.7%** | **92.7%** |

Other network numbers:
- case: 97.1% right;
- apostrophes: 77% recall, 89% precision;
- commas: almost never inserted (4% recall);
- streaming with no lookahead: 87.1%, nearly the same as decoding whole
  sentences, so the network barely uses right-hand context yet.

The network's dev letter accuracy went 54% → 84% → 95.6% at steps
200 / 800 / 2931, and was still rising at the end.

**What to use now:** the language-model decoder of the next section.

## 5. Pretrained language model as decoder

`accord/llm.py` uses SmolLM2 (135M or 360M parameters) as it is. It writes the
text token by token, but may only pick tokens whose letters fit the next
presses. Commas and apostrophes cost no press, so it adds them where they are
likely. A beam search keeps the 8 best texts at every word end, so a later word
can still change earlier ones.

Test: 40 segments per source, 4,642 words (`results/llm_135m.json`,
`results/llm_360m.json`; `scripts/evaluate_llm.py`). Words right:

| Source | Words | 360M | 135M | Dictionary | Our network |
|---|---|---|---|---|---|
| web | 942 | 98.2% | 98.1% | 95.1% | 84.1% |
| reddit | 744 | 98.8% | 99.1% | 98.5% | 93.2% |
| subtitles | 916 | 96.5% | 95.1% | 95.9% | 85.5% |
| email | 321 | 96.9% | 97.2% | 98.1% | 88.2% |
| blogs | 1,136 | 98.1% | 96.6% | 95.8% | 86.7% |
| Brown | 583 | 99.1% | 99.1% | 96.7% | 86.1% |
| **all** | **4,642** | **98.0%** | **97.4%** | **96.4%** | **87.0%** |

- **Word by word:** the 360M model gets 115 words right that the dictionary
  gets wrong, and 42 the other way round (135M: 96 and 51).
- **Most of the gain is unknown words.** On words in the 80k list the 135M model
  only ties with the dictionary (98.1% each); the 360M model is slightly ahead
  (98.4%).
- **Rewriting earlier words matters.** Right after a word is typed, 97.0% are
  right (360M); once the rest of the text is known, 98.0%.
- **Punctuation (360M):** commas 60% found, 67% precise; apostrophes 89% found,
  92% precise.
- **Cost:** 0.34 s (135M) and 0.62 s (360M) per word on one server core with
  bfloat16 matrix instructions, about 4 model calls per word. Not yet measured
  on a phone.

Caveats:
- The sample is small. Differences of about one point within a single source
  mean little.
- The subtitle text contains scanning errors (*reiiabie*, *technoiogy*), which
  no decoder can be expected to reproduce and which hurt the language model most.
- SmolLM2 was trained on public web text, and may have seen some of the web, blog,
  reddit or Brown passages. The dictionary's word counts, on the other hand,
  come from the same kinds of text as the test, which favours the dictionary.
- Custom words (`userwords.py`) aren't connected to this decoder yet.

## 6. An exact alternative: 26 chords

With the thumb as a fifth key there are 31 chords, enough for one per letter
(`layouts/chords26.json`). The thumb alone is space and all five keys are
backspace. `scripts/search_chords.py` puts the letters, comma, Enter and
the number key on the other 29, minimising effort × frequency plus a small cost
for fingers that two consecutive chords share. The twelve restarts agree
within 0.02%. The layout in use is 0.04% above the best one: Enter took over the
apostrophe's chord by request, and keeping the other chords as they were was
worth more than that difference. The apostrophe now takes two presses.

| | 7 presses | 26 chords |
|---|---|---|
| Mean effort per letter | 1.21 | 1.52 |
| Letters on one finger or two neighbours, no thumb | 100% | 54% |
| Letters that need the thumb | 0% | 31% |
| Letters on a chord that skips a finger | 0% | 6% (p b v k j x q z) |
| Decoding errors | about 2% of words | none |

The efforts are guesses. A first version of them put 9% of letters on chords
that skip a finger; those were then made more expensive by hand. The trainer
logs the timing and errors of every press, which should replace the guesses.
Slips weren't modelled: nearly every chord has a meaning, so a slip types a
wrong character.

## 7. Limitations and next steps

- **Compute.** The network was trained on a 4-core CPU for 2.5 hours (about
  24M presses, 2,931 steps). That's far less than a network like this can use. A
  GPU and a longer run (`scripts/train.py --minutes ...`) should raise its
  accuracy considerably. A layout-by-layout network comparison was also
  dropped for lack of compute. The layout was chosen with the n-gram scorer.
- **Slips** (a pair registering as one of its singles, etc.) were left out,
  as agreed. The trainer logs them (expected × registered press), and the
  search can add a penalty once real data exists.
- **Press costs** are assumed; replace them with the trainer's timing data.

## Rerunning

```
scripts/setup.sh work        # install packages, download ~4.5 GB raw text
scripts/reproduce.sh work    # corpus, n-grams, search, layouts, training, evaluation
```

| Step | Script | Time on 4 CPU cores |
|---|---|---|
| Corpus | `scripts/prepare_corpus.py` | 10 min |
| Word n-grams | `scripts/build_ngram.py` | 4 min |
| Layout search | `scripts/search_layout.py`, `scripts/search_alphabetical.py` | 50 min |
| Layout table | `scripts/finalize_layouts.py` → `results/layouts.json` | 2 min |
| Network | `scripts/train.py` | 150 min (budget) |
| 26-chord layout | `scripts/search_chords.py` | under 1 min |
| Evaluation | `scripts/evaluate.py` → `results/final_test.json` | 30 min |
| Language model | `scripts/evaluate_llm.py` → `results/llm_*.json` | 8 min (135M), 13 min (360M) |
| Web trainer data / model | `scripts/build_trainer_data.py`, `scripts/export_web_model.py` | 1 min |
