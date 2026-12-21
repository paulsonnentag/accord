# Plan: finding the best layout and training the decoder

Scope: choose the letter → press assignment for the 7 ambiguous finger presses
(I, M, R, P, I+M, M+R, R+P), and build the network that turns press sequences
into text. The device and the deterministic editing, thumb and digit inputs are
fixed as described in the project brief.

The plan is in phases. Each ends in a concrete result and a decision, so later
phases can be dropped or reordered once the numbers are in.

---

## 0. Key design decisions (why the plan is shaped like this)

1. **Split the objective by what it depends on.**
   Clean decoding accuracy depends only on the *partition* of the 26 letters
   into 7 groups, not on which finger gets which group. Finger load, slip
   robustness and editing-run safety depend on the *labelling* (group → press).
   For any partition there are only 7! = 5,040 labellings, so they can be
   checked exhaustively. So: search partitions for accuracy, then label each
   candidate partition exhaustively. That makes the search space much smaller
   and the search much faster.

2. **Two kinds of decoder, used for different jobs.**
   - *Layout-agnostic*: a character language model with constrained beam
     search (each press restricts the next letter to its group). One trained
     model scores *any* layout, so it can be used inside the layout search
     (for the late stages) without retraining.
   - *Layout-specific*: a network trained on (press sequence → text) for one
     layout. More accurate (it sees the presses after the current word, learns
     slip patterns), but it must be retrained per layout, so it is used only
     for the final 3–5 candidates and for the shipped model.

3. **Cheap proxies, checked against the expensive score.**
   The search needs millions of evaluations. Use a ladder of scorers, each
   checked by rank correlation against the next more expensive one on a few
   hundred random and good layouts. A proxy is only trusted if it ranks layouts
   the same way (Spearman ρ > 0.9 among the top layouts, not just overall).

4. **Pareto front, not one weighted score.**
   Weightings between accuracy, slips and load are an open question, so the
   search reports the trade-off curve and the choice is made on it, by looking
   at concrete layouts.

5. **Metrics that match the interface.** Since I+M+R = "next candidate", the
   cost of an error depends on how far down the list the correct word is. So
   report top‑1, top‑2 and top‑3 accuracy and *expected correction presses
   per word*, not just accuracy.

---

## 1. Corpus and data pipeline

### What text to use

The layout should be optimised for what will actually be typed with the
controller: messages, notes, emails, short informal prose — not 1960s news
(Brown) or encyclopaedia text (Wikipedia). Using several sources and reporting
per source also shows whether the best layout depends on the kind of text.

| Role | Source (candidates) | Why | Notes |
|------|--------------------|-----|-------|
| Main training (neural) | Cleaned web text, e.g. a FineWeb / FineWeb‑Edu sample, 0.5–2 B characters | Large, modern, varied | More than enough for a 5–20 M parameter character model |
| Informal register | OpenSubtitles (English), Enron email, blog corpus | Short sentences, "I", "you", contractions, names — close to messaging | Check licences before redistributing anything |
| Search proxy and dev set | Same mix, separate split | Proxy and network see the same distribution | |
| Test (never used for any decision) | Held-out split of each source + Brown | Per-source numbers; Brown for comparison with the earlier results | |
| Personal (later) | Own messages / notes | Final check and fine-tuning only | Small; don't choose the layout on it alone |

Mix suggestion for training: ~60 % web, ~25 % conversational (subtitles,
email), ~15 % other prose. Tune once the per-source results are known.

### Normalisation (one script, used everywhere)

- Unicode → ASCII (curly quotes, accents, dashes); drop or split lines with
  characters that cannot be typed yet.
- Keep as *targets* for the network: capitalisation, commas, apostrophes,
  `. ! ?` (given as fixed input, but kept in the text).
- Digits: kept; they are fixed input tokens.
- Deduplicate sentences across splits (exact and near-duplicate) so the test
  set does not leak into training.
- Split by document, not by sentence.

### Encoding text as presses

`encode(text, layout) → press sequence`:
letters → press id (0–6); space / `. ` / `! ` / `? ` → thumb tokens; digits →
digit tokens; commas, apostrophes and case are removed (they are what the
network predicts). Since this is deterministic, training data for any layout is
generated on the fly from plain text: no data has to be stored per layout.

### Slip model (noise channel)

Write the slip model down as a table so it can be used in scoring, training
and simulation, with guessed rates first, measured rates later (phase 6):

- Pair → one of its singles: I+M → I or M, M+R → M or R, R+P → R or P.
- Single → neighbouring pair (an extra finger touches).
- Two quick singles merge into a pair: I, M → I+M (a sequence gets shorter).
- Three-finger editing run degrades: I+M+R → I+M or M+R; M+R+P → M+R or R+P;
  squeeze → a three-finger run.
- Rates per finger (ring and pinky sloppier than index and middle).

---

## 2. Baselines and the scorer ladder

Build these first, and re-measure the current best layout with every one of
them. This shows how much the earlier numbers depend on the scorer.

| Level | Scorer | Speed | Used for |
|------|--------|-------|----------|
| S0 | Unigram: most frequent word per press code (current 96.3 %) | µs | Sanity check, initial search |
| S1 | Word bigram/trigram (Kneser‑Ney), argmax over the words with the same code, given the previous words | ~10–50 ms per layout | Main search objective |
| S2 | Character LM + constrained beam search over dev sentences | seconds per layout (subset of sentences) | Re-ranking the top ~200 layouts |
| S3 | Layout-specific network trained for that layout | GPU‑hours per layout | Final 3–5 candidates |

**Making S1 fast.** For a layout, compute the code of every vocabulary word
(e.g. 50 k words), group words with the same code. Only words in groups of size
> 1 can be wrong. For each corpus (context, word) pair of such a word, it is an
error if another word in the group has a higher n-gram score in that context.
Precompute the bigram counts of colliding words only; changes to one or two
letters only change the groups of words containing those letters, so the
score can be updated incrementally during the search. Implement in
numpy/numba or Rust; target ≥ 100 evaluations per second.

**Out-of-vocabulary words.** S1 can't decode words outside the vocabulary;
report it on known words and let S2/S3 measure the OOV case. Also report the
*character* error rate on OOV words (names) for S2/S3.

**Validation step.** Sample ~300 layouts (random, mid-quality, and from early
search runs). Score all with S0, S1, S2. Check rank agreement, especially in
the top 10 %. If S1 disagrees with S2 among good layouts, use S2 more (on
fewer sentences) in the final search stages.

---

## 3. Layout search

### Search space and moves

- State: 26 letters → 7 non-empty groups (a partition; labelling comes later).
- Moves: move one letter to another group; swap two letters between groups;
  occasionally move two letters at once (escapes local optima).
- Constraints (optional, try with and without): vowels a, e, i, o, u on
  separate groups (from earlier experience; check whether the search finds
  this without being told); max group size.

### Algorithm

- Simulated annealing with S1 as the objective, many restarts (≥ 200, random
  starts and starts from the current layout), long runs. Alternatively
  parallel tempering, which usually beats independent restarts on this kind of
  problem. Run restarts in parallel on all CPU cores.
- Keep every distinct layout that comes within ~0.3 % of the best: the final
  choice is made among near-optimal layouts by the secondary criteria.
- Check convergence: if most restarts end with the same few partitions, the
  search is long enough; if every restart ends somewhere different, it isn't.

### Labelling (group → press), exhaustive

For each kept partition, try all 5,040 labellings and compute:

- **Finger load cost**: Σ letter frequency × press cost. Start with guessed
  costs (e.g. I 1.0, M 1.0, R 1.2, P 1.4, I+M 1.3, M+R 1.4, R+P 1.8) and
  replace them with measured ones (phase 6). Optionally add press-to-press
  transition costs (e.g. R+P followed by P).
- **Slip cost**: for each word and each likely slip of its code (slip model,
  section 1), is the slipped code the code of a *different, frequent* word?
  Weight by word frequency × slip rate. This counts the competing real words
  that the brief warns about (e.g. if I+M → I turns "bed" into a valid "bid").
- **Editing-run safety**: how often a sloppy I+M+R / M+R+P / squeeze lands on
  a letter pair that gives a valid continuation. This depends on which letters
  are on I+M, M+R, R+P.

### Number of groups and learnability

Run the same search for 5, 6, 7 groups (and, out of interest, 8 using
M+R+P as a letter and moving Enter elsewhere). Also run a **constrained**
search where each group must be an alphabetical run (like T9's abc/def) or
otherwise easy to remember, and report the accuracy cost. If the cost of a
memorable layout is small (say < 0.3 % word accuracy with S2), that is a
strong argument for it.

### Result of the phase

A Pareto table/plot: clean accuracy (S1/S2) vs slip cost vs finger load, for
5/6/7 groups, with the current layout marked. Pick ~5 candidates for phase 5.

---

## 4. The networks

### 4a. Layout-agnostic character LM (for search stage S2 and as fallback)

- Causal transformer over characters (vocabulary: a–z, A–Z, digits, space,
  `, ' . ! ?`, newline), 5–20 M parameters, context ~256 characters.
- Trained on the normalised text corpus as ordinary next-character
  prediction. Training it doesn't involve any layout.
- Decoding: beam search; at a letter press only the letters of that group
  are allowed (both cases); commas and apostrophes can be inserted between
  letters/before spaces and are scored by the LM; thumb tokens and digits
  are forced. Beam size 8–32. Word-level candidates for "next candidate" come
  from the beam.

### 4b. Layout-specific press → text network (final candidates, shipped model)

Because there is (almost) one output letter per press, this can be framed as
**tagging** rather than free translation, which is far cheaper and simpler:

- Input: sequence of press tokens (7 letter presses, thumb marks, digits).
- Output per letter-press position: which letter of the group (≤ 5 classes),
  case (lower/upper), and what follows it (nothing / comma / apostrophe
  insertion). Apostrophes inside words (don't) are an "insert after" tag.
- Model: transformer encoder over press tokens. Two variants:
  - *Streaming*: causal plus a lookahead of k presses (e.g. to the end of the
    next word). Matches typing: the current word may be revised when the next
    word is typed.
  - *Bidirectional* over the whole sentence: upper bound on accuracy.
- Optional: a small autoregressive decoder or CRF on top if the independent
  per-position tags make inconsistent words; compare with and without.
- Training data: text from the corpus, encoded with the layout on the fly
  (unlimited data, never the same sentence twice in a different shape).
- **Noise augmentation**: apply the slip model to a fraction of training
  inputs (say 10–20 %), including merges, so the network learns to undo slips.
  Report accuracy on clean and on noisy test input. (Merges change the
  sequence length; the tagging frame then needs a "this press was two
  letters" output — or use CTC/seq2seq for the noisy variant. Start with
  substitution-only slips, add merges after.)
- Unknown words: the character-level output can spell any word; check OOV
  character accuracy specifically on names.

### 4c. Baseline and hybrid

- Baseline: word trigram + dictionary Viterbi (S1 extended to whole
  sentences). The network must beat it on known words and do something
  sensible on OOV words.
- Hybrid option: add a bonus for in-vocabulary words (or the user's own word
  list) to the network's beam scores. Measure whether it helps names and
  slang or hurts them.

### Training budget (rough)

A 10 M parameter model on ~1 B characters trains in hours on one modern GPU;
a 2–5 M model is fine on smaller hardware for experiments. Training 5
layout-specific models for phase 5 is a day or two of GPU time.

---

## 5. Final evaluation of the candidates

For each of the ~5 candidates (plus the current layout as reference), train
the layout-specific network (4b) with identical settings and report on the
untouched test sets, per source:

- Word accuracy: known words / all words (OOV counted) / whole sentences.
- Top‑1/2/3 accuracy and expected "next candidate" presses per word.
- Character error rate on OOV words.
- Accuracy on noisy input (slip model applied).
- Comma, apostrophe and capitalisation F1 (check, don't optimise).
- Load per press, % of letters on single presses, load on R+P.
- The 30 most frequent remaining confusions (e.g. "in"/"on"), so they can be
  judged by hand: some confusions are much more annoying than others.

Decision on 7 vs 6 presses here, with the layout-specific networks: the
earlier 98.8 vs 98.4 % gap may grow or shrink with a better network and with
slips counted.

---

## 6. Measurements on the real device (in parallel from the start)

The guessed press costs and slip rates drive the labelling, so they should be
measured as soon as a prototype exists (or with a mock-up, e.g. four keyboard
keys plus space bar):

- A small logging program: show a press sequence, record what was pressed and
  how long it took. Gives press times, transition times and the slip matrix
  (including merges and accidental squeezes).
- Specifically log squeezes while just *holding* the grip (walking, gripping
  tight) to settle the "squeeze = backspace" question. Possible mitigations
  if it fires by accident: require a short squeeze (< 300 ms), or squeeze
  plus thumb.
- Feed the measured values back into section 3's labelling step and 4b's
  noise augmentation; re-run the (cheap) labelling for the kept partitions.

---

## 7. Personalisation and deployment (later)

- Fine-tune the shipped network on the user's own writing; add their names
  and words to the hybrid word list.
- Host side first: controller sends raw presses (e.g. F13–F24); a desktop
  program / input method runs the model (ONNX or similar) and types text.
- On-device later: distil to 1–3 M parameters, int8 quantise; check the
  accuracy loss. nRF52840 is tight for this, ESP32-S3 fits a few-MB model.

---

## Order of work and checkpoints

| # | Step | Result / decision |
|---|------|-------------------|
| 1 | Corpus download, normalisation, splits, `encode()` | Clean train/dev/test text per source |
| 2 | S0 + S1 scorers; re-score current layout | Baseline numbers, S1 speed |
| 3 | Character LM (4a) + constrained beam (S2) | Layout-agnostic NN score for any layout |
| 4 | Proxy validation (S0/S1 vs S2) | Which proxy the search may trust |
| 5 | Partition search with S1, re-rank top ~200 with S2 | Near-optimal partitions for 5/6/7 groups |
| 6 | Exhaustive labelling + slip/load/editing costs | Pareto front; ~5 candidates |
| 7 | Layout-specific networks (4b) for candidates | Final accuracy table, 7 vs 6 decision |
| 8 | Device measurements (parallel, from step 1) | Real press costs and slip rates; re-label |
| 9 | Personal fine-tuning, host-side input method | Usable system |

## Suggested repository layout

```
data/        download + normalisation scripts (no raw data in git)
layout/      encode(), slip model, layout file format (JSON)
score/       S0, S1 (fast, incremental), S2 wrapper
search/      annealing / parallel tempering, labelling, Pareto report
model/       char LM, press→text tagger, training + decoding
eval/        test-set evaluation, confusion reports
device/      logging tool for press timing and slips
```

## How the open questions get answered

| Question | Answered by |
|----------|-------------|
| 7 vs 6 presses | Step 7: layout-specific networks, clean + noisy, plus R+P load |
| Weighting accuracy / slips / load | Not fixed in advance: pick from the Pareto front (step 6) using measured costs (step 8) |
| Pure NN vs NN + word list | Step 7: hybrid vs pure on known words and OOV names |
| Gain from stronger search + sentence objective | Steps 2–5: current layout re-scored with S1/S2 vs new best |
| Accidental squeeze = backspace | Step 8: grip-only logging |
