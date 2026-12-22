#!/usr/bin/env bash
# Rerun the whole pipeline: corpus -> n-gram scorer -> layout search ->
# layout files -> network training -> evaluation.
# Run scripts/setup.sh first. Takes several hours on a 4-core CPU.
#
# Usage: scripts/reproduce.sh [WORK_DIR] [TRAIN_MINUTES]
#   WORK_DIR       default ./work (raw data from setup.sh is in WORK_DIR/raw)
#   TRAIN_MINUTES  training budget of the final network, default 150
set -euo pipefail
cd "$(dirname "$0")/.."
W="${1:-work}"
MIN="${2:-150}"
export NLTK_ALLOW_PROXIED_URLOPEN=1

# 1. corpus: clean, typable sentences, train/dev/test split by document
[ -f "$W/corpus/blog.train.txt" ] || python3 scripts/prepare_corpus.py "$W/raw" "$W/corpus"

# 2. word unigram/bigram counts (layout scorer + dictionary baseline)
[ -f "$W/ngram.npz" ] || python3 scripts/build_ngram.py "$W/corpus" "$W/ngram.npz"

# 3. layout search (simulated annealing, then bigram refinement)
DEV=$(ls "$W"/corpus/*.dev.txt)
mkdir -p "$W/search"
python3 scripts/search_alphabetical.py --model "$W/ngram.npz" --dev $DEV --max-dev-tokens 150000 \
    --groups 7 --out "$W/search/alpha7.json"
python3 scripts/search_layout.py --model "$W/ngram.npz" --dev $DEV --max-dev-tokens 150000 \
    --groups 7 --kind unigram --restarts 24 --steps 20000 --t0 0.004 --t1 0.00002 \
    --seed 7 --out "$W/search/uni7.json"
python3 scripts/search_layout.py --model "$W/ngram.npz" --dev $DEV --max-dev-tokens 150000 \
    --groups 7 --kind bigram --restarts 8 --steps 3000 --t0 0.0008 --t1 0.00001 \
    --seed 17 --start "$W/search/uni7.json" --out "$W/search/bi7_round1.json"
python3 scripts/search_layout.py --model "$W/ngram.npz" --dev $DEV --max-dev-tokens 150000 \
    --groups 7 --kind bigram --restarts 8 --steps 4000 --t0 0.0006 --t1 0.00001 \
    --seed 27 --start "$W/search/bi7_round1.json" --out "$W/search/bi7.json"

# 4. layout files + comparison table (n-gram scores)
python3 scripts/finalize_layouts.py "$W/corpus" "$W/ngram.npz" "$W/search" "$W/layouts" results/layouts.json

# 5. pick a layout: layouts/accord.json is the one chosen in REPORT.md.
#    To use a new search result, copy one of $W/layouts/*.json there.

# 6. final network for the chosen layout (layouts/accord.json) + test-set evaluation
python3 scripts/train.py --layout layouts/accord.json --data "$W/corpus" --minutes "$MIN" \
    --d 256 --layers 4 --ff 1024 --threads 4 --out models/accord.pt
python3 scripts/evaluate.py --model models/accord.pt --ngram "$W/ngram.npz" --data "$W/corpus" \
    --split test --segments 2000 --out results/final_test.json

# 7. pretrained language models on the same presses (no training)
for M in 135m 360m; do
  python3 scripts/evaluate_llm.py --llm $M --ngram "$W/ngram.npz" --data "$W/corpus" \
      --segments 40 --out results/llm_$M.json
done

# 8. the exact 26-chord layout (also used by the trainer)
python3 scripts/search_chords.py "$W/corpus" layouts/chords26.json trainer/chords.json
