"""Count word unigrams/bigrams on the training text (for the layout scorer
and the dictionary baseline).

Usage: python scripts/build_ngram.py CORPUS_DIR OUT.npz [VOCAB_SIZE]
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from accord.ngram import build  # noqa: E402

if __name__ == "__main__":
    paths = sorted(glob.glob(os.path.join(sys.argv[1], "*.train.txt")))
    build(paths, sys.argv[2], vocab_size=int(sys.argv[3]) if len(sys.argv) > 3 else 80000)
    print("wrote", sys.argv[2])
