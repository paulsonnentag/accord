"""Build the normalised corpus from the downloaded raw sources.

Usage: python scripts/prepare_corpus.py RAW_DIR OUT_DIR

Raw sources (downloaded from the Hugging Face hub, see REPORT.md):
  web      HuggingFaceFW/fineweb  sample/10BT/000_00000.parquet
  reddit   HuggingFaceGECLM/REDDIT_comments  (6 casual subreddits, 1 shard each)
  subs     dim/opensubtitles_clean_v1  data/train-00000-of-00049.parquet
  email    corbt/enron-emails  data/train-00000-of-00003.parquet (sent mail only)
  blog     tasksource/blog_authorship_corpus  blogtext.csv
  brown    nltk brown (test only)

Output: OUT_DIR/{source}.{train,dev,test}.txt, one segment (1+ sentences,
<= 300 characters) per line. Split is by document hash: 1% dev, 1% test.
"""
import csv
import glob
import hashlib
import os
import re
import sys
from multiprocessing import Pool

import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from accord.text import clean_paragraph  # noqa: E402

MAX_SEG = 300
# characters of *clean* text to collect per source (train split)
BUDGET = {"web": 160e6, "reddit": 110e6, "subs": 60e6, "email": 25e6, "blog": 60e6}


def split_of(doc_key: str) -> str:
    h = int(hashlib.md5(doc_key.encode()).hexdigest()[:8], 16) % 100
    return "dev" if h == 0 else "test" if h == 1 else "train"


def segments(doc: str, para_split=r"\n\s*\n|\n"):
    out = []
    for par in re.split(para_split, doc):
        for run in clean_paragraph(par):
            cur = ""
            for s in run:
                if len(s) > MAX_SEG:
                    continue
                if cur and len(cur) + 1 + len(s) > MAX_SEG:
                    out.append(cur)
                    cur = s
                else:
                    cur = f"{cur} {s}" if cur else s
            if cur:
                out.append(cur)
    return out


def proc_doc(args):
    key, text, mode = args
    if mode == "subs":
        # subtitle lines are fragments: join into one paragraph
        text = " ".join(l.strip() for l in text.split("\n"))
        segs = segments(text, para_split=r"\n")
    elif mode == "email":
        text = re.split(r"-----Original Message-----|-----Forwarded|^From: |\n>|\nTo: ", text, flags=re.M)[0]
        segs = segments(text)
    else:
        segs = segments(text)
    return split_of(key), segs


def gen_docs(raw, src):
    if src == "web":
        pf = pq.ParquetFile(os.path.join(raw, "sample/10BT/000_00000.parquet"))
        for b in pf.iter_batches(batch_size=2000, columns=["id", "text"]):
            for r in b.to_pylist():
                yield r["id"], r["text"], src
    elif src == "reddit":
        files = sorted(glob.glob(os.path.join(raw, "data/*-000*-of-*.parquet")))
        files = [f for f in files if not os.path.basename(f).startswith("train-")]
        its = [pq.ParquetFile(f).iter_batches(batch_size=2000, columns=["link_id", "body"]) for f in files]
        # round-robin over subreddits so every one contributes
        while its:
            for it in list(its):
                try:
                    b = next(it)
                except StopIteration:
                    its.remove(it)
                    continue
                for r in b.to_pylist():
                    if r["body"] and r["body"] not in ("[deleted]", "[removed]") and "http" not in r["body"]:
                        yield r["link_id"], r["body"], src
    elif src == "subs":
        pf = pq.ParquetFile(os.path.join(raw, "data/train-00000-of-00049.parquet"))
        i = 0
        for b in pf.iter_batches(batch_size=200, columns=["text"]):
            for r in b.to_pylist():
                i += 1
                yield f"subs{i}", r["text"], src
    elif src == "email":
        pf = pq.ParquetFile(os.path.join(raw, "data/train-00000-of-00003.parquet"))
        for b in pf.iter_batches(batch_size=2000, columns=["file_name", "body"]):
            for r in b.to_pylist():
                if "sent" in r["file_name"]:
                    yield r["file_name"].split("/")[0] + r["body"][:40], r["body"], src
    elif src == "blog":
        csv.field_size_limit(10**9)
        with open(os.path.join(raw, "blogtext.csv"), newline="", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                yield row["id"] + row["date"], row["text"], src


def brown(out):
    import nltk
    from nltk.corpus import brown as b
    from nltk.tokenize.treebank import TreebankWordDetokenizer
    det = TreebankWordDetokenizer()
    segs = []
    for sent in b.sents():
        s = det.detokenize([w for w in sent if w not in ("``", "''")])
        s = s.replace(" ;", ";").replace(" :", ":")
        for run in clean_paragraph(s):
            segs.extend(x for x in run if len(x) <= MAX_SEG)
    with open(os.path.join(out, "brown.test.txt"), "w") as f:
        f.write("\n".join(segs) + "\n")
    print("brown", len(segs))


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    brown(out)
    with Pool(4) as pool:
        for src, budget in BUDGET.items():
            fh = {s: open(os.path.join(out, f"{src}.{s}.txt"), "w") for s in ("train", "dev", "test")}
            n = {s: 0 for s in fh}
            for split, segs in pool.imap(proc_doc, gen_docs(raw, src), chunksize=64):
                if not segs:
                    continue
                if split != "train" and n[split] > budget / 50:
                    continue
                fh[split].write("\n".join(segs) + "\n")
                n[split] += sum(len(s) + 1 for s in segs)
                if n["train"] >= budget:
                    break
            for f in fh.values():
                f.close()
            print(src, {k: int(v) for k, v in n.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
