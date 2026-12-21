"""Download the raw corpora into RAW_DIR (about 4.5 GB).

Usage: python scripts/download_data.py RAW_DIR
"""
import os
import sys

from huggingface_hub import HfApi, hf_hub_download

REDDIT_SUBS = ["relationship_advice", "tifu", "socialskills", "personalfinance", "travel", "gaming"]


def main(raw):
    os.makedirs(raw, exist_ok=True)
    api = HfApi()
    files = [f.path for f in api.list_repo_tree("HuggingFaceGECLM/REDDIT_comments", repo_type="dataset", recursive=True)]
    jobs = [
        ("HuggingFaceFW/fineweb", "sample/10BT/000_00000.parquet"),
        ("corbt/enron-emails", "data/train-00000-of-00003.parquet"),
        ("dim/opensubtitles_clean_v1", "data/train-00000-of-00049.parquet"),
        ("tasksource/blog_authorship_corpus", "blogtext.csv"),
    ]
    for sub in REDDIT_SUBS:
        jobs.append(("HuggingFaceGECLM/REDDIT_comments", sorted(p for p in files if p.startswith(f"data/{sub}-"))[0]))
    for repo, path in jobs:
        print(hf_hub_download(repo, path, repo_type="dataset", local_dir=raw), flush=True)
    import nltk
    nltk.download("brown", quiet=True)


if __name__ == "__main__":
    main(sys.argv[1])
