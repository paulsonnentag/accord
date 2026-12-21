#!/usr/bin/env bash
# Install dependencies and download the raw corpora.
# Usage: scripts/setup.sh [WORK_DIR]   (default: ./work, ignored by git)
set -euo pipefail
cd "$(dirname "$0")/.."
WORK="${1:-work}"
pip install -r <(grep -v '^torch' requirements.txt)
python3 -c "import torch" 2>/dev/null || pip install torch --index-url https://download.pytorch.org/whl/cpu
# nltk refuses downloads through an HTTPS proxy unless told it may
export NLTK_ALLOW_PROXIED_URLOPEN=1
python3 scripts/download_data.py "$WORK/raw"
echo "Raw data in $WORK/raw. Next: scripts/reproduce.sh $WORK"
