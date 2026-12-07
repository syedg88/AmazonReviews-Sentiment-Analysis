#!/usr/bin/env bash
set -euo pipefail

NLTK_DATA_DIR="${NLTK_DATA:-$PWD/nltk_data}"

export NLTK_DATA="$NLTK_DATA_DIR"

mkdir -p "$NLTK_DATA_DIR"

python - <<'PY'
import os
import nltk

download_dir = os.environ["NLTK_DATA"]

resources = ["punkt", "punkt_tab", "stopwords", "wordnet"]

for resource in resources:
    print(f"Downloading/verifying {resource}...")
    if not nltk.download(resource, download_dir=download_dir, quiet=False):
        raise RuntimeError(f"Failed to download NLTK resource: {resource}")

paths = [
    "tokenizers/punkt",
    "tokenizers/punkt_tab/english",
    "corpora/stopwords",
    "corpora/wordnet",
]

for path in paths:
    nltk.data.find(path)
    print("FOUND:", path)

print("All NLTK resources verified successfully.")
PY
