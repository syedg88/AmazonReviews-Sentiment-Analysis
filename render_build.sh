#!/usr/bin/env bash
set -euo pipefail

NLTK_DATA_DIR="${NLTK_DATA:-$PWD/nltk_data}"
export NLTK_DATA="$NLTK_DATA_DIR"

mkdir -p "$NLTK_DATA_DIR"

python - <<'PY'
import os
import zipfile
from pathlib import Path
import nltk

download_dir = Path(os.environ["NLTK_DATA"])
corpora_dir = download_dir / "corpora"

resources = ["punkt", "punkt_tab", "stopwords", "wordnet"]

for resource in resources:
    print(f"Downloading/verifying {resource}...")
    if not nltk.download(resource, download_dir=str(download_dir)):
        raise RuntimeError(f"Failed to download NLTK resource: {resource}")

# Explicitly extract WordNet because Render's build
# environment may leave it as a ZIP archive.
wordnet_zip = corpora_dir / "wordnet.zip"
wordnet_dir = corpora_dir / "wordnet"

if not wordnet_dir.is_dir():
    if not wordnet_zip.is_file():
        raise FileNotFoundError(f"WordNet archive missing: {wordnet_zip}")

    print("Extracting WordNet archive...")
    with zipfile.ZipFile(wordnet_zip, "r") as archive:
        archive.extractall(corpora_dir)

paths = [
    "tokenizers/punkt",
    "tokenizers/punkt_tab/english",
    "corpora/stopwords",
    "corpora/wordnet",
]

for path in paths:
    nltk.data.find(path)
    print("FOUND:", path)

print("All four NLTK resources verified successfully.")
PY
