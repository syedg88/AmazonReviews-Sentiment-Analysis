#!/usr/bin/env bash
set -o errexit

python -m nltk.downloader \
    punkt \
    punkt_tab \
    stopwords \
    wordnet
