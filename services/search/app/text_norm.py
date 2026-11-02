# ------------------------------------------------------------------------------------------------------
# Script Name: text_norm.py
# Description: Shared token normalisation used by both the sparse TF-IDF vectorizers and BM25.
#
# IMPORTANT: this file must exist at the SAME import path (app.text_norm) in both the
# ingestion and search services, with identical contents. TfidfVectorizer stores its
# `analyzer` callable by qualified name, so the pickle written by ingestion resolves
# "app.text_norm.stem_analyser" at load time inside the search service. Keeping the
# analyser here (rather than in index_builder) means search does not need to import
# faiss / sentence-transformers just to unpickle a vectorizer.
# ------------------------------------------------------------------------------------------------------

import re

from nltk.stem import SnowballStemmer

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_stemmer = SnowballStemmer("english")


def stem_analyser(text: str) -> list[str]:
    return [_stemmer.stem(token) for token in TOKEN_RE.findall(text.lower())]
