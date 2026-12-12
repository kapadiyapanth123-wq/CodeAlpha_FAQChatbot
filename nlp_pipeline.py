"""NLTK-based text preprocessing pipeline for the FAQ Chatbot."""

from __future__ import annotations

import re
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

REQUIRED_CORPORA = (
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab/english", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet.zip", "wordnet"),
)

_CORPORA_READY = False


def ensure_nltk_data() -> None:
    """Download required NLTK datasets if they are not already present locally."""
    global _CORPORA_READY
    if _CORPORA_READY:
        return
    for resource_path, package_name in REQUIRED_CORPORA:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            if resource_path.endswith(".zip"):
                try:
                    nltk.data.find(resource_path[:-4])
                    continue
                except LookupError:
                    pass
            nltk.download(package_name, quiet=True)
    _CORPORA_READY = True


def preprocess_text(text: str) -> str:
    """Clean, tokenize, remove stopwords, and lemmatize input text.

    Returns a space-joined normalized token string ready for vectorization.
    """
    ensure_nltk_data()
    tokens = preprocess_tokens(text)
    return " ".join(tokens)


def preprocess_tokens(text: str) -> List[str]:
    """Tokenize, normalize, remove stopwords, and lemmatize text into a token list."""
    ensure_nltk_data()
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", (text or "").lower())
    raw_tokens = word_tokenize(cleaned)

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    processed: List[str] = []
    for token in raw_tokens:
        if len(token) <= 1 or token in stop_words:
            continue
        lemma = lemmatizer.lemmatize(token)
        processed.append(lemma)
    return processed
