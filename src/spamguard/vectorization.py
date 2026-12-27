"""Reusable text vectorization pipelines for later model experiments."""
from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .preprocessing import normalize_messages


def make_text_pipeline(
    vectorizer: str = "tfidf",
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | float = 1,
    max_features: int | None = None,
    normalize: bool = False,
) -> Pipeline:
    """Build a leakage-safe transformer pipeline (fit only on training text)."""
    if vectorizer not in {"count", "tfidf"}:
        raise ValueError("vectorizer must be either 'count' or 'tfidf'.")
    vectorizer_cls = CountVectorizer if vectorizer == "count" else TfidfVectorizer
    steps = []
    if normalize:
        steps.append((
            "normalize",
            FunctionTransformer(normalize_messages, validate=False),
        ))
    steps.append((
        "vectorizer",
        vectorizer_cls(
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            strip_accents="unicode",
        ),
    ))
    return Pipeline(steps)
