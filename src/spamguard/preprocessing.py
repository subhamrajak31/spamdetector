"""Lightweight text normalization for SMS messages.

Keep preprocessing conservative: word negation and message cues such as
'exclamation marks', currency, and short tokens can be useful to classifiers.
"""
from __future__ import annotations

import html
import re
from typing import Iterable

URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
NUMBER_RE = re.compile(r"\b\d+\b")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(message: str) -> str:
    """Normalize a single message without removing potentially useful words."""
    if message is None:
        return ""
    text = html.unescape(str(message)).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = NUMBER_RE.sub(" numbertoken ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_messages(messages: Iterable[str]) -> list[str]:
    """Normalize a sequence of messages; suitable for sklearn FunctionTransformer."""
    return [normalize_text(message) for message in messages]
