"""Thread-safe rjieba tokenizer with FTS5-safe query construction."""

from __future__ import annotations

import threading
from collections.abc import Iterable

import rjieba

_COMMON_STOPWORDS = frozenset(
    {
        "的",
        "了",
        "和",
        "是",
        "在",
        "与",
        "之",
        "也",
        "就",
        "都",
        "而",
        "及",
        "the",
        "a",
        "an",
        "of",
        "in",
        "to",
        "and",
        "or",
        "not",
        "is",
        "for",
        "on",
        "at",
        "by",
    }
)

_QUOTE = '"'


def _has_searchable_char(token: str) -> bool:
    """Return True when the token holds at least one word/alphanumeric/CJK char."""
    return any(char.isalnum() for char in token)


def _stopword_key(token: str) -> str:
    return token.lower() if token.isascii() else token


class ThreadSafeTokenizer:
    """Single rjieba instance shared safely across reader and writer threads."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jieba = rjieba.Jieba()
        self._added_words: set[str] = set()

    def cut_for_search(self, text: str) -> list[str]:
        with self._lock:
            return list(self._jieba.cut_for_search(text))

    def tokenize_for_fts(self, text: str) -> str:
        tokens = [token.strip() for token in self.cut_for_search(text)]
        return " ".join(token for token in tokens if token and _has_searchable_char(token))

    def add_words(self, words: Iterable[str]) -> None:
        pending = [word for word in (raw.strip() for raw in words if isinstance(raw, str)) if word]
        if not pending:
            return
        with self._lock:
            for word in pending:
                if word in self._added_words:
                    continue
                # rjieba 0.2.2 requires explicit freq/tag despite its older docs.
                self._jieba.add_word(word, None, None)
                self._added_words.add(word)

    def build_fts_queries(self, query: str) -> list[str]:
        tokens: list[str] = []
        seen: set[str] = set()
        for raw in self.cut_for_search(query):
            token = raw.strip()
            if not token or not _has_searchable_char(token):
                continue
            key = _stopword_key(token)
            if key in seen:
                continue
            seen.add(key)
            tokens.append(token)

        meaningful = [token for token in tokens if _stopword_key(token) not in _COMMON_STOPWORDS]
        chosen = meaningful or tokens
        if not chosen:
            return []

        quoted = [_QUOTE + token.replace(_QUOTE, _QUOTE * 2) + _QUOTE for token in chosen]
        if len(quoted) == 1:
            return quoted
        return [" AND ".join(quoted), " OR ".join(quoted[:8])]
