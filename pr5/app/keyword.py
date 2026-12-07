from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional

from .documents import Chunk
from .index import Hit


def tokenize(text: str) -> list[str]:
    """Токенізація тексту: розбиття на слова в нижньому регістрі."""
    return re.findall(r"\w+", text.lower())


@dataclass
class KeywordIndex:
    chunks: list[Chunk]


def build(chunks: list[Chunk]) -> KeywordIndex:
    """Побудувати індекс для пошуку за ключовими словами."""
    return KeywordIndex(chunks=chunks)


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = 10,
    filters: Optional[dict] = None,
) -> list[Hit]:
    """Пошук за точними збігами слів (з урахуванням фільтрів)."""
    query_words = set(tokenize(query))
    if not query_words or not index or not index.chunks:
        return []

    results = []
    for chunk in index.chunks:
        if filters:
            match = all(chunk.metadata.get(k) == v for k, v in filters.items())
            if not match:
                continue

        chunk_words = tokenize(chunk.text)
        if not chunk_words:
            continue

        matches = sum(1 for w in chunk_words if w in query_words)
        if matches > 0:
            score = matches / len(chunk_words)
            results.append(Hit(chunk=chunk, score=score))

    # Сортування за релевантністю
    results.sort(key=lambda h: h.score, reverse=True)
    return results[:top_k]