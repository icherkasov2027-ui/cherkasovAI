from __future__ import annotations

import re
from dataclasses import dataclass, field
from rank_bm25 import BM25Okapi

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit


@dataclass
class KeywordIndex:
    """Індекс для пошуку за словами."""

    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    """Розбити текст на слова для індексування й для запиту."""
    if not text:
        return []
    return re.findall(r"\w+", text.lower())


def build(chunks: list[Chunk]) -> KeywordIndex:
    """Зібрати BM25 індекс за словами з фрагментів документів."""
    tokenized_corpus = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    return KeywordIndex(chunks=chunks, extra={"bm25": bm25})


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
) -> list[Hit]:
    """Знайти фрагменти за словами запиту за допомогою алгоритму BM25."""
    if not query or not index.chunks:
        return []

    bm25: BM25Okapi = index.extra.get("bm25")
    if bm25 is None:
        return []

    tokenized_query = tokenize(query)
    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    hits: list[Hit] = []
    for chunk, score in zip(index.chunks, scores):
        if score <= 0:
            continue

        if filters:
            match = True
            for k, v in filters.items():
                if chunk.metadata.get(k) != v:
                    match = False
                    break
            if not match:
                continue

        hits.append(Hit(chunk=chunk, score=float(score)))

    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]