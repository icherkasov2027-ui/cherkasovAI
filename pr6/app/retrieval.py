from __future__ import annotations

import os
from dataclasses import dataclass
import numpy as np
from dotenv import load_dotenv

from .documents import Chunk
from .embeddings import embed_query
from .index import Hit, SearchIndex
from .keyword import KeywordIndex, search as keyword_search

load_dotenv()

CONTEXT_CHUNKS = int(os.getenv("RAG_CONTEXT_CHUNKS", "4"))
CONTEXT_BUDGET = int(os.getenv("RAG_CONTEXT_BUDGET", "1500"))


@dataclass
class Source:
    """Окреме джерело, яке передається для формування відповіді LLM та відображення у веб-інтерфейсі."""

    ref: str
    chunk: Chunk
    score: float

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def source(self) -> str:
        return self.chunk.source


def retrieve(
    query: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None = None,
    filters: dict | None = None,
    top_k: int = CONTEXT_CHUNKS,
) -> tuple[list[Hit], list[Source]]:
    """Знайти релевантні фрагменти за допомогою векторного пошуку."""
    if not query or not index.chunks:
        return [], []

    # 1. Отримуємо вектор пошукового запиту
    query_vector = embed_query(query)
    query_vec = np.array(query_vector)

    # 2. Обчислюємо косинусну схожість векторів
    scores = np.dot(index.vectors, query_vec)

    # 3. Формуємо список результатів (Hits) з урахуванням фільтрів
    hits: list[Hit] = []
    for chunk, score in zip(index.chunks, scores):
        if filters:
            match = True
            for k, v in filters.items():
                if chunk.metadata.get(k) != v:
                    match = False
                    break
            if not match:
                continue

        hits.append(Hit(chunk=chunk, score=float(score)))

    # Сортуємо результати за спаданням релевантності
    hits.sort(key=lambda h: h.score, reverse=True)
    top_hits = hits[:top_k]

    # 4. Формуємо список об'єктів Source з урахуванням CONTEXT_BUDGET
    sources: list[Source] = []
    current_length = 0

    for i, hit in enumerate(top_hits, 1):
        chunk_len = len(hit.chunk.text)
        if current_length + chunk_len > CONTEXT_BUDGET and sources:
            break

        sources.append(
            Source(
                ref=f"[{i}]",
                chunk=hit.chunk,
                score=hit.score,
            )
        )
        current_length += chunk_len

    return top_hits, sources