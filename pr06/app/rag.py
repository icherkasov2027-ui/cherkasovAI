from __future__ import annotations

import time
from dataclasses import dataclass, field

from .index import Hit, SearchIndex
from .keyword import KeywordIndex
from .retrieval import Source, retrieve
from .llm import generate_answer


@dataclass
class Answer:
    """Результат конвеєра — те, з чим працює веб-рівень."""

    text: str
    found: bool = True
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    elapsed: dict[str, float] = field(default_factory=dict)
    usage: dict | None = None
    model: str | None = None


def answer(
    query: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None = None,
    filters: dict | None = None,
) -> Answer:
    """Обробити запит: знайти релевантні фрагменти та згенерувати відповідь."""
    t0 = time.perf_counter()

    retrieved_hits, sources = retrieve(
        query=query,
        index=index,
        keyword_index=keyword_index,
        filters=filters,
    )
    t_retrieval = time.perf_counter() - t0

    if not retrieved_hits:
        return Answer(
            text="На жаль, у базі знань не знайдено інформації за вашим запитом.",
            found=False,
            sources=[],
            retrieved=[],
            elapsed={"retrieval": round(t_retrieval, 3), "generation": 0.0},
        )

    t1 = time.perf_counter()
    llm_result = generate_answer(query=query, sources=sources)
    t_generation = time.perf_counter() - t1

    return Answer(
        text=llm_result.get("text", ""),
        found=True,
        sources=sources,
        retrieved=retrieved_hits,
        elapsed={
            "retrieval": round(t_retrieval, 3),
            "generation": round(t_generation, 3),
        },
        usage=llm_result.get("usage"),
        model=llm_result.get("model"),
    )