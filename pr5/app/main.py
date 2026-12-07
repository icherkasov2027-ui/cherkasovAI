from __future__ import annotations
from typing import Optional, Any
import time
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import embeddings, index, keyword

app = FastAPI(title="Пошук у базі знань — ПР5")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class SearchRequest(BaseModel):
    """Те, що надсилає сторінка.

    `mode` — `semantic`, `keyword` або `both`. `filters` — умови на
    метадані фрагментів, наприклад `{"category": "інструкція"}`; порожній
    словник означає «без фільтрів». `threshold` — поріг схожості для
    семантичного пошуку; `None` — узяти значення з конфігурації.
    """

    query: str
    mode: str = "both"
    top_k: int = index.DEFAULT_TOP_K
    filters: dict = {}
    threshold: Optional[float] = None


def extract_score_and_chunk(hit: Any) -> tuple[float, Any]:
    """Універсальне витягування score та chunk (підтримує як об'єкти Hit, так і кортежі)."""
    if hasattr(hit, "score") and hasattr(hit, "chunk"):
        return float(hit.score), hit.chunk
    if isinstance(hit, (tuple, list)) and len(hit) >= 2:
        if hasattr(hit[0], "text"):  # (chunk, score)
            return float(hit[1]), hit[0]
        if hasattr(hit[0], "chunk"):  # (hit_obj, score)
            return float(hit[1]), hit[0].chunk
        return float(hit[1]), hit[0]
    return getattr(hit, "score", 0.0), getattr(hit, "chunk", hit)


def hit_to_dict(hit: Any) -> dict:
    """Перетворити влучення на те, що піде на сторінку."""
    score, chunk = extract_score_and_chunk(hit)
    return {
        "score": score,
        "text": chunk.text,
        "source": chunk.source,
        "metadata": chunk.metadata,
    }


@app.on_event("startup")
def load_indexes() -> None:
    """Прочитати збудований індекс і зібрати індекс за словами з тих
    самих фрагментів.
    """
    app.state.index = None
    app.state.keyword_index = None
    try:
        app.state.index = index.load()
    except Exception as exc:  # noqa: BLE001 — старт не має падати без індексу
        print(f"Індекс не завантажено: {type(exc).__name__}: {exc}")
        return
    app.state.keyword_index = keyword.build(app.state.index.chunks)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку пошуку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    """Стан індексу: чи збудовано, скільки фрагментів, якою моделлю."""
    idx = app.state.index
    if idx is None:
        return {"ready": False, "hint": "індекс не збудовано — виконайте python ingest.py"}
    sources = {chunk.source for chunk in idx.chunks}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len(sources),
        "model": idx.model_name,
    }


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict:
    """Виконати пошук і повернути влучення обох способів."""
    idx = app.state.index
    result: dict = {"query": payload.query, "semantic": None, "keyword": None, "elapsed": {}}

    if payload.mode in ("semantic", "both"):
        started = time.perf_counter()
        vector = embeddings.embed_query(payload.query)
        hits = index.search(
            idx, vector,
            top_k=payload.top_k,
            filters=payload.filters or None,
        )
        
        thresh = payload.threshold if payload.threshold is not None else getattr(index, "SIMILARITY_THRESHOLD", None)
        if thresh is not None:
            hits = [h for h in hits if extract_score_and_chunk(h)[0] >= thresh]
        
        result["elapsed"]["semantic"] = time.perf_counter() - started
        result["semantic"] = [hit_to_dict(h) for h in hits]

    if payload.mode in ("keyword", "both"):
        started = time.perf_counter()
        hits = keyword.search(
            app.state.keyword_index, payload.query,
            top_k=payload.top_k,
            filters=payload.filters or None,
        )
        result["elapsed"]["keyword"] = time.perf_counter() - started
        result["keyword"] = [hit_to_dict(h) for h in hits]

    return result