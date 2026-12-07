from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"

# Скільки результатів повертати за замовчуванням і чи відсікати слабкі.
# Порожній поріг означає «без порога».
DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None


@dataclass
class Hit:
    """Одне влучення пошуку: фрагмент і оцінка його схожості із запитом."""

    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    """Індекс у памʼяті.

    `vectors` — масив (кількість фрагментів × розмірність); рядок i
    відповідає `chunks[i]`. `model_name` — модель, якою отримано вектори:
    без неї індекс, збудований однією моделлю, мовчки шукатиме векторами
    іншої.
    """

    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    """
    Створює об'єкт пошукового індексу з фрагментів та їхніх векторів.
    """
    return SearchIndex(
        chunks=chunks,
        vectors=vectors,
        model_name=model_name
    )


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    """Зберегти індекс на диск."""
    import json
    
    path.mkdir(parents=True, exist_ok=True)
    
    np.save(path / "vectors.npy", index.vectors)
    
    chunks_data = [
        {"text": c.text, "source": c.source, "metadata": c.metadata} 
        for c in index.chunks
    ]
        
    with open(path / "documents.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_name": index.model_name,
            "chunks": chunks_data
        }, f, ensure_ascii=False, indent=2)


def load(path: Path = INDEX_DIR) -> SearchIndex:
    """Завантажити індекс з диска."""
    import json
    
    vectors_path = path / "vectors.npy"
    docs_path = path / "documents.json"
    
    if not vectors_path.exists() or not docs_path.exists():
        raise FileNotFoundError(f"Індекс не знайдено у {path}. Спочатку запустіть ingest.py")
        
    vectors = np.load(vectors_path)
    
    with open(docs_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    chunks = [Chunk(**c) for c in data["chunks"]]
    
    return SearchIndex(
        chunks=chunks,
        vectors=vectors,
        model_name=data["model_name"]
    )


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
) -> list[Hit]:
    """Знайти фрагменти, найближчі до вектора запиту.

    `filters` — умови на метадані фрагмента, наприклад
    `{"category": "інструкція", "audience": "клієнти"}`. Як трактувати
    поле з датою і що робити з невідомим полем — ваше рішення.

    Повертає щонайбільше `top_k` влучень, упорядкованих за спаданням
    оцінки. Оцінка — та сама міра схожості, що й для ранжування, і саме
    вона показується користувачеві.
    """
    raise NotImplementedError("search ще не реалізовано")
