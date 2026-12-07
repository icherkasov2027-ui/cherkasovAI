from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
import pickle
import numpy as np
from dotenv import load_dotenv

from .documents import Chunk
INDEX_PATH = Path("index.pkl")
load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"


DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD = float(_threshold) if _threshold else None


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
    """Побудувати векторний індекс із чанків та їхніх векторів."""
    return SearchIndex(
        chunks=chunks,
        vectors=vectors,
        model_name=model_name,
    )


def save(index: SearchIndex, path: Path = INDEX_PATH) -> None:
    """Зберегти індекс на диск."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)


def load(path: Path = INDEX_PATH) -> SearchIndex:
    """Завантажити індекс з диска."""
    with open(path, "rb") as f:
        return pickle.load(f)


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
) -> list[tuple[Chunk, float]]:
    """Знайти найподібніші фрагменти за косинусною схожістю."""
    if len(index.vectors) == 0:
        return []

    scores = np.dot(index.vectors, query_vector)
    top_indices = np.argsort(scores)[::-1]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        
        if SIMILARITY_THRESHOLD is not None and score < SIMILARITY_THRESHOLD:
            continue

        results.append((index.chunks[idx], score))

        if len(results) >= top_k:
            break

    return results