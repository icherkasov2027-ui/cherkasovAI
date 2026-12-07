from __future__ import annotations
import os
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

_model = None

def get_model() -> SentenceTransformer:
    """Повернути готову до роботи модель."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def embed_passages(texts: list[str]) -> np.ndarray:
    """Генерує косинусно-нормовані ембединги для списку чанків."""
    model = get_model()
    formatted_texts = [f"passage: {t}" for t in texts]
    return model.encode(formatted_texts, normalize_embeddings=True)

def embed_query(text: str) -> np.ndarray:
    """Генерує косинусно-нормований ембединг для пошукового запиту."""
    model = get_model()
    return model.encode(f"query: {text}", normalize_embeddings=True)