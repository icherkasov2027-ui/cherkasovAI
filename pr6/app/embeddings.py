"""Модуль ембедінгів: єдине місце застосунку, яке знає, яка модель
перетворює текст на вектор і як її викликати.

Цей модуль — той самий, що в ПР5, і тут він лишений заготовкою навмисно.
Замініть файл своєю реалізацією з `pr5/app/` цілком: у ПР6 вона не
змінюється, а лише використовується. Якщо в ПР5 ви перейменували
функції або поля — узгодьте з ними виклики в нових модулях.

Індекс (`app/index.py`) і веб-рівень (`app/main.py`) отримують звідси
готові вектори й не знають, локальна це модель чи API. Замінивши модель
тут, ви не змінюєте решту коду — але маєте перебудувати індекс: вектори
різних моделей непорівнянні.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення з
розділу 2 практичної роботи:

* яку модель узяти й чому саме її: мови, розмірність, довжина входу,
  розмір, швидкість на CPU;
* чи потрібні моделі префікси для запиту й для тексту (у деяких моделей
  запит і документ кодуються по-різному — дивіться картку моделі);
* чи нормалізувати вектори і де — тут чи в індексі;
* як кодувати кілька сотень фрагментів: по одному чи пакетами.

Назва моделі читається з `.env`; значення за замовчуванням — відправна
точка, а не рекомендація.
"""

import os
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# Назва моделі ембедінгів із .env
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

_model = None


def get_model() -> SentenceTransformer:
    """Повернути готову до роботи модель (завантажується лише один раз)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_passages(passages: list[str]) -> np.ndarray:
    """Перетворює список текстових фрагментів на вектори NumPy.

    Для моделей сімейства e5 додається префікс "passage: ".
    """
    if not passages:
        return np.empty((0, 384))

    model = get_model()
    prefixed_passages = [f"passage: {text}" for text in passages]
    embeddings = model.encode(prefixed_passages, normalize_embeddings=True)
    return np.array(embeddings)


def embed_query(query: str) -> np.ndarray:
    """Перетворити пошуковий запит користувача на вектор NumPy.

    Для моделей сімейства e5 додається префікс "query: ".
    """
    if not query:
        return np.empty(384)

    model = get_model()
    prefixed_query = f"query: {query}"
    embedding = model.encode(prefixed_query, normalize_embeddings=True)
    return np.array(embedding)