"""Підставний провайдер: поводиться як справжній, але без мережі й
ключа — і збоїть тоді, коли ви просите.

Навіщо він потрібен:

* застосунок запускається й демонструється без ключа і без доступу до
  провайдера — у поїзді, на захисті, в автоматичних тестах;
* збої відтворюються на вимогу. Дочекатися справжнього 429 чи обриву
  посеред streaming можна довго; тут вони стаються за налаштуванням;
* безкоштовний ліміт ключа не витрачається на перевірку кнопок.

Поводитися він має так само, як справжній: ті самі `Result`, `Chunk`,
`ProviderError`; фрагменти — із затримкою, а не всі одразу.
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")
RETRY_AFTER = float(os.getenv("MOCK_RETRY_AFTER", "3"))

SAMPLES_PATH = Path(__file__).resolve().parents[2] / "samples" / "requests.json"
WORDS_PER_CHUNK = 3
MID_STREAM_CUT = 3  # після скількох фрагментів обривається потік

_replies_cache: dict[str, str] | None = None


def _load_replies() -> dict[str, str]:
    """Зрозуміти `reply_example` за `request_id` зі зразків."""
    global _replies_cache
    if _replies_cache is None:
        data = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else list(data.values())
        _replies_cache = {}
        for item in items:
            rid = item.get("request_id") or item.get("id")
            reply = item.get("reply_example")
            if rid and reply:
                _replies_cache[rid] = reply
    return _replies_cache


def _reply_text(request: Request) -> str:
    """Текст відповіді. Невідоме звернення не вважаємо помилкою:
    мок повертає позначений рядок, щоб було видно, що зразка немає."""
    rid = request.metadata.get("request_id")
    replies = _load_replies()
    if rid in replies:
        return replies[rid]
    return f"[підставна відповідь: зразка для звернення {rid or 'невідомого'} немає]"


def _prompt_tokens(request: Request) -> int:
    """Приблизна оцінка: близько чотирьох символів на токен."""
    return sum(len(str(m.get("content", ""))) for m in request.messages) // 4


def _failure(kind: str) -> ProviderError:
    """Збій одного з видів, які шлюз вміє розрізняти."""
    if kind == "timeout":
        # Шлюз сам зупиняє чекання за LLM_TIMEOUT. Цей виняток спрацює,
        # лише якщо MOCK_FIRST_DELAY_MS менший за таймаут.
        return ProviderError("timeout", "Модель не відповіла вчасно.",
                             retryable=True, detail="mock: імітація таймауту")
    if kind == "rate_limit":
        return ProviderError("rate_limit", "Забагато запитів до моделі.",
                             retryable=True, retry_after=RETRY_AFTER,
                             detail="mock: 429")
    if kind == "unavailable":
        return ProviderError("unavailable", "Модель тимчасово недоступна.",
                             retryable=True, detail="mock: 503")
    if kind == "auth":
        return ProviderError("auth", "Ключ доступу не прийнято.",
                             retryable=False, detail="mock: 401")
    return ProviderError("unknown", "Невідомий збій.", retryable=False,
                         detail=f"mock: невідомий MOCK_FAILURE_KIND={kind}")


class MockProvider:
    """Провайдер без моделі: канонічні тексти, затримки, збої на вимогу."""

    name = "mock"
    model = "mock-1"

    def complete(self, request: Request) -> Result:
        """Повернути відповідь цілком — з тими самими затримками й
        збоями, що й у `stream`. Скасування тут не підтримується:
        шлюз скасовує через `stream`."""
        started = time.monotonic()
        parts: list[str] = []
        usage = None
        finish = None
        for chunk in self.stream(request):
            parts.append(chunk.text)
            if chunk.usage:
                usage = chunk.usage
            if chunk.finish_reason:
                finish = chunk.finish_reason
        return Result(
            text="".join(parts),
            provider=self.name,
            model=self.model,
            usage=usage,
            finish_reason=finish,
            elapsed=time.monotonic() - started,
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати текст фрагментами з затримкою `DELAY_MS` між ними."""
        text = _reply_text(request)

        failing = FAILURE_RATE > 0 and random.random() < FAILURE_RATE
        kind = FAILURE_KIND if failing else None

        # Перший фрагмент іде з затримкою — як у справжнього провайдера.
        time.sleep(FIRST_DELAY_MS / 1000)

        if kind in ("timeout", "rate_limit", "unavailable", "auth"):
            raise _failure(kind)

        words = text.split(" ")
        pieces = [
            " ".join(words[i:i + WORDS_PER_CHUNK])
            + (" " if i + WORDS_PER_CHUNK < len(words) else "")
            for i in range(0, len(words), WORDS_PER_CHUNK)
        ]
        cut = min(MID_STREAM_CUT, len(pieces) - 1) if kind == "mid_stream" else None

        for i, piece in enumerate(pieces):
            if i > 0:
                time.sleep(DELAY_MS / 1000)
            if cut is not None and i == cut:
                raise ProviderError(
                    "unavailable", "Зʼєднання з моделлю обірвалося.",
                    retryable=True, detail="mock: обрив посеред потоку",
                )
            yield Chunk(text=piece)

        completion_tokens = len(text) // 4
        yield Chunk(
            text="",
            usage={"prompt_tokens": _prompt_tokens(request),
                   "completion_tokens": completion_tokens},
            finish_reason="stop",
        )