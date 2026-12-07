"""Перевірка шлюзу з будь-яким провайдером: mock або openai.

Запуск із папки pr10:
    python check_gateway.py
"""

import time

from app.gateway import generate
from app.providers.base import ProviderError, Request

req = Request(
    messages=[{"role": "user", "content": "Напиши коротке привітання клієнтові."}],
    max_tokens=200,
    temperature=0.3,
    metadata={"request_id": "d01"},
)

pieces: list[str] = []
first_at: float | None = None
started = time.monotonic()


def on_delta(text: str) -> None:
    global first_at
    if first_at is None:
        first_at = time.monotonic() - started
    pieces.append(text)


def on_status(s: dict) -> None:
    print("  статус:", s)


try:
    result = generate(
        req,
        on_delta=on_delta,
        on_status=on_status,
        is_cancelled=lambda: False,
    )
    first = round(first_at, 2) if first_at is not None else None
    print(
        f"OK provider={result.provider} model={result.model} "
        f"fallback={result.fallback} символів={len(''.join(pieces))} "
        f"перший_фрагмент={first} с разом={round(result.elapsed or 0, 2)} с "
        f"usage={result.usage}"
    )
except ProviderError as e:
    print(
        f"ПОМИЛКА kind={e.kind} retryable={e.retryable} "
        f"частина_тексту={len(''.join(pieces))} символів"
    )