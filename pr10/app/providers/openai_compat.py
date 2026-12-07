"""Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

Єдиний модуль застосунку, який імпортує SDK `openai`. Перетворює наш
`Request` на виклик API, а відповідь і збої API — на `Result`, `Chunk`
і `ProviderError`. Що робити зі збоєм (повторити, почекати, запасний
варіант) вирішує шлюз, не цей файл.

Рішення:
* `max_retries=0`: SDK не повторює мовчки. Повторами керує шлюз, який
  бачить спроби, бюджет часу і запасний варіант.
* Таймаут передається клієнту. Таймаут бездіяльності в streaming рахує
  шлюз, бо він бачить, коли прийшов останній фрагмент.
* `close()` у `finally`: коли споживач перестає читати (скасування,
  таймаут), генератор закривається, і зʼєднання з провайдером теж.
* `ключ` ніколи не потрапляє в `detail` чи `message`: у тексті помилки
  SDK його замінюємо на `***`.
"""

import os
import time
from typing import Iterator

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from .base import Chunk, ProviderError, Request, Result

load_dotenv()

DETAIL_LIMIT = 300
# Чи просити провайдера віддати usage в останньому фрагменті streaming.
# Якщо провайдер відхиляє `stream_options` (400), поставте LLM_STREAM_USAGE=0.
STREAM_USAGE = os.getenv("LLM_STREAM_USAGE", "1") == "1"


def _safe_detail(text: str, api_key: str) -> str:
    """Текст для журналу без ключа і без зайвої довжини."""
    if api_key:
        text = text.replace(api_key, "***")
    return text[:DETAIL_LIMIT]


def _retry_after(exc: Exception) -> float | None:
    """Заголовок Retry-After у секундах. Формат-дата з HTTP не розбираємо:
    тоді шлюз використає свою паузу з експоненційним зростанням."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _usage(obj) -> dict | None:
    """Токени з відповіді або з фрагмента, якщо провайдер їх віддав."""
    if obj is None:
        return None
    return {
        "prompt_tokens": getattr(obj, "prompt_tokens", None),
        "completion_tokens": getattr(obj, "completion_tokens", None),
    }


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, timeout: float, model: str) -> None:
        # Адреса і ключ — з .env, а не з аргументів: шлюз створює провайдера
        # лише з таймаутом і моделлю.
        self.base_url = os.getenv("LLM_BASE_URL")
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.model = model
        self.timeout = timeout
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=0,
        )

    # ---- перетворення винятків SDK на ProviderError ----

    def _convert(self, exc: Exception) -> ProviderError:
        """Один виняток SDK — один вид збою. Порядок важливий: APITimeoutError
        є підкласом APIConnectionError, тому перевіряємо його першим."""
        detail = _safe_detail(f"{type(exc).__name__}: {exc}", self.api_key)

        if isinstance(exc, APITimeoutError):
            return ProviderError("timeout", "Модель довго не відповідає.",
                                 retryable=True, detail=detail)
        if isinstance(exc, RateLimitError):
            return ProviderError("rate_limit", "Забагато запитів до моделі.",
                                 retryable=True, retry_after=_retry_after(exc),
                                 detail=detail)
        if isinstance(exc, AuthenticationError):
            return ProviderError("auth", "Ключ доступу до моделі не прийнято.",
                                 retryable=False, detail=detail)
        if isinstance(exc, BadRequestError):
            return ProviderError("bad_request", "Модель не прийняла запит.",
                                 retryable=False, detail=detail)
        if isinstance(exc, APIConnectionError):
            return ProviderError("unavailable", "Немає зв'язку з моделлю.",
                                 retryable=True, detail=detail)
        if isinstance(exc, InternalServerError):
            return ProviderError("unavailable", "Модель тимчасово недоступна.",
                                 retryable=True, detail=detail)
        if isinstance(exc, APIStatusError):
            code = exc.status_code
            if code == 403:
                return ProviderError("auth", "Доступ до моделі заборонено.",
                                     retryable=False, detail=detail)
            if code >= 500:
                return ProviderError("unavailable", "Модель тимчасово недоступна.",
                                     retryable=True, detail=detail)
        return ProviderError("unknown", "Невідома помилка моделі.",
                             retryable=False, detail=detail)

    # ---- запит ----

    def _create(self, request: Request, stream: bool):
        kwargs = {
            "model": request.model or self.model,
            "messages": request.messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": stream,
        }
        if stream and STREAM_USAGE:
            kwargs["stream_options"] = {"include_usage": True}
        return self.client.chat.completions.create(**kwargs)

    def complete(self, request: Request) -> Result:
        """Отримати відповідь цілком."""
        started = time.monotonic()
        try:
            response = self._create(request, stream=False)
        except Exception as exc:
            raise self._convert(exc) from None

        choice = response.choices[0] if response.choices else None
        text = (choice.message.content or "") if choice else ""
        return Result(
            text=text,
            provider=self.name,
            model=response.model or request.model or self.model,
            usage=_usage(response.usage),
            finish_reason=choice.finish_reason if choice else None,
            elapsed=time.monotonic() - started,
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження."""
        try:
            response = self._create(request, stream=True)
        except Exception as exc:
            raise self._convert(exc) from None

        try:
            for part in response:
                text = ""
                finish = None
                # В останньому фрагменті choices може бути порожнім, а usage — є.
                if part.choices:
                    choice = part.choices[0]
                    text = choice.delta.content or ""
                    finish = choice.finish_reason
                usage = _usage(part.usage) if getattr(part, "usage", None) else None
                if text or finish or usage:
                    yield Chunk(text=text, usage=usage, finish_reason=finish)
        except Exception as exc:
            # GeneratorExit сюди не потрапляє: це BaseException, а не Exception.
            raise self._convert(exc) from None
        finally:
            # Закриває зʼєднання, якщо споживач перестав читати.
            response.close()