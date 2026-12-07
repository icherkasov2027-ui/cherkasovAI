"""Шлюз до моделі: єдиний шлях, яким застосунок звертається до провайдера.

Шлюз сам тримає три таймаути: на першу відповідь (LLM_TIMEOUT), на
бездіяльність між фрагментами (LLM_IDLE_TIMEOUT) і на весь запит разом
зі спробами й паузами (LLM_TOTAL_TIMEOUT). Провайдер працює у фоновому
потоці й передає фрагменти через чергу, тому шлюз може перервати
очікування, навіть якщо провайдер мовчить.

Повторює лише тимчасові збої (`retryable=True`), і не повторює, якщо
людина вже бачить частину тексту: повтор стер би її.
"""

import functools
import logging
import os
import queue
import random
import threading
import time
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Provider, ProviderError, Request, Result

load_dotenv()
log = logging.getLogger("gateway")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))
QUEUE_WAIT = float(os.getenv("LLM_QUEUE_WAIT", "10"))

# Скільки секунд має лишитися бюджету, щоб пауза перед спробою мала сенс.
MIN_ATTEMPT_LEFT = 2.0

MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

# Одночасність на весь застосунок — одна спільна черга звернень.
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)


class Cancelled(Exception):
    """Той, хто просив, передумав. Це не помилка: чернетка стає cancelled."""


def settings() -> dict:
    """Чинні налаштування шлюзу для сторінки й журналу. Ключа тут немає."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


@functools.lru_cache(maxsize=None)
def make_provider(name: str) -> Provider:
    """`mock` — підставний провайдер. `openai` — справжній з MODEL.
    Інша назва — та сама адреса й ключ, але ця модель (для запасного варіанту)."""
    if name == "mock":
        from .providers.mock import MockProvider
        return MockProvider()
    # Імпорт тут, щоб SDK завантажувався лише тоді, коли він справді потрібен.
    from .providers.openai_compat import OpenAICompatProvider
    model = MODEL if name == "openai" else name
    return OpenAICompatProvider(timeout=TIMEOUT, model=model)


def _sleep(seconds: float, is_cancelled: Callable[[], bool]) -> None:
    """Пауза, яку можна перервати скасуванням."""
    end = time.monotonic() + seconds
    while True:
        if is_cancelled():
            raise Cancelled()
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.1, left))


def _take_slot(deadline: float, is_cancelled: Callable[[], bool],
               on_status: Callable[[dict], None]) -> None:
    """Зайняти місце в черзі. Якщо місця немає, чекаємо до QUEUE_WAIT
    (але не довше за бюджет) і показуємо оператору, що він у черзі.
    Якщо місця так і не з'явилося — відмовляємо з `busy`."""
    if _slots.acquire(blocking=False):
        return
    on_status({"queued": True})
    wait_until = min(deadline, time.monotonic() + QUEUE_WAIT)
    while True:
        if is_cancelled():
            raise Cancelled()
        left = wait_until - time.monotonic()
        if _slots.acquire(timeout=max(0.0, min(0.2, left))):
            return
        if time.monotonic() >= wait_until:
            raise ProviderError(
                "busy", "Зараз багато запитів. Спробуйте за хвилину.",
                retryable=True, retry_after=5.0,
                detail=f"черга зайнята {QUEUE_WAIT} с",
            )


def _one_attempt(provider: Provider, request: Request, deadline: float,
                 on_delta: Callable[[str], None],
                 is_cancelled: Callable[[], bool]) -> Result:
    """Одна спроба: провайдер у фоновому потоці, шлюз читає чергу з
    таймаутами на перший фрагмент, на бездіяльність і на весь запит."""
    events: queue.Queue = queue.Queue()
    stop = threading.Event()

    def worker() -> None:
        gen = provider.stream(request)
        try:
            for chunk in gen:
                if stop.is_set():
                    break
                events.put(("chunk", chunk))
            events.put(("done", None))
        except ProviderError as err:
            events.put(("error", err))
        except Exception as err:  # виняток SDK не має виходити назовні
            events.put(("error", ProviderError(
                "unknown", "Непередбачений збій моделі.", detail=repr(err))))
        finally:
            close = getattr(gen, "close", None)
            if close:
                close()

    started = time.monotonic()
    threading.Thread(target=worker, daemon=True).start()

    parts: list[str] = []
    usage = None
    finish = None
    first_at = None
    last = started
    try:
        while True:
            if is_cancelled():
                raise Cancelled()
            now = time.monotonic()
            stage_limit = TIMEOUT if first_at is None else IDLE_TIMEOUT
            if now >= deadline:
                raise ProviderError("timeout", "Модель довго не відповідає.",
                                    retryable=True, detail="таймаут на весь запит")
            if now - last >= stage_limit:
                where = "першого фрагмента" if first_at is None else "бездіяльності"
                raise ProviderError("timeout", "Модель довго не відповідає.",
                                    retryable=True, detail=f"таймаут {where} ({stage_limit} с)")
            wait = max(0.01, min(0.1, stage_limit - (now - last), deadline - now))
            try:
                kind, payload = events.get(timeout=wait)
            except queue.Empty:
                continue

            if kind == "chunk":
                now = time.monotonic()
                if first_at is None:
                    first_at = now
                if payload.usage:
                    usage = payload.usage
                if payload.finish_reason:
                    finish = payload.finish_reason
                if payload.text:
                    parts.append(payload.text)
                    on_delta(payload.text)
                last = now
            elif kind == "done":
                return Result(
                    text="".join(parts), provider=provider.name,
                    model=provider.model, usage=usage, finish_reason=finish,
                    elapsed=time.monotonic() - started,
                )
            else:
                raise payload
    except ProviderError as err:
        # Скільки вже показано людині — потрібно, щоб вирішити, чи можна повторити.
        err.partial_text = "".join(parts)
        raise
    finally:
        stop.set()  # фоновий потік зупиниться на наступному фрагменті


def _with_retries(request: Request, deadline: float,
                  on_delta: Callable[[str], None],
                  on_status: Callable[[dict], None],
                  is_cancelled: Callable[[], bool]) -> Result:
    primary = make_provider(PROVIDER)
    rid = request.metadata.get("request_id")
    err: ProviderError | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if is_cancelled():
            raise Cancelled()
        if time.monotonic() >= deadline:
            err = ProviderError("timeout", "Відповідь не встигла за відведений час.",
                                retryable=True, detail="бюджет часу вичерпано")
            break

        on_status({"attempt": attempt, "max_attempts": MAX_ATTEMPTS,
                   "provider": primary.name})
        try:
            result = _one_attempt(primary, request, deadline, on_delta, is_cancelled)
            log.info("rid=%s спроба %d: успіх, %.2f с", rid, attempt, result.elapsed or 0)
            return result
        except ProviderError as e:
            err = e
            log.warning("rid=%s спроба %d: kind=%s retryable=%s partial=%d detail=%s",
                        rid, attempt, e.kind, e.retryable, len(e.partial_text), e.detail)
            # Не повторюємо: неповторювані збої, вже показаний текст, останню спробу.
            if not e.retryable or e.partial_text or attempt == MAX_ATTEMPTS:
                break

            pause = min(BACKOFF_MAX, BACKOFF_BASE * 2 ** (attempt - 1))
            pause *= random.uniform(0.5, 1.5)
            if e.retry_after is not None:
                pause = max(pause, e.retry_after)
            # Якщо пауза з'їдає весь бюджет, відмовляємо, а не чекаємо.
            if deadline - time.monotonic() < pause + MIN_ATTEMPT_LEFT:
                log.warning("rid=%s пауза %.1f с не вміщується в бюджет", rid, pause)
                break
            on_status({"waiting": round(pause, 1), "next_attempt": attempt + 1})
            _sleep(pause, is_cancelled)

    return _fallback_or_raise(err, request, on_delta, on_status, is_cancelled)


def _fallback_or_raise(err: ProviderError | None, request: Request,
                       on_delta: Callable[[str], None],
                       on_status: Callable[[dict], None],
                       is_cancelled: Callable[[], bool]) -> Result:
    if err is None:
        err = ProviderError("unknown", "Модель не відповіла.", retryable=False)
    # Запасний варіант не запускаємо, якщо він вимкнений або людина вже
    # бачить частину тексту: нова відповідь витерла б її.
    if FALLBACK in ("", "none") or err.partial_text:
        raise err

    rid = request.metadata.get("request_id")
    fb = make_provider(FALLBACK)
    on_status({"fallback": True, "provider": fb.name, "reason": err.kind})
    log.warning("rid=%s запасний варіант: %s (після kind=%s)", rid, FALLBACK, err.kind)
    try:
        # Запасний варіант має одну спробу з власним короткім часом.
        result = _one_attempt(fb, request, time.monotonic() + TIMEOUT,
                              on_delta, is_cancelled)
    except ProviderError as fb_err:
        log.error("rid=%s запасний варіант теж не спрацював: kind=%s detail=%s",
                  rid, fb_err.kind, fb_err.detail)
        raise err  # людині — основна помилка; подробиці запасного — лише в журналі
    result.fallback = True
    return result


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None],
             is_cancelled: Callable[[], bool]) -> Result:
    """Згенерувати відповідь з усіма таймаутами, спробами, чергою й запасним варіантом.

    Повертає `Result` (з полем `fallback`), або піднімає `ProviderError` —
    остаточну, після всіх спроб. Якщо попросили скасувати — піднімає `Cancelled`.
    """
    deadline = time.monotonic() + TOTAL_TIMEOUT
    _take_slot(deadline, is_cancelled, on_status)
    try:
        return _with_retries(request, deadline, on_delta, on_status, is_cancelled)
    finally:
        _slots.release()