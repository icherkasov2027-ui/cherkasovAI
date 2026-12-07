"""Веб-рівень застосунку: сторінка помічника оператора і JSON-ендпоінти.

Тут вирішується, що застосунок приймає від сторінки, що віддає і з яким
HTTP-статусом, і як події фонової роботи стають потоком server-sent events.
Провайдера, спроби й запасний варіант цей файл не знає.

Усі помилки віддаються в одному форматі:
    {"error": {"kind": "...", "message": "...", "retryable": bool, "request_id": "..."}}

Запуск із папки pr10:
    uvicorn app.main:app --reload
"""

import json
import logging
import math
import uuid
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import jobs, limits, samples

log = logging.getLogger("web")
app = FastAPI(title="Помічник оператора — ПР10")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class DraftIn(BaseModel):
    """Замовлення чернетки зі сторінки.

    `request_id` — яке звернення зі зразків. `client` — ідентифікатор для
    обмеження частоти. У справжньому застосунку його взяв би веб-рівень із
    сесії, а не сторінка.
    """

    request_id: str
    client: str = "anonymous"


def error(status: int, kind: str, message: str, *, retryable: bool = False,
          retry_after: float | None = None, detail: str | None = None) -> JSONResponse:
    """Єдиний формат помилки. Ключ, текст винятку й стек сюди не потрапляють —
    вони йдуть у журнал під тим самим `request_id`."""
    rid = uuid.uuid4().hex[:8]
    log.warning("rid=%s status=%d kind=%s detail=%s", rid, status, kind, detail)
    headers = {}
    if retry_after is not None:
        headers["Retry-After"] = str(max(1, math.ceil(retry_after)))
    return JSONResponse(
        {"error": {"kind": kind, "message": message,
                   "retryable": retryable, "request_id": rid}},
        status_code=status,
        headers=headers,
    )


def draft_to_dict(draft: jobs.Draft) -> dict:
    """Знімок чернетки для сторінки. Журнал подій іде лише числом."""
    return {
        "draft_id": draft.draft_id,
        "request_id": draft.request_id,
        "client": draft.client,
        "status": draft.status,
        "text": draft.text,
        "attempts": draft.attempts,
        "provider": draft.provider,
        "model": draft.model,
        "fallback": draft.fallback,
        "error": draft.error,
        "usage": draft.usage,
        "elapsed": draft.elapsed,
        "warnings": list(draft.warnings),
        "created_at": draft.created_at,
        "updated_at": draft.updated_at,
        "events": len(draft.events),
    }


@app.exception_handler(RequestValidationError)
async def bad_body(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Некоректне тіло запиту — 400 у нашому форматі, а не 422 FastAPI."""
    return error(400, "bad_request", "Запит сформовано неправильно.",
                 detail=str(exc.errors()))


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Останній рубіж: жодного винятку назовні, лише загальна помилка."""
    log.exception("непередбачений збій на %s", request.url.path)
    return error(500, "internal", "Сталася внутрішня помилка. Спробуйте ще раз.",
                 retryable=True)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict:
    """Чинні налаштування — щоб сторінка показала, хто відповідає і які
    обмеження діють. Ключа тут немає."""
    from . import gateway
    return {"gateway": gateway.settings(), "limits": limits.settings()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    return [samples.public(s) for s in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn) -> JSONResponse:
    """Замовити чернетку. Повертає одразу, не чекаючи на генерацію.

    Порядок перевірок: звернення існує → клієнт не перевищив ліміт → запуск.
    Збій провайдера сюди не доходить: він стається у фоні і стає подією `error`.
    """
    sample = samples.get(payload.request_id)
    if sample is None:
        return error(400, "unknown_request",
                     f"Звернення «{payload.request_id}» немає в зразках.")

    try:
        limits.acquire(payload.client)
    except limits.RateLimited as e:
        return error(429, "rate_limited",
                     "Забагато замовлень за хвилину. Зачекайте і спробуйте знову.",
                     retryable=True, retry_after=e.retry_after,
                     detail=f"client={payload.client}")

    draft = jobs.start(sample, payload.client)
    return JSONResponse(draft_to_dict(draft), status_code=202)


@app.get("/api/drafts")
def api_drafts() -> list[dict]:
    return [draft_to_dict(d) for d in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
def api_draft(draft_id: str) -> JSONResponse:
    draft = jobs.get(draft_id)
    if draft is None:
        return error(404, "not_found", "Такої чернетки немає.")
    return JSONResponse(draft_to_dict(draft))


@app.get("/api/drafts/{draft_id}/events")
def api_events(draft_id: str, request: Request):
    """Потік подій у форматі server-sent events.

    Перевіряємо чернетку до початку потоку: інакше на неіснуючий номер
    сторінка чекала б подій, яких не буде.
    """
    if jobs.get(draft_id) is None:
        return error(404, "not_found", "Такої чернетки немає.")

    try:
        since = int(request.headers.get("last-event-id") or 0)
    except ValueError:
        since = 0

    def stream() -> Iterator[str]:
        for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
                continue
            payload = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['event']}\ndata: {payload}\n\n"

    return StreamingResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/drafts/{draft_id}/cancel")
def api_cancel(draft_id: str) -> JSONResponse:
    """Скасувати генерацію.

    404 — немає такої чернетки. 409 — вона вже завершена (`done`, `failed`
    або `cancelled`): скасовувати нічого, і повторного виконання теж немає.
    """
    try:
        draft = jobs.cancel(draft_id)
    except jobs.NotFound:
        return error(404, "not_found", "Такої чернетки немає.")
    except jobs.AlreadyFinished as e:
        return error(409, "already_finished",
                     f"Чернетку вже завершено ({e.status}), скасувати не можна.",
                     detail=f"status={e.status}")
    return JSONResponse(draft_to_dict(draft))