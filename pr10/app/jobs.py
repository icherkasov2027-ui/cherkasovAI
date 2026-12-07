"""Фонові задачі: чернетка генерується не в HTTP-запиті, а окремо.

`POST /api/drafts` повертається одразу з номером чернетки, а робота
триває у фоні. Сторінка дізнається про стан через потік подій
(`GET /api/drafts/{id}/events`) або знімок (`GET /api/drafts/{id}`) і
може скасувати роботу (`POST /api/drafts/{id}/cancel`).

Модуль не знає, як влаштований шлюз і з чого складається запит: він
викликає `drafting.build_request` і `gateway.generate`, а сам веде
стан чернетки, події і скасування.

Правила, яких дотримуємось:
* кожна зміна статусу й подія записуються під одним замком, тому
  знімок і потік ніколи не розходяться;
* кінцевий статус (`done`, `failed`, `cancelled`) ставиться один раз;
  після нього чернетка не змінюється;
* скасування атомарне відносно завершення: або чернетку встигли
  скасувати (тоді вона `cancelled`), або вона вже `done` і `cancel`
  відмовляє з `AlreadyFinished`. Третього варіанту немає;
* жоден виняток не лишає чернетку в `running`.
"""

import datetime
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

from . import drafting, gateway
from .providers.base import ProviderError

log = logging.getLogger("jobs")

# Статуси, після яких подій більше не буде.
TERMINAL = {"done", "failed", "cancelled"}

# Скільки завершених чернеток тримати в памʼяті. Незавершені не чіпаємо.
MAX_KEPT = int(os.getenv("JOBS_MAX_KEPT", "200"))


@dataclass
class Draft:
    """Стан однієї чернетки — те, що зберігається в реєстрі і йде на
    сторінку як знімок.

    `status` — `queued`, `running`, `done`, `failed`, `cancelled`.
    `text` — накопичений текст. `attempts`, `provider`, `model`,
    `fallback` — звідки взявся результат. `error` — остаточна помилка:
    `kind`, `message`, `retryable`. `elapsed` — секунди:
    `{"first_token": 0.8, "total": 4.1}`. `warnings` — зауваження з
    `drafting.check`. `events` — журнал подій для потоку; у знімок не
    входить.
    """

    draft_id: str
    request_id: str
    client: str
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


class NotFound(Exception):
    """Немає такої чернетки."""


class AlreadyFinished(Exception):
    """Чернетка вже в кінцевому статусі, скасовувати нічого."""

    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


_drafts: dict[str, Draft] = {}
_order: list[str] = []
_flags: dict[str, threading.Event] = {}  # прапорець скасування на чернетку
_lock = threading.Lock()
_changed = threading.Condition(_lock)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def new_draft(request_id: str, client: str) -> Draft:
    """Створити чернетку зі статусом `queued` і зареєструвати її.
    Роботу не запускає — це справа `start`."""
    draft = Draft(draft_id=uuid.uuid4().hex[:8], request_id=request_id, client=client,
                  created_at=_now(), updated_at=_now())
    with _lock:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
    return draft


def get(draft_id: str) -> Draft | None:
    with _lock:
        return _drafts.get(draft_id)


def list_drafts(limit: int = 50) -> list[Draft]:
    """Чернетки, нові першими."""
    with _lock:
        return [_drafts[i] for i in _order[:limit]]


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    """Віддавати події чернетки, починаючи з номера `since + 1`.

    Спершу — ті, що вже є, потім — нові в міру надходження. Завершується,
    коли чернетка в кінцевому статусі й усі події віддано, або коли
    чернетки немає. Якщо подій немає довше за `heartbeat` секунд, віддає
    `None`: веб-рівень надсилає порожній коментар, щоб зʼєднання не
    закрив проксі і щоб помітити, що клієнт відключився.
    """
    while True:
        with _changed:
            draft = _drafts.get(draft_id)
            if draft is None:
                return
            pending = draft.events[since:]
            if not pending:
                if draft.status in TERMINAL:
                    return
                _changed.wait(timeout=heartbeat)
                pending = draft.events[since:]
        if not pending:
            yield None
            continue
        for event in pending:
            yield event
        since += len(pending)


# ---- запис стану: усе, що змінює чернетку, іде через ці функції ----

def _append_locked(draft: Draft, event: str, data: dict | None) -> None:
    """Додати подію. Викликається лише з утриманим замком."""
    draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
    draft.updated_at = _now()
    _changed.notify_all()


def _update(draft: Draft, event: str, data: dict | None = None, **fields) -> None:
    """Змінити поля чернетки й записати подію — атомарно. Для проміжних
    станів. Після кінцевого статусу нічого не робить."""
    with _changed:
        if draft.status in TERMINAL:
            return
        for name, value in fields.items():
            setattr(draft, name, value)
        _append_locked(draft, event, data)


def _finish(draft: Draft, flag: threading.Event, status: str,
            event: str, data: dict | None = None, **fields) -> None:
    """Поставити кінцевий статус — один раз.

    Перевірка скасування і запис кінцевого статусу йдуть під одним
    замком. Тому чернетка, яку скасували до цього моменту, стає
    `cancelled`, навіть якщо текст уже готовий. А якщо скасування
    прийде після запису, `cancel` побачить `done` і відмовить.
    """
    with _changed:
        if draft.status in TERMINAL:
            return
        if flag.is_set() and status != "cancelled":
            status, event, data = "cancelled", "cancelled", {}
        fields["status"] = status
        for name, value in fields.items():
            setattr(draft, name, value)
        _append_locked(draft, event, data)


# ---- фонова робота ----

def _run(draft: Draft, sample: dict, flag: threading.Event) -> None:
    """Тіло фонової роботи: від звернення до кінцевого статусу.

    Виконується в окремому потоці. Будь-який виняток закінчується
    кінцевим статусом — чернетка не лишається в `running`.
    """
    started = time.monotonic()
    first_token: float | None = None

    if flag.is_set():  # скасували ще в черзі, до старту
        _finish(draft, flag, "cancelled", "cancelled", {})
        return

    _update(draft, "status", {"status": "running"}, status="running")

    def on_status(s: dict) -> None:
        if flag.is_set():
            return
        if s.get("queued"):
            _update(draft, "status", {"status": "queued"}, status="queued")
            return
        fields: dict = {"status": "running"}
        if "attempt" in s:
            fields["attempts"] = s["attempt"]
        if "provider" in s:
            fields["provider"] = s["provider"]
        if s.get("fallback"):
            fields["fallback"] = True
        _update(draft, "status", {"status": "running", **s}, **fields)

    def on_delta(text: str) -> None:
        nonlocal first_token
        if flag.is_set() or not text:
            return
        if first_token is None:
            first_token = round(time.monotonic() - started, 2)
        _update(draft, "delta", {"text": text}, text=draft.text + text)

    try:
        request = drafting.build_request(sample)
        request.metadata.setdefault("request_id", draft.request_id)
        result = gateway.generate(request, on_delta, on_status, flag.is_set)

    except gateway.Cancelled:
        _finish(draft, flag, "cancelled", "cancelled", {})
        return

    except ProviderError as err:
        log.warning("draft %s: kind=%s retryable=%s detail=%s",
                    draft.draft_id, err.kind, err.retryable, err.detail)
        error = {"kind": err.kind, "message": err.message, "retryable": err.retryable}
        _finish(draft, flag, "failed", "error", error, error=error)
        return

    except Exception:
        # Подробиці — в журнал; на сторінку — загальне повідомлення.
        log.exception("draft %s: непередбачений збій", draft.draft_id)
        error = {"kind": "unknown",
                 "message": "Непередбачений збій. Спробуйте ще раз.",
                 "retryable": True}
        _finish(draft, flag, "failed", "error", error, error=error)
        return

    total = round(result.elapsed if result.elapsed is not None
                  else time.monotonic() - started, 2)
    done = {
        "text": result.text,
        "provider": result.provider,
        "model": result.model,
        "usage": result.usage,
        "elapsed": {"first_token": first_token, "total": total},
        "attempts": draft.attempts,
        "fallback": result.fallback,
        "warnings": drafting.check(sample, result.text),
    }
    _finish(draft, flag, "done", "done", done,
            text=result.text, provider=result.provider, model=result.model,
            usage=result.usage, fallback=result.fallback,
            elapsed=done["elapsed"], warnings=done["warnings"])


def start(sample: dict, client: str) -> Draft:
    """Створити чернетку для звернення `sample` і запустити генерацію у
    фоні. Повертає одразу — найімовірніше, ще `queued`.

    Скільки робіт виконується одночасно, вирішує шлюз (`LLM_MAX_CONCURRENT`),
    а не цей модуль: потік просто чекає своєї черги.
    """
    draft = new_draft(sample["id"], client)
    flag = threading.Event()
    with _lock:
        _flags[draft.draft_id] = flag
    _prune()
    threading.Thread(target=_run, args=(draft, sample, flag),
                     name=f"draft-{draft.draft_id}", daemon=True).start()
    return draft


def cancel(draft_id: str) -> Draft:
    """Попросити фонову роботу зупинитися.

    Ставить прапорець; сама робота зупиняється між фрагментами, між
    спробами або в черзі шлюзу. Статус `cancelled` ставить робота, не
    цей виклик — так немає гонки з завершенням.

    Піднімає `NotFound`, якщо чернетки немає, і `AlreadyFinished`, якщо
    вона вже в кінцевому статусі.
    """
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise NotFound(draft_id)
        if draft.status in TERMINAL:
            raise AlreadyFinished(draft.status)
        flag = _flags.get(draft_id)
        if flag is None:
            raise NotFound(draft_id)
        flag.set()
        return draft


# ---- прибирання ----

def _prune() -> None:
    """Прибрати найстаріші завершені чернетки, якщо їх забагато.
    Незавершені не чіпаємо: їх ще треба показати й скасувати."""
    with _lock:
        if len(_order) <= MAX_KEPT:
            return
        for draft_id in reversed(list(_order)):  # від найстаріших
            if len(_order) <= MAX_KEPT:
                break
            if _drafts[draft_id].status in TERMINAL:
                _order.remove(draft_id)
                del _drafts[draft_id]
                _flags.pop(draft_id, None)