"""Цикл помічника: від питання клієнта до відповіді, спертої на дані
магазину.

Єдине місце, яке знає послідовність: спитати модель з описами
інструментів (`llm.chat`), виконати виклики, які вона запропонувала
(`tools.call`), повернути їй результати і спитати ще раз — доки вона не
відповість текстом або доки не вичерпано обмеження. Учасники одне про
одного не знають: модель — про сервіс магазину, інструменти — про API
моделі, веб-рівень — ні про що з цього.

Рішення:

* Звертань до моделі не більше `TOOL_MAX_ROUNDS`. Останнє звертання
  робиться з `tool_choice="none"`: модель має відповісти текстом із тим,
  що вже є. Тому 1 — відповідь без інструментів, 2 — один раунд викликів і
  відповідь. Якщо й тоді текст не прийшов, клієнт бачить контрольоване
  повідомлення, а `stopped` на сторінці — `limit` чи `empty`.
* Кілька викликів в одній відповіді: читання виконуємо всі (по черзі),
  зміну — лише одну за раунд; решта змін отримують відмову з поясненням.
  На кожен виклик є результат із його `tool_call_id`, інакше наступний
  запит буде відхилено.
* Якщо модель відмовила після того, як зміна вже виконана, клієнт не
  повинен вирішити, що нічого не сталося: повертається повідомлення про
  виконану дію.
* Збої моделі зводяться до `AssistantError` зі статусом і текстом для
  клієнта; технічні подробиці лишаються в `detail`.
"""

import json
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from . import llm, tools

load_dotenv()

# Скільки разів можна звернутися до моделі за одне питання клієнта.
MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "3"))

LIMIT_TEXT = ("Не вдалося підготувати відповідь за відведену кількість кроків. "
              "Спробуйте сформулювати питання простіше або уточнити його.")
EMPTY_TEXT = "Не вдалося сформувати відповідь. Спробуйте перефразувати питання."

# Вид збою моделі → (HTTP-статус, повідомлення для клієнта).
_LLM_FAILURES = {
    "timeout": (504, "Помічник не встиг відповісти. Спробуйте ще раз."),
    "rate_limit": (429, "Забагато запитів до помічника. Спробуйте за хвилину."),
    "unavailable": (503, "Помічник тимчасово недоступний. Спробуйте пізніше."),
}
_LLM_FAILURE_DEFAULT = (502, "Помічник зараз не може відповісти. Спробуйте пізніше.")


class AssistantError(Exception):
    """Збій, після якого відповіді немає. `status_code` і `message` — для
    веб-рівня; `detail` — технічні подробиці для журналу."""

    def __init__(self, status_code: int, message: str, detail: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.detail = detail


@dataclass
class ToolTrace:
    """Запис про один виклик інструмента — для сторінки й для перевірки.

    `round` — на якому звертанні до моделі його запропоновано (з 1).
    `name` і `arguments` — як їх повернула модель, до будь-яких
    перевірок. `status` і `reason` — що з викликом зробив ваш код.
    `result` — що повернулося моделі. `elapsed` — час виконання, секунди.
    """

    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    """Результат циклу — те, з чим працює веб-рівень.

    `text` — відповідь клієнтові. `calls` — журнал викликів інструментів
    у порядку виконання. `rounds` — скільки разів звертались до моделі.
    `stopped` — чому цикл завершився: `answer` (модель відповіла
    текстом), `limit` (вичерпано обмеження), `empty` (порожня відповідь),
    `model_error` (збій моделі після виконаної зміни). `elapsed` — час за
    видами: `{"model": ..., "tools": ...}`. `usage` — токени запиту й
    відповіді, сумарно за всі звертання.
    """

    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def _add_usage(total: dict, usage: dict | None) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] = total.get(key, 0) + ((usage or {}).get(key) or 0)


def _done_mutation(calls: list[ToolTrace]) -> ToolTrace | None:
    for trace in calls:
        if trace.status == "ok" and tools.is_mutating(trace.name):
            return trace
    return None


def answer(question: str, customer_id: str) -> Answer:
    """Відповісти клієнтові, за потреби викликаючи інструменти.

    `customer_id` — клієнт, який увійшов; його передає веб-рівень, а не
    модель.
    """
    ctx = tools.Context(customer_id=customer_id)
    messages = llm.build_messages(question)
    specs = tools.specs()

    calls: list[ToolTrace] = []
    usage: dict = {}
    time_model = time_tools = 0.0
    model_name = None
    rounds = 0

    def result(text: str, stopped: str) -> Answer:
        return Answer(text=text, calls=calls, rounds=rounds, stopped=stopped,
                      model=model_name,
                      elapsed={"model": round(time_model, 3), "tools": round(time_tools, 3)},
                      usage=usage or None)

    for round_no in range(1, MAX_ROUNDS + 1):
        last = round_no == MAX_ROUNDS
        try:
            reply = llm.chat(messages, specs, tool_choice="none" if last else "auto")
        except llm.LLMError as exc:
            done = _done_mutation(calls)
            if done is not None:
                # Зміну вже виконано: клієнт має про це знати.
                ref = (done.result or {}).get("return_id") if isinstance(done.result, dict) else None
                text = ("Вашу заявку оформлено" + (f" ({ref})" if ref else "") +
                        ", але не вдалося сформувати повну відповідь. "
                        "Деталі дивіться в особистому кабінеті.")
                return result(text, "model_error")
            status, message = _LLM_FAILURES.get(exc.kind, _LLM_FAILURE_DEFAULT)
            raise AssistantError(status, message, f"{exc.kind}: {exc.detail or exc}") from exc

        rounds += 1
        time_model += reply["elapsed"]
        model_name = reply.get("model") or model_name
        _add_usage(usage, reply.get("usage"))

        message = reply["message"]
        messages.append(message)  # як прийшло, зі службовими полями провайдера
        proposed = message.get("tool_calls") or []

        if not proposed:
            text = (message.get("content") or "").strip()
            return result(text, "answer") if text else result(EMPTY_TEXT, "empty")
        if last:
            # Модель просить інструменти, хоча звертання останнє: не виконуємо.
            return result(LIMIT_TEXT, "limit")

        mutated = False
        for tc in proposed:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            raw = fn.get("arguments") or ""
            started = time.perf_counter()
            if tools.is_mutating(name) and mutated:
                res = tools.ToolResult(
                    "rejected",
                    {"error": "rejected", "message": "За один раз виконується лише одна "
                                                     "зміна; цю не виконано. Скажи клієнтові."},
                    "друга зміна в одній відповіді")
            else:
                try:
                    res = tools.call(name, raw, ctx)
                except Exception as exc:  # noqa: BLE001 — захист: call не має кидати
                    res = tools.ToolResult(
                        "error", {"error": "internal", "message": "Внутрішня помилка інструмента."},
                        f"{type(exc).__name__}: {exc}")
                if tools.is_mutating(name) and res.status in ("ok", "error"):
                    mutated = True
            elapsed = time.perf_counter() - started
            time_tools += elapsed

            calls.append(ToolTrace(round=round_no, name=name, arguments=raw,
                                   status=res.status, reason=res.reason,
                                   result=res.content, elapsed=round(elapsed, 4)))
            messages.append({"role": "tool", "tool_call_id": tc.get("id"),
                             "content": json.dumps(res.content, ensure_ascii=False)})

    return result(EMPTY_TEXT, "empty") 