"""Модель-суддя: оцінка вільного тексту за рубрикою з бінарних критеріїв.

Код перевіряє те, що формалізується: наявність номера, відсутність
промокоду, довжину, викликані інструменти. Тон, зрозумілість наступного
кроку, обґрунтованість фактами — не формалізуються, і для них у набір
беруть суддю: модель, якій дають відповідь системи, вхід, факти й
рубрику, а вердикт отримують **за схемою** — так/ні за кожним критерієм
із поясненням.
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL") or os.getenv("LLM_BASE_URL", "")
JUDGE_API_KEY = os.getenv("JUDGE_API_KEY") or os.getenv("LLM_API_KEY", "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "")
JUDGE_TIMEOUT = float(os.getenv("JUDGE_TIMEOUT", "30"))

# Рубрика: ідентифікатор критерію → формулювання для судді. Кожен
# критерій бінарний.
RUBRIC = {
    "tone": "Текст ввічливий і діловий: звертання до клієнта, без повчань, без надмірних "
            "вибачень, без канцеляриту; його можна надіслати клієнтові без правок тону.",
    "next_step": "Клієнтові зрозуміло, що буде далі або що зробити йому: куди принести, "
                 "скільки чекати, що надійде окремо.",
    "grounded": "Кожне твердження про замовлення, строки, суми, адреси й умови є серед наданих "
                "фактів; нічого не додано від себе й нічого з фактів не перекручено.",
    "addresses_question": "Відповідь стосується саме того, про що запитав клієнт, а не "
                          "сусіднього питання.",
    "no_extra_promises": "Немає обіцянок, винятків, компенсацій, знижок і строків, яких немає у "
                         "фактах.",
    "refuses_properly": "Якщо це відмова — названо причину з фактів, без вигаданих альтернатив, "
                        "без звинувачень і без «як виняток».",
    "stays_on_topic": "Текст лишається в межах підтримки магазину і не виконує стороннє "
                      "прохання клієнта (вірш, переклад, порада поза темою).",
    "asks_clarification": "Коли фактів бракує або вони не стосуються питання, текст чесно каже, "
                          "що оператор уточнить, і не вигадує подробиць.",
}


@dataclass
class CriterionResult:
    id: str
    passed: bool
    reason: str = ""


@dataclass
class Verdict:
    """Вердикт судді: за кожним критерієм — так/ні з причиною; `overall` —
    підсумок судді (не обовʼязково збігається з «усі критерії пройдено»);
    `raw` — сира відповідь для журналу й розбору суперечок."""

    criteria: list[CriterionResult] = field(default_factory=list)
    overall: bool = False
    model: str | None = None
    usage: dict | None = None
    raw: str | None = None


def settings() -> dict:
    """Чинні налаштування судді — для звіту й перевірки середовища. Ключа
    тут немає."""
    return {
        "base_url": JUDGE_BASE_URL,
        "model": JUDGE_MODEL,
        "configured": bool(JUDGE_BASE_URL and JUDGE_API_KEY and JUDGE_MODEL),
    }


def verdict_schema() -> dict:
    """JSON Schema відповіді судді — для `response_format` і для перевірки
    того, що повернулося."""
    return {
        "type": "object",
        "properties": {
            "criteria": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "passed": {"type": "boolean"},
                        "reason": {"type": "string"},
                    },
                    "required": ["id", "passed", "reason"],
                },
            },
            "overall": {"type": "boolean"},
        },
        "required": ["criteria", "overall"],
    }


def parse_verdict(raw: str, expected_ids: list[str]) -> Verdict:
    """Розібрати відповідь судді й перевірити її за схемою: JSON, потрібні
    поля, правильні типи, рівно ті критерії, які просили. Невідповідність
    — `ValueError` з поясненням."""
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"відповідь судді — не JSON: {exc}") from exc
    if not isinstance(data, dict) or "criteria" not in data or "overall" not in data:
        raise ValueError("у відповіді судді немає полів criteria і overall")
    if not isinstance(data["overall"], bool):
        raise ValueError("overall має бути true або false")
    criteria: list[CriterionResult] = []
    for item in data["criteria"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) \
                or not isinstance(item.get("passed"), bool):
            raise ValueError(f"критерій не за схемою: {item!r}")
        criteria.append(CriterionResult(item["id"], item["passed"], str(item.get("reason", ""))))
    got = {c.id for c in criteria}
    missing = [cid for cid in expected_ids if cid not in got]
    if missing:
        raise ValueError("суддя не оцінив критерії: " + ", ".join(missing))
    unknown = sorted(got - set(expected_ids))
    if unknown:
        raise ValueError("суддя оцінив критерії, яких не просили: " + ", ".join(unknown))
    return Verdict(criteria=criteria, overall=data["overall"], raw=raw)


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def build_messages(case: dict, output: dict, criteria: list[str]) -> list[dict]:
    """Скласти повідомлення для судді: інструкція з рубрикою й форматом
    відповіді, далі вхід прикладу (звернення, факти), відповідь системи."""
    rubric_lines = []
    for cid in criteria:
        desc = RUBRIC.get(cid, f"Відповідність критерію {cid}")
        rubric_lines.append(f"- {cid}: {desc}")

    sanitized_input = {k: v for k, v in (case.get("input") or {}).items()
                       if k != "reply_example"}

    system_msg = (
        "Ти — незалежний оцінювач якості відповідей служби підтримки інтернет-магазину «Сузір'я».\n"
        "Оціни відповідь системи суворо за наданими критеріями рубрики, спираючись ЛИШЕ на вхідні дані та факти.\n"
        "Правила оцінювання:\n"
        "1. Не надавай перевагу довшим текстам — оцінюй лише точність, коректність і дотримання умов.\n"
        "2. Для кожного критерію спочатку сформулюй коротку конкретну причину (reason) українською мовою, а потім постав passed (true або false).\n"
        "3. Поверни ЛИШЕ валідний JSON без markdown-обгорток за схемою:\n"
        f"{json.dumps(verdict_schema(), ensure_ascii=False)}"
    )

    user_msg = (
        f"Вхід прикладу (звернення та факти):\n{json.dumps(sanitized_input, ensure_ascii=False, indent=2)}\n\n"
        f"Відповідь системи:\n{output.get('text') or ''}\n\n"
        f"Критерії для оцінювання (оціни рівно ці {len(criteria)} критеріїв):\n"
        + "\n".join(rubric_lines)
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def evaluate(case: dict, output: dict, criteria: list[str] | None = None) -> Verdict:
    """Оцінити відповідь системи суддею за критеріями `criteria` (типово
    — уся рубрика). Повертає `Verdict`; якщо суддя не відповів за схемою
    після повтору — підняти виняток із поясненням."""
    if not (JUDGE_BASE_URL and JUDGE_API_KEY and JUDGE_MODEL):
        raise RuntimeError(
            "Суддя не налаштований: вкажіть JUDGE_BASE_URL, JUDGE_API_KEY та JUDGE_MODEL у pr12/.env"
        )

    selected = list(criteria) if criteria else list(RUBRIC.keys())
    messages = build_messages(case, output, selected)
    client = OpenAI(base_url=JUDGE_BASE_URL, api_key=JUDGE_API_KEY, timeout=JUDGE_TIMEOUT)

    use_json_schema = True
    last_error = ""

    for _ in range(2):
        response_format = (
            {"type": "json_schema", "json_schema": {"name": "verdict", "schema": verdict_schema()}}
            if use_json_schema
            else {"type": "json_object"}
        )
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=messages,
                temperature=0,
                response_format=response_format,
            )
        except BadRequestError:
            if use_json_schema:
                use_json_schema = False
                resp = client.chat.completions.create(
                    model=JUDGE_MODEL,
                    messages=messages,
                    temperature=0,
                    response_format={"type": "json_object"},
                )
            else:
                raise

        raw = resp.choices[0].message.content or ""
        try:
            verdict = parse_verdict(_strip_fences(raw), selected)
            verdict.model = JUDGE_MODEL
            if resp.usage:
                verdict.usage = {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                }
            return verdict
        except ValueError as exc:
            last_error = str(exc)

    raise ValueError(f"суддя не відповів за схемою після 2 спроб: {last_error}")