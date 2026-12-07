"""Обмеження частоти звертань до власного API.

Ліміт провайдера спільний на весь застосунок, тому один клієнт, який
натискає «скласти чернетку» двадцять разів за хвилину, може спричинити
429 для всіх. Веб-рівень обмежує кожного клієнта до того, як запит дійде
до шлюзу. Це інше обмеження, ніж `MAX_CONCURRENT` у шлюзі: там — скільки
звертань до провайдера виконується одночасно на всіх, тут — скільки
запитів за вікно часу дозволено одному клієнтові.

Алгоритм — кошик жетонів (token bucket). Кожен клієнт має
RATE_LIMIT_PER_MINUTE жетонів; кожне прийняте замовлення бере один,
жетони поповнюються рівномірно. Коли жетонів немає, `acquire` піднімає
RateLimited з `retry_after` — скільки секунд до наступного жетона.

Рішення:
* Відмовляємо одразу з 429 і Retry-After, а не ставимо в чергу. Оператор
  бачить відповідь миттєво і знає, коли пробувати; черга змусила б
  сторінку тримати зʼєднання і показувати невидиме місце в ній.
* Ковзне вікно відхилено: воно зберігає час кожного запиту, а кошик —
  лише два числа на клієнта. Фіксоване вікно пропускає сплеск на стику
  двох вікон, тому теж не підходить.
* Відхилені замовлення жетонів не витрачають. Інакше клієнт, який
  натискає кнопку, сам подовжував би собі очікування.
* Запити, що провалилися з іншої причини (наприклад, невідоме звернення),
  уже пройшли `acquire`, тобто жетон витрачено. Це свідомо: ліміт
  захищає гаманець і провайдера, а не лише успішні генерації.
"""

import math
import os
import threading
import time

from dotenv import load_dotenv

load_dotenv()

PER_MINUTE = max(1, int(os.getenv("RATE_LIMIT_PER_MINUTE", "10")))
REFILL_PER_SEC = PER_MINUTE / 60.0

# Скільки клієнтів тримати в памʼяті. Повні кошики прибираємо, коли їх забагато.
MAX_CLIENTS = 10_000


class RateLimited(Exception):
    """Ліміт вичерпано. `retry_after` — через скільки секунд пробувати."""

    def __init__(self, retry_after: float) -> None:
        super().__init__(f"ліміт вичерпано, повторіть через {retry_after:.0f} с")
        self.retry_after = retry_after


# client -> (кількість жетонів, момент останнього оновлення)
_buckets: dict[str, tuple[float, float]] = {}
_lock = threading.Lock()


def settings() -> dict:
    """Чинні обмеження — для сторінки."""
    return {"per_minute": PER_MINUTE}


def _refilled(tokens: float, last: float, now: float) -> float:
    """Кількість жетонів з урахуванням часу, що минув."""
    return min(float(PER_MINUTE), tokens + (now - last) * REFILL_PER_SEC)


def acquire(client: str) -> None:
    """Зарахувати одне звертання клієнта або підняти `RateLimited`.

    Перевірка і списання жетона відбуваються під одним замком: сторінка
    може надіслати кілька запитів одночасно, і між перевіркою та
    списанням інший потік не повинен устигнути витратити той самий жетон.
    """
    now = time.monotonic()
    with _lock:
        tokens, last = _buckets.get(client, (float(PER_MINUTE), now))
        tokens = _refilled(tokens, last, now)

        if tokens < 1.0:
            _buckets[client] = (tokens, now)
            wait = (1.0 - tokens) / REFILL_PER_SEC
            raise RateLimited(retry_after=math.ceil(wait))

        _buckets[client] = (tokens - 1.0, now)
        _prune_locked(now)


def _prune_locked(now: float) -> None:
    """Прибрати клієнтів з повним кошиком: вони нічим не відрізняються від
    нових, тож пам'ять можна віддати. Викликається лише з утриманим замком."""
    if len(_buckets) <= MAX_CLIENTS:
        return
    full = [c for c, (t, last) in _buckets.items()
            if _refilled(t, last, now) >= PER_MINUTE]
    for c in full:
        del _buckets[c]