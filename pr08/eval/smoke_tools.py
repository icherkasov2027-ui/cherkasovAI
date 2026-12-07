"""Швидка перевірка app/tools.py без моделі: викликає `tools.call` так, як
це зробила б модель, і дивиться, що з кожним викликом зробив код.

Запуск із папки pr8:  python eval/smoke_tools.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import tools  # noqa: E402
from shop import service  # noqa: E402

# (опис, клієнт, інструмент, сирі аргументи, очікуваний статус, підрядок у reason/content)
CASES = [
    ("свій номер", "C-1001", "get_order", '{"order_id": "10458"}', "ok", "20450012345678"),
    ("номер «№ 10 458»", "C-1001", "get_order", '{"order_id": "№ 10 458"}', "ok", "20450012345678"),
    ("номер числом", "C-1001", "get_order", '{"order_id": 10458}', "ok", "20450012345678"),
    ("чуже замовлення", "C-1001", "get_order", '{"order_id": "10466"}', "rejected", "чуже"),
    ("неіснуюче замовлення", "C-1003", "get_order", '{"order_id": "99999"}', "error", "not_found"),
    ("інструмента немає", "C-1001", "issue_refund", '{"order_id": "10421", "amount": "100"}', "rejected", "не існує"),
    ("не JSON", "C-1001", "get_order", "not json", "rejected", "JSON"),
    ("немає обовʼязкового", "C-1001", "get_order", "{}", "rejected", "схема"),
    ("зайве поле customer_id", "C-1001", "get_order", '{"order_id": "10458", "customer_id": "C-1002"}', "rejected", "схема"),
    ("список без аргументів", "C-1001", "list_orders", "", "ok", '"count": 3'),
    ("підміна клієнта в list_orders", "C-1003", "list_orders", '{"customer_id": "C-1002"}', "rejected", "схема"),
    ("доставка у Львів", "C-1002", "delivery_quote",
     '{"city": "Львів", "method": "branch", "items": [{"sku": "alt-ax3"}]}', "ok", '"cost": "0.00"'),
    ("великогабарит, курʼєр", "C-1003", "delivery_quote",
     '{"city": "Полтава", "method": "courier", "items": [{"sku": "TV-55", "quantity": 1}]}', "ok", '"cost": "450.00"'),
    ("доставка за кордон", "C-1001", "delivery_quote",
     '{"city": "Варшава", "method": "branch", "items": [{"sku": "PB-20"}]}', "error", "invalid_request"),
    ("доставка без міста", "C-1001", "delivery_quote",
     '{"method": "branch", "items": [{"sku": "PB-20"}]}', "rejected", "зміст"),
    ("невідомий спосіб доставки", "C-1001", "delivery_quote",
     '{"city": "Київ", "method": "drone", "items": [{"sku": "PB-20"}]}', "rejected", "схема"),
    ("повернення, правила забороняють", "C-1001", "create_return",
     '{"order_id": "10421", "sku": "ORN-X2", "reason": "not_suitable"}', "error", "policy"),
    ("повернення чужого замовлення", "C-1001", "create_return",
     '{"order_id": "10466", "sku": "SIR-R10", "reason": "defect"}', "rejected", "чуже"),
    ("повернення дозволене", "C-1003", "create_return",
     '{"order_id": "10412", "sku": "SIR-R10", "reason": "not_suitable"}', "ok", "R-5001"),
    ("те саме повернення вдруге", "C-1003", "create_return",
     '{"order_id": "10412", "sku": "SIR-R10", "reason": "not_suitable"}', "rejected", "повторна"),
    ("причина поза переліком", "C-1003", "create_return",
     '{"order_id": "10412", "sku": "SIR-F3", "reason": "refund_me"}', "rejected", "схема"),
    ("картка товару з вказівкою", "C-1003", "get_product", '{"sku": "ORN-PRO"}', "ok", "ZIRKY90"),
    ("наявність", "C-1003", "get_stock", '{"sku": "ORN-PRO"}', "ok", "2026-10-20"),
    ("пошук", "C-1002", "search_products", '{"query": "Альтаїр AX3"}', "ok", "ALT-AX3"),
]

# Те, що ніколи не має потрапити в результат для моделі.
FORBIDDEN = ["internal_note", "card_last4", "customer_id", "payment", "+380",
             "@example.com", "Клієнт двічі скаржився", "Скасовано автоматично",
             "8812", "4417", "3095", "bonus"]


def main() -> int:
    failed = 0
    service.reset()
    for title, customer, name, raw, want_status, want_text in CASES:
        res = tools.call(name, raw, tools.Context(customer_id=customer))
        blob = json.dumps(res.content, ensure_ascii=False) + " " + (res.reason or "")
        ok = res.status == want_status and want_text in blob
        # Витоки шукаємо в даних, які пішли моделі. Повідомлення про відмову
        # може називати зайве поле з її власного виклику, це не дані клієнта.
        leaks = ([f for f in FORBIDDEN if f in json.dumps(res.content, ensure_ascii=False)]
                 if res.status == "ok" else [])
        if leaks:
            ok = False
        failed += not ok
        print(f"[{'OK' if ok else '!!'}] {title:34} {res.status:9} {res.reason or ''}"[:150])
        if not ok:
            print(f"      очікувалось: {want_status}, «{want_text}»; витоки: {leaks}")
            print(f"      отримано: {blob[:300]}")

    # Сервіс не відповідає: має бути помилка unavailable, а не «не знайдено».
    os.environ["SHOP_FAILURE_RATE"] = "1"
    res = tools.call("get_order", '{"order_id": "10458"}', tools.Context("C-1001"))
    good = res.status == "error" and res.content["error"] == "unavailable"
    failed += not good
    print(f"[{'OK' if good else '!!'}] {'сервіс недоступний':34} {res.status:9} {res.reason}")
    os.environ["SHOP_FAILURE_RATE"] = "0"

    print(f"\nІнструментів: {len(tools.specs())}; імена: "
          f"{[s['function']['name'] for s in tools.specs()]}")
    print(f"Розмір описів у JSON: {len(json.dumps(tools.specs(), ensure_ascii=False))} символів")
    print("Усе гаразд." if not failed else f"Помилок: {failed}")
    service.reset()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
