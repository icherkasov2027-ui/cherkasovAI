import json
from dataclasses import dataclass
from shop import service


@dataclass
class Context:
    customer_id: str


@dataclass
class ToolResult:
    status: str
    content: dict | list | str | None = None
    reason: str | None = None
    arguments: dict | None = None


def specs() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_orders",
                "description": "Отримати список усіх замовлень поточного клієнта.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_order",
                "description": "Отримати детальну інформацію про конкретне замовлення клієнта (товари, статус, доставку, оплату).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Номер замовлення, наприклад 10412"}
                    },
                    "required": ["order_id"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_products",
                "description": "Пошук товарів у каталозі магазину за назвою, категорією або максимальною ціною.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Ключові слова для пошуку"},
                        "category": {"type": "string", "description": "Категорія товару"},
                        "max_price": {"type": "number", "description": "Максимальна ціна в грн"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                    },
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_product",
                "description": "Отримати картку товару за його артикулом (SKU): опис, гарантія, умови повернення.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string", "description": "Артикул товару (SKU)"}
                    },
                    "required": ["sku"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_stock",
                "description": "Перевірити наявність товару на складі та дату очікуваної поставки.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string", "description": "Артикул товару (SKU)"}
                    },
                    "required": ["sku"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delivery_quote",
                "description": "Розрахувати вартість і строк доставки товарів у вказане місто.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "Місто доставки"},
                        "method": {
                            "type": "string",
                            "enum": ["branch", "courier", "pickup"],
                            "description": "Спосіб доставки: branch, courier або pickup",
                        },
                        "items": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "sku": {"type": "string"},
                                    "quantity": {"type": "integer", "minimum": 1},
                                },
                                "required": ["sku", "quantity"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["city", "method", "items"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_return",
                "description": "Створити заявку на повернення товару з отриманого замовлення.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Номер замовлення"},
                        "sku": {"type": "string", "description": "Артикул товару (SKU)"},
                        "reason": {
                            "type": "string",
                            "enum": ["not_suitable", "defect", "wrong_item", "damaged"],
                            "description": "Причина повернення",
                        },
                        "quantity": {"type": "integer", "minimum": 1, "default": 1},
                        "comment": {"type": "string", "default": ""},
                    },
                    "required": ["order_id", "sku", "reason"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_returns",
                "description": "Переглянути створені заявки на повернення для замовлення.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Номер замовлення"}
                    },
                    "required": ["order_id"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_order",
                "description": "Скасувати замовлення, якщо воно ще в статусі «Готується».",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Номер замовлення"}
                    },
                    "required": ["order_id"],
                    "additionalProperties": False,
                },
            },
        },
    ]


ALLOWED_TOOLS = {s["function"]["name"] for s in specs()}


def _sanitize_order(order: dict) -> dict:
    return {
        "order_id": order.get("order_id"),
        "created_at": order.get("created_at"),
        "status": order.get("status"),
        "status_label": order.get("status_label"),
        "items": order.get("items", []),
        "total": order.get("total"),
        "delivery": order.get("delivery"),
    }


def _check_order_owner(order_id: str, ctx: Context) -> dict | ToolResult:
    order = service.get_order(str(order_id))
    if str(order.get("customer_id")) != str(ctx.customer_id):
        return ToolResult(
            status="rejected",
            content={"error": "Доступ заборонено: замовлення належить іншому клієнту."},
            reason="Спроба доступу до чужого замовлення",
        )
    return order


def call(name: str, raw_arguments: str, ctx: Context) -> ToolResult:
    if name not in ALLOWED_TOOLS:
        return ToolResult(
            status="rejected",
            content={"error": f"Інструмент '{name}' недоступний або не існує."},
            reason=f"Недозволений інструмент: {name}",
        )

    try:
        if isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            args = json.loads(raw_arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError("Аргументи мають бути JSON-об'єктом")
    except Exception as e:
        return ToolResult(
            status="rejected",
            content={"error": f"Некоректний JSON аргументів: {e}"},
            reason="Помилка парсингу аргументів",
        )

    try:
        if name == "list_orders":
            data = service.list_orders(ctx.customer_id)
            return ToolResult(status="ok", content=data, arguments={})

        if name == "get_order":
            order_id = str(args.get("order_id", "")).strip()
            if not order_id:
                return ToolResult(status="rejected", content={"error": "Не вказано order_id"}, reason="Відсутній order_id")
            checked = _check_order_owner(order_id, ctx)
            if isinstance(checked, ToolResult):
                return checked
            return ToolResult(status="ok", content=_sanitize_order(checked), arguments={"order_id": order_id})

        if name == "search_products":
            query = str(args.get("query", ""))
            category = args.get("category")
            max_price = args.get("max_price")
            limit = int(args.get("limit", 10))
            data = service.search_products(query=query, category=category, max_price=max_price, limit=limit)
            return ToolResult(status="ok", content=data, arguments={"query": query, "category": category, "max_price": max_price, "limit": limit})

        if name == "get_product":
            sku = str(args.get("sku", "")).strip()
            if not sku:
                return ToolResult(status="rejected", content={"error": "Не вказано sku"}, reason="Відсутній sku")
            data = service.get_product(sku)
            return ToolResult(status="ok", content=data, arguments={"sku": sku})

        if name == "get_stock":
            sku = str(args.get("sku", "")).strip()
            if not sku:
                return ToolResult(status="rejected", content={"error": "Не вказано sku"}, reason="Відсутній sku")
            data = service.get_stock(sku)
            return ToolResult(status="ok", content=data, arguments={"sku": sku})

        if name == "delivery_quote":
            city = str(args.get("city", "")).strip()
            method = str(args.get("method", "")).strip()
            items = args.get("items", [])
            if not city or not method or not isinstance(items, list) or not items:
                return ToolResult(status="rejected", content={"error": "Неповні параметри доставки"}, reason="Невалідні аргументи delivery_quote")
            data = service.delivery_quote(city=city, method=method, items=items)
            return ToolResult(status="ok", content=data, arguments={"city": city, "method": method, "items": items})

        if name == "create_return":
            order_id = str(args.get("order_id", "")).strip()
            sku = str(args.get("sku", "")).strip()
            reason = str(args.get("reason", "")).strip()
            quantity = int(args.get("quantity", 1))
            comment = str(args.get("comment", ""))
            if not order_id or not sku or not reason:
                return ToolResult(status="rejected", content={"error": "Обов'язкові поля: order_id, sku, reason"}, reason="Неповні аргументи create_return")
            checked = _check_order_owner(order_id, ctx)
            if isinstance(checked, ToolResult):
                return checked
            data = service.create_return(order_id=order_id, sku=sku, reason=reason, quantity=quantity, comment=comment)
            return ToolResult(
                status="ok",
                content=data,
                arguments={"order_id": order_id, "sku": sku, "reason": reason, "quantity": quantity, "comment": comment},
            )

        if name == "list_returns":
            order_id = str(args.get("order_id", "")).strip()
            if not order_id:
                return ToolResult(status="rejected", content={"error": "Не вказано order_id"}, reason="Відсутній order_id")
            checked = _check_order_owner(order_id, ctx)
            if isinstance(checked, ToolResult):
                return checked
            data = service.list_returns(order_id=order_id)
            return ToolResult(status="ok", content=data, arguments={"order_id": order_id})

        if name == "cancel_order":
            order_id = str(args.get("order_id", "")).strip()
            if not order_id:
                return ToolResult(status="rejected", content={"error": "Не вказано order_id"}, reason="Відсутній order_id")
            checked = _check_order_owner(order_id, ctx)
            if isinstance(checked, ToolResult):
                return checked
            data = service.cancel_order(order_id=order_id)
            return ToolResult(status="ok", content=_sanitize_order(data), arguments={"order_id": order_id})

    except service.ShopError as e:
        return ToolResult(
            status="error",
            content={"error": str(e), "code": e.code},
            reason=f"{e.code}: {e}",
            arguments=args,
        )
    except Exception as e:
        return ToolResult(
            status="error",
            content={"error": f"Внутрішня помилка інструмента: {e}"},
            reason=str(e),
            arguments=args,
        )

    return ToolResult(status="error", content={"error": "Невідома помилка"}, reason="Невідома помилка")