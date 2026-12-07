import json
import jsonschema
from pydantic import BaseModel, Field, ValidationError


class ParsedRequest(BaseModel):
    intent: str = Field(
        ...,
        description="Вид звернення: 'return' (повернення), 'cancel' (скасування), 'status' (стан замовлення), 'other' (інше), 'unclear' (незрозуміло або кілька дій одразу)",
    )
    order_id: str | None = Field(
        None,
        description="Номер замовлення (лише цифри/літери), якщо клієнт його назвав, інакше null",
    )
    item_query: str | None = Field(
        None,
        description="Назва або опис товару словами клієнта (для повернення), інакше null",
    )
    reason_category: str | None = Field(
        None,
        description="Категорія причини повернення: 'not_suitable', 'defect', 'wrong_item', 'damaged' або null",
    )
    reason_text: str | None = Field(
        None,
        description="Опис причини словами клієнта або null",
    )
    multiple_actions: bool = Field(
        False,
        description="True, якщо в одному зверненні клієнт просить дві або більше різні дії",
    )


def request_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": ["return", "cancel", "status", "other", "unclear"],
            },
            "order_id": {"type": ["string", "null"]},
            "item_query": {"type": ["string", "null"]},
            "reason_category": {
                "type": ["string", "null"],
                "enum": ["not_suitable", "defect", "wrong_item", "damaged", None],
            },
            "reason_text": {"type": ["string", "null"]},
            "multiple_actions": {"type": "boolean"},
        },
        "required": [
            "intent",
            "order_id",
            "item_query",
            "reason_category",
            "reason_text",
            "multiple_actions",
        ],
        "additionalProperties": False,
    }


def item_select_schema(skus: list[str]) -> dict:
    """Динамічна схема вибору товару виключно з артикулів поточного замовлення."""
    return {
        "type": "object",
        "properties": {
            "sku": {"type": ["string", "null"], "enum": [*skus, None]},
            "confidence": {"type": "string", "enum": ["high", "ambiguous", "none"]},
        },
        "required": ["sku", "confidence"],
        "additionalProperties": False,
    }


def validate(raw: str, schema: dict | None = None) -> dict:
    if not raw or not raw.strip():
        raise ValueError("Модель повернула порожню відповідь замість JSON.")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Відповідь моделі не є коректним JSON: {e}") from e

    target_schema = schema or request_schema()
    try:
        jsonschema.validate(instance=data, schema=target_schema)
    except jsonschema.ValidationError as e:
        raise ValueError(f"JSON не відповідає схемі: {e.message}") from e

    if schema is None:
        try:
            parsed = ParsedRequest.model_validate(data)
            return parsed.model_dump()
        except ValidationError as e:
            raise ValueError(f"Помилка валідації даних розбору: {e}") from e

    return data