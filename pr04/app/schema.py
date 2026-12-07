from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

class TopicEnum(str, Enum):
    DELIVERY = "Доставка"
    PAYMENT = "Оплата"
    RETURNS = "Повернення та гарантія"
    SCHEDULE = "Графік роботи"
    OTHER = "Інше"

class AssistantResponse(BaseModel):
    client_response: str = Field(
        description="Текст відповіді клієнтові зрозумілою мовою"
    )
    topic: TopicEnum = Field(
        description="Тема звернення з фіксованого переліку"
    )
    based_on_rules: bool = Field(
        description="Чи ґрунтується відповідь на правилах магазину z context.md"
    )
    needs_clarification: bool = Field(
        description="Чи потрібні додаткові уточнення від клієнта"
    )
    transfer_to_operator: bool = Field(
        description="Чи потрібно передати розмову оператору людини"
    )
    order_number: Optional[str] = Field(
        default=None,
        description="Номер замовлення, якщо клієнт його назвав (наприклад, ORD-12345)"
    )