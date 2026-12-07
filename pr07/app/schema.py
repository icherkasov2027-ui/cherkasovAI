from __future__ import annotations
from decimal import Decimal, InvalidOperation
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
import re


def parse_decimal(val) -> Optional[Decimal]:
    if val is None or val == "":
        return None
    if isinstance(val, Decimal):
        return val.quantize(Decimal("0.01"))
    if isinstance(val, (int, float)):
        return Decimal(str(val)).quantize(Decimal("0.01"))
    if isinstance(val, str):
        cleaned = val.replace(" ", "").replace("\u00a0", "").replace(",", ".")
        cleaned = re.sub(r"[^\d.-]", "", cleaned)
        if not cleaned or cleaned in ("-", "."):
            return None
        try:
            return Decimal(cleaned).quantize(Decimal("0.01"))
        except InvalidOperation:
            raise ValueError(f"Некоректний формат суми: {val}")
    raise ValueError(f"Непідтримуваний тип для суми: {type(val)}")


def parse_qty(val) -> Optional[Decimal]:
    if val is None or val == "":
        return None
    if isinstance(val, Decimal):
        return val
    if isinstance(val, (int, float)):
        return Decimal(str(val))
    if isinstance(val, str):
        cleaned = val.replace(" ", "").replace("\u00a0", "").replace(",", ".")
        cleaned = re.sub(r"[^\d.-]", "", cleaned)
        if not cleaned or cleaned in ("-", "."):
            return None
        try:
            return Decimal(cleaned)
        except InvalidOperation:
            raise ValueError(f"Некоректний формат кількості: {val}")
    raise ValueError(f"Непідтримуваний тип: {type(val)}")


class LineItem(BaseModel):
    name: Optional[str] = Field(None, description="Найменування товару чи послуги")
    unit: Optional[str] = Field(None, description="Одиниця виміру (шт, уп тощо)")
    quantity: Optional[Decimal] = Field(None, description="Кількість")
    price: Optional[Decimal] = Field(None, description="Ціна за одиницю без ПДВ")
    amount: Optional[Decimal] = Field(None, description="Сума за рядком без ПДВ")

    @field_validator("quantity", mode="before")
    @classmethod
    def validate_qty(cls, v):
        return parse_qty(v)

    @field_validator("price", "amount", mode="before")
    @classmethod
    def validate_money(cls, v):
        return parse_decimal(v)


class SupplierParty(BaseModel):
    name: Optional[str] = Field(None, description="Назва постачальника")
    code: Optional[str] = Field(None, description="Код ЄДРПОУ (8 цифр) або РНОКПП (10 цифр)")
    iban: Optional[str] = Field(None, description="Номер рахунку IBAN")


class BuyerParty(BaseModel):
    name: Optional[str] = Field(None, description="Назва покупця")
    code: Optional[str] = Field(None, description="Код ЄДРПОУ або РНОКПП покупця")


class ExtractedInvoice(BaseModel):
    document_type: str = Field(
        "рахунок",
        description="Тип документа: 'рахунок', 'видаткова накладна' або 'інше'"
    )
    number: Optional[str] = Field(None, description="Номер документа")
    date: Optional[str] = Field(None, description="Дата документа у форматі YYYY-MM-DD")
    valid_until: Optional[str] = Field(None, description="Строк дії / оплатити до (YYYY-MM-DD) або null")

    supplier: SupplierParty = Field(default_factory=SupplierParty)
    buyer: BuyerParty = Field(default_factory=BuyerParty)

    items: List[LineItem] = Field(default_factory=list)

    total_without_vat: Optional[Decimal] = Field(None, description="Разом без ПДВ")
    vat: Optional[Decimal] = Field(None, description="Сума ПДВ")
    total: Optional[Decimal] = Field(None, description="Усього до сплати")

    @field_validator("total_without_vat", "vat", "total", mode="before")
    @classmethod
    def validate_totals(cls, v):
        return parse_decimal(v)