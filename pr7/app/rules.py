from __future__ import annotations
import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import List
from app.schema import ExtractedInvoice

REF_DIR = Path(__file__).resolve().parent.parent / "reference"


@dataclass
class Issue:
    rule: str
    field: str
    severity: str
    message: str


def load_reference():
    company = {}
    suppliers = []
    comp_file = REF_DIR / "company.json"
    supp_file = REF_DIR / "suppliers.json"
    if comp_file.exists():
        company = json.loads(comp_file.read_text(encoding="utf-8"))
    if supp_file.exists():
        suppliers = json.loads(supp_file.read_text(encoding="utf-8"))
    return company, suppliers


def validate_iban(iban: str) -> tuple[bool, str]:
    """Перевірка українського IBAN за стандартом ISO 13616 (mod 97)."""
    if not iban:
        return False, "IBAN відсутній."
    cleaned = iban.replace(" ", "").upper()
    if not cleaned.startswith("UA"):
        return False, "IBAN має починатися з 'UA'."
    if len(cleaned) != 29:
        return False, f"Український IBAN має містити 29 символів (отримано {len(cleaned)})."
    if not cleaned[2:].isdigit():
        return False, "Після 'UA' в IBAN мають бути лише цифри."

    rearranged = cleaned[4:] + cleaned[:4]
    numeric_str = ""
    for ch in rearranged:
        if ch.isdigit():
            numeric_str += ch
        else:
            numeric_str += str(ord(ch) - 55)

    if int(numeric_str) % 97 != 1:
        return False, "Контрольна сума IBAN не сходиться (залишок mod 97 != 1)."
    return True, ""


def validate_edrpou(code: str) -> tuple[bool, str]:
    """Перевірка 8-значного коду ЄДРПОУ за контрольним розрядом."""
    digits = [int(d) for d in code]
    val = int(code)
    if 30000000 < val < 60000000:
        w1 = [7, 1, 2, 3, 4, 5, 6]
        w2 = [9, 3, 4, 5, 6, 7, 8]
    else:
        w1 = [1, 2, 3, 4, 5, 6, 7]
        w2 = [3, 4, 5, 6, 7, 8, 9]

    s = sum(d * w for d, w in zip(digits[:7], w1))
    rem = s % 11
    if rem == 10:
        s = sum(d * w for d, w in zip(digits[:7], w2))
        rem = s % 11
        if rem == 10:
            rem = 0

    if rem != digits[7]:
        return False, f"Невірний контрольний розряд ЄДРПОУ (очікувався {rem}, у документі {digits[7]})."
    return True, ""


def validate_rnokpp(code: str) -> tuple[bool, str]:
    """Перевірка 10-значного РНОКПП (ІПН ФОП)."""
    weights = [-1, 5, 7, 9, 4, 6, 10, 5, 7]
    digits = [int(d) for d in code]
    s = sum(d * w for d, w in zip(digits[:9], weights))
    rem = (s % 11) % 10
    if rem != digits[9]:
        return False, f"Невірний контрольний розряд РНОКПП (очікувався {rem}, у документі {digits[9]})."
    return True, ""


def validate_tax_code(code: str, field_label: str) -> tuple[bool, str]:
    if not code:
        return False, f"Код {field_label} відсутній."
    cleaned = code.strip()
    if not cleaned.isdigit():
        return False, f"Код {field_label} має містити лише цифри."
    if len(cleaned) == 8:
        return validate_edrpou(cleaned)
    elif len(cleaned) == 10:
        return validate_rnokpp(cleaned)
    else:
        return False, f"Код {field_label} має містити 8 (ЄДРПОУ) або 10 (РНОКПП) цифр."


def check_rules(invoice: ExtractedInvoice) -> List[Issue]:
    issues: List[Issue] = []
    company_ref, suppliers_ref = load_reference()

    doc_type_clean = (invoice.document_type or "").strip().lower()
    if doc_type_clean not in ("рахунок", "рахунок на оплату", "invoice"):
        issues.append(Issue(
            rule="document_type",
            field="document_type",
            severity="error",
            message=f"Документ не є рахунком на оплату (виявлено: '{invoice.document_type}')."
        ))
        return issues

    required_checks = [
        ("number", invoice.number, "Відсутній номер рахунку."),
        ("date", invoice.date, "Відсутня дата рахунку."),
        ("supplier.name", invoice.supplier.name, "Відсутня назва постачальника."),
        ("supplier.code", invoice.supplier.code, "Відсутній код постачальника."),
        ("supplier.iban", invoice.supplier.iban, "Відсутній IBAN постачальника."),
        ("buyer.name", invoice.buyer.name, "Відсутня назва покупця."),
        ("buyer.code", invoice.buyer.code, "Відсутній код покупця."),
        ("total_without_vat", invoice.total_without_vat, "Відсутня сума без ПДВ (total_without_vat)."),
        ("total", invoice.total, "Відсутня загальна сума до сплати (total)."),
    ]
    for field_name, val, msg in required_checks:
        if val is None or (isinstance(val, str) and not val.strip()):
            issues.append(Issue(rule="missing_required", field=field_name, severity="error", message=msg))

    if not invoice.items:
        issues.append(Issue(rule="missing_required", field="items", severity="error", message="Таблиця позицій порожня."))

    if invoice.supplier.iban:
        ok, msg = validate_iban(invoice.supplier.iban)
        if not ok:
            issues.append(Issue(rule="iban_checksum", field="supplier.iban", severity="error", message=msg))

    if invoice.supplier.code:
        ok, msg = validate_tax_code(invoice.supplier.code, "постачальника")
        if not ok:
            issues.append(Issue(rule="supplier_code", field="supplier.code", severity="error", message=msg))

    if invoice.buyer.code:
        ok, msg = validate_tax_code(invoice.buyer.code, "покупця")
        if not ok:
            issues.append(Issue(rule="buyer_code", field="buyer.code", severity="error", message=msg))

    expected_buyer_code = str(company_ref.get("code") or company_ref.get("edrpou") or "44172914").strip()
    if invoice.buyer.code and invoice.buyer.code.strip() != expected_buyer_code:
        issues.append(Issue(
            rule="buyer",
            field="buyer.code",
            severity="error",
            message=f"Рахунок виставлено іншому покупцеві: '{invoice.buyer.name}' (код {invoice.buyer.code}, очікувався {expected_buyer_code})."
        ))
    elif invoice.buyer.name and "сузір" not in invoice.buyer.name.lower():
        issues.append(Issue(
            rule="buyer",
            field="buyer.name",
            severity="error",
            message=f"Покупець '{invoice.buyer.name}' не є ТОВ «Сузірʼя Рітейл»."
        ))

    if invoice.supplier.code and suppliers_ref:
        supp_list = suppliers_ref if isinstance(suppliers_ref, list) else suppliers_ref.get("suppliers", [])
        matched_supp = None
        for s in supp_list:
            s_code = str(s.get("code") or s.get("edrpou") or s.get("rnokpp") or "").strip()
            if s_code == invoice.supplier.code.strip():
                matched_supp = s
                break

        if not matched_supp:
            issues.append(Issue(
                rule="supplier_registry",
                field="supplier.code",
                severity="error",
                message=f"Постачальника з кодом {invoice.supplier.code} немає в довіднику."
            ))
        else:
            known_iban = str(matched_supp.get("iban") or "").replace(" ", "").upper()
            doc_iban = (invoice.supplier.iban or "").replace(" ", "").upper()
            if known_iban and doc_iban and known_iban != doc_iban:
                issues.append(Issue(
                    rule="iban_registry",
                    field="supplier.iban",
                    severity="error",
                    message=f"IBAN у рахунку ({doc_iban}) не збігається з IBAN постачальника у довіднику ({known_iban}). Підозра на підміну реквізитів!"
                ))

    inv_date_obj = None
    if invoice.date:
        try:
            inv_date_obj = datetime.strptime(invoice.date.strip(), "%Y-%m-%d").date()
            if inv_date_obj > date(2026, 12, 31):
                issues.append(Issue(
                    rule="date",
                    field="date",
                    severity="error",
                    message=f"Дата рахунку ({invoice.date}) з майбутнього."
                ))
        except ValueError:
            issues.append(Issue(
                rule="date",
                field="date",
                severity="error",
                message=f"Некоректна дата рахунку: {invoice.date}."
            ))

    if invoice.valid_until:
        try:
            due_date_obj = datetime.strptime(invoice.valid_until.strip(), "%Y-%m-%d").date()
            if inv_date_obj and due_date_obj < inv_date_obj:
                issues.append(Issue(
                    rule="date",
                    field="valid_until",
                    severity="error",
                    message=f"Строк дії ({invoice.valid_until}) раніше за дату рахунку ({invoice.date})."
                ))
        except ValueError:
            issues.append(Issue(
                rule="date",
                field="valid_until",
                severity="error",
                message=f"Некоректний формат строку дії: {invoice.valid_until}."
            ))

    tol = Decimal("0.01")
    lines_sum = Decimal("0.00")
    all_lines_valid = True

    for idx, item in enumerate(invoice.items):
        if item.quantity is None or item.price is None or item.amount is None:
            issues.append(Issue(
                rule="missing_required",
                field=f"items.{idx}.amount",
                severity="error",
                message=f"Рядок {idx + 1}: відсутня кількість, ціна або сума."
            ))
            all_lines_valid = False
            continue

        expected_line_amt = (item.quantity * item.price).quantize(Decimal("0.01"))
        if abs(expected_line_amt - item.amount) > tol:
            issues.append(Issue(
                rule="arithmetic_line",
                field=f"items.{idx}.amount",
                severity="error",
                message=f"Помилка в рядку {idx + 1} ('{item.name}'): {item.quantity} × {item.price} = {expected_line_amt}, але надруковано {item.amount}."
            ))
        lines_sum += item.amount

    if all_lines_valid and invoice.items and invoice.total_without_vat is not None:
        if abs(lines_sum - invoice.total_without_vat) > tol:
            issues.append(Issue(
                rule="arithmetic_subtotal",
                field="total_without_vat",
                severity="error",
                message=f"Сума рядків ({lines_sum}) не дорівнює 'Разом без ПДВ' ({invoice.total_without_vat})."
            ))

    if invoice.total_without_vat is not None and invoice.total is not None:
        vat_val = invoice.vat if invoice.vat is not None else Decimal("0.00")
        expected_vat_20 = (invoice.total_without_vat * Decimal("0.20")).quantize(Decimal("0.01"))
        if vat_val != Decimal("0.00") and abs(vat_val - expected_vat_20) > tol:
            issues.append(Issue(
                rule="arithmetic_vat",
                field="vat",
                severity="error",
                message=f"Сума ПДВ ({vat_val}) не дорівнює 20% від {invoice.total_without_vat} ({expected_vat_20})."
            ))

        if abs((invoice.total_without_vat + vat_val) - invoice.total) > tol:
            issues.append(Issue(
                rule="arithmetic_total",
                field="total",
                severity="error",
                message=f"Разом без ПДВ ({invoice.total_without_vat}) + ПДВ ({vat_val}) не дорівнює 'Усього до сплати' ({invoice.total})."
            ))

    return issues