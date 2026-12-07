from __future__ import annotations
import time
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from app.images import prepare_image
from app.llm import extract_from_image
from app.rules import check_rules, Issue

logger = logging.getLogger(__name__)


@dataclass
class Result:
    decision: str
    reasons: List[str]
    document: Optional[Dict[str, Any]]
    issues: List[Issue] = field(default_factory=list)
    image: Dict[str, Any] = field(default_factory=dict)
    model: str = ""
    elapsed: Dict[str, float] = field(default_factory=dict)
    usage: Dict[str, int] = field(default_factory=dict)


def mask_iban(iban: Optional[str]) -> str:
    if not iban or len(iban) < 10:
        return "***"
    cleaned = iban.replace(" ", "")
    return f"{cleaned[:4]}****{cleaned[-4:]}"


def format_document_dict(invoice) -> dict:
    """Форматує Decimal-значення як рядки з 2 знаками після коми для красивого відображення."""
    raw = invoice.model_dump()
    for k in ("total_without_vat", "vat", "total"):
        if raw.get(k) is not None:
            raw[k] = f"{raw[k]:.2f}"
    for it in raw.get("items", []):
        if it.get("quantity") is not None:
            q = it["quantity"]
            it["quantity"] = int(q) if q == int(q) else float(q)
        for mk in ("price", "amount"):
            if it.get(mk) is not None:
                it[mk] = f"{it[mk]:.2f}"
    return raw


def process(content: bytes, filename: str = "") -> Result:
    prep = prepare_image(content, filename)

    image_info = {
        "original": {"width": prep.original_size[0], "height": prep.original_size[1]},
        "sent": {"width": prep.prepared_size[0], "height": prep.prepared_size[1], "bytes": prep.sent_bytes},
        "format": prep.format,
    }

    invoice, llm_meta = extract_from_image(prep.data_url, filename)

    t_rules = time.perf_counter()
    issues = check_rules(invoice)
    rules_time_sec = round(time.perf_counter() - t_rules, 4)

    # 4. Ухвалення рішення в коді
    doc_type_clean = (invoice.document_type or "").strip().lower()
    if doc_type_clean not in ("рахунок", "рахунок на оплату", "invoice"):
        decision = "reject"
        reasons = [iss.message for iss in issues] or [f"Це не рахунок на оплату ({invoice.document_type})."]
    elif not invoice.items and invoice.total is None and invoice.supplier.code is None:
        decision = "reject"
        reasons = ["З документа не вдалося вилучити жодних реквізитів рахунку."]
    elif issues:
        decision = "review"
        reasons = [iss.message for iss in issues]
    else:
        decision = "auto"
        reasons = ["Усі обов'язкові поля на місці, контрольні суми, арифметика та довідник постачальників зійшлися."]

    logger.info(
        "Processed file=%s decision=%s issues=%d supplier_iban=%s",
        filename,
        decision,
        len(issues),
        mask_iban(invoice.supplier.iban if invoice.supplier else None),
    )

    doc_dict = format_document_dict(invoice)

    return Result(
        decision=decision,
        reasons=reasons,
        document=doc_dict,
        issues=issues,
        image=image_info,
        model=llm_meta.get("model", ""),
        elapsed={
            "prepare": prep.prep_time_sec,
            "extract": llm_meta.get("llm_time_sec", 0.0),
            "rules": rules_time_sec,
        },
        usage={
            "prompt_tokens": llm_meta.get("prompt_tokens", 0),
            "completion_tokens": llm_meta.get("completion_tokens", 0),
        },
    )