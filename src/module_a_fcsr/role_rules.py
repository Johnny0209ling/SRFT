from __future__ import annotations

import re
from typing import Any


ROLE_LABELS = ["header", "item", "amount", "total", "unit", "other"]

TOTAL_KEYWORDS = [
    "total",
    "subtotal",
    "net income",
    "net loss",
    "total assets",
    "total liabilities",
    "total equity",
    "total revenue",
    "income before",
    "operating income",
    "gross profit",
    "comprehensive income",
]

UNIT_KEYWORDS = [
    "in millions",
    "in thousands",
    "thousands of dollars",
    "millions of dollars",
    "u.s. dollars",
    "usd",
    "dollars",
    "shares",
    "except per share",
    "per share",
]

HEADER_KEYWORDS = [
    "item",
    "year",
    "years",
    "amount",
    "balance",
    "current",
    "previous",
    "period",
    "as of",
    "ended",
    "months ended",
    "years ended",
    "december",
    "january",
    "quarter",
]


def clean_text(text: Any) -> str:
    return str(text or "").strip()


def lower_text(text: Any) -> str:
    return clean_text(text).lower()


def is_year_like(text: Any) -> bool:
    value = clean_text(text)
    return bool(re.fullmatch(r"(19|20)\d{2}", value))


def is_amount(text: Any) -> bool:
    value = clean_text(text)
    if not value:
        return False
    if is_year_like(value):
        return False
    number_chars = set("0123456789.,-()%$ ")
    ratio = sum(ch in number_chars for ch in value) / max(len(value), 1)
    has_digit = any(ch.isdigit() for ch in value)
    return has_digit and ratio > 0.7


def is_total(text: Any) -> bool:
    value = lower_text(text)
    return any(keyword in value for keyword in TOTAL_KEYWORDS)


def is_unit(text: Any, row_id: int) -> bool:
    value = lower_text(text)
    return row_id <= 2 and any(keyword in value for keyword in UNIT_KEYWORDS)


def is_header(text: Any, row_id: int) -> bool:
    value = lower_text(text)
    raw = clean_text(text)
    if not raw:
        return False
    if row_id <= 1:
        return True
    if any(keyword in value for keyword in HEADER_KEYWORDS):
        return True
    if is_year_like(raw):
        return True
    return False


def has_alpha(text: Any) -> bool:
    return any(ch.isalpha() for ch in clean_text(text))


def is_item(text: Any, col_id: int) -> bool:
    return col_id <= 1 and has_alpha(text)


def assign_role(cell: dict[str, Any]) -> str:
    text = cell.get("text", "")
    row_id = int(cell.get("row_id") or 0)
    col_id = int(cell.get("col_id") or 0)
    if is_unit(text, row_id):
        return "unit"
    if is_total(text):
        return "total"
    if is_header(text, row_id):
        return "header"
    if is_amount(text):
        return "amount"
    if is_item(text, col_id):
        return "item"
    return "other"


