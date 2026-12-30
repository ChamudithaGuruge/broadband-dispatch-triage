"""Remove personal data locally, before any text leaves the application."""
from __future__ import annotations

import re

PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("CARD", re.compile(r"\b\d{4}(?:[ -]?\d{4}){3}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+94|0094|0)[ -]?\d{2}[ -]?\d{3}[ -]?\d{4}(?!\d)")),
    ("NIC", re.compile(r"\b(?:\d{9}\s?[VvXx]|\d{12})\b")),
    ("ADDRESS", re.compile(
        r"\bNo\.?\s*\d+[A-Za-z]?(?:/\d+[A-Za-z]?)*,?\s+(?:[A-Z][\w.]*\s+){1,3}(?:Road|Rd|Lane|Mawatha|Street|St|Avenue|Place)\b")),
    ("ACCOUNT", re.compile(r"\b(?:ACC|TKT)-?\d{4,}\b", re.I)),
    # Last resort: any remaining run of 7+ digits is treated as an identifier.
    ("NUMBER", re.compile(r"(?<!\d)\d(?:[ -]?\d){6,}(?!\d)")),
]


def redact(text: str, customer: dict) -> tuple[str, dict]:
    """Replace known customer values first, then anything that looks like an identifier.

    Returns the clean text and counts per type. The removed values are never returned or logged.
    """
    counts: dict[str, int] = {}

    def replace(pattern, label):
        nonlocal text
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = counts.get(label, 0) + n

    known = {field: str(value).strip() for field, value in customer.items() if value}
    name = known.pop("customer_name", "")
    for field, value in known.items():
        replace(re.compile(re.escape(value), re.I), field.upper())
    for label, pattern in PATTERNS:
        replace(pattern, label)
    # Names go last, so a name inside an email address does not break the email pattern.
    for part in [name, *name.split()]:
        if len(part) > 2:
            replace(re.compile(rf"\b{re.escape(part)}\b", re.I), "CUSTOMER_NAME")
    return text, counts


def find_personal_data(text: str, customer: dict | None = None) -> list[str]:
    """Types of personal data still present. Used to check both the prompt and the model output."""
    return sorted(redact(text, customer or {})[1])
