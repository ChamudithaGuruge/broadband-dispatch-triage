"""Checks on model output. Anything that fails is discarded and replaced by the template note."""
from __future__ import annotations

import json
import re

FAULTS = {"line_damage", "customer_equipment", "area_outage", "unclear"}
FIELDS = {"decision", "likely_fault", "summary", "checks", "customer_message"}
UNSAFE = {
    "compensation promise": r"\b(refund|compensat\w*|bill credit|free month|waive\w*|free of charge)\b",
    "guarantee": r"\bguarantee\w*\b",
    "credential request": r"\b(password|pin code|otp|one[- ]time code|cvv)\b",
    "link": r"https?://|www\.",
}
VISIT = re.compile(r"\b(technician|engineer|team|crew|someone)\b.{0,40}\b(visit|come|arrive|attend|sent|dispatched)", re.I)
NUMBER = re.compile(r"\d+(?:\.\d+)?")


class InvalidOutput(ValueError):
    pass


class UnsafeOutput(ValueError):
    pass


def read_json(raw: str):
    """Read the JSON object in the answer. Text around it, such as a code fence, is dropped and never shown."""
    try:
        return json.loads(raw[raw.index("{"):raw.rindex("}") + 1], strict=False)  # allows line breaks in strings
    except ValueError as error:
        raise InvalidOutput("not valid JSON") from error


def parse_note(raw: str, decision: str, facts: str) -> dict:
    """Structure, types, agreement with the ML decision, and no invented numbers."""
    note = read_json(raw)
    if not isinstance(note, dict) or set(note) != FIELDS:
        raise InvalidOutput("wrong fields")
    if note["decision"] != decision:
        raise InvalidOutput("contradicts the ML decision")
    if note["likely_fault"] not in FAULTS:
        raise InvalidOutput("unknown fault type")
    for field, limit in (("summary", 500), ("customer_message", 320)):
        if not isinstance(note[field], str) or not 20 <= len(note[field].strip()) <= limit:
            raise InvalidOutput(f"{field} has the wrong type or length")
    checks = note["checks"]
    if not isinstance(checks, list) or not 1 <= len(checks) <= 4 or not all(
            isinstance(c, str) and 5 <= len(c) <= 160 for c in checks):
        raise InvalidOutput("checks must be 1 to 4 short strings")
    if decision != "field_visit" and VISIT.search(note["customer_message"]):
        raise InvalidOutput("promises a visit that was not decided")
    known = {float(n) for n in NUMBER.findall(facts)}
    invented = [n for n in NUMBER.findall(all_text(note)) if float(n) not in known]
    if invented:
        raise InvalidOutput(f"numbers not found in the ticket: {invented[:3]}")
    return note


def all_text(note: dict) -> str:
    return " ".join([note["summary"], note["customer_message"], *note["checks"]])


def check_safe(text: str, leaked: list[str]):
    """Runs on the raw answer, before anything else reads it."""
    problems = [name for name, pattern in UNSAFE.items() if re.search(pattern, text, re.I)]
    problems += [f"personal data: {kind}" for kind in leaked]
    if problems:
        raise UnsafeOutput(", ".join(problems))
