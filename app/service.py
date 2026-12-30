"""The workflow: ML decision, redaction, handover note, checks, safe fallback."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from app.clients import DependencyError, GuardBlocked, predict, screen, write_note
from app.redaction import find_personal_data, redact
from app.validation import InvalidOutput, UnsafeOutput, all_text, check_safe, parse_note

log = logging.getLogger("triage")
PERSONAL = ("customer_name", "phone", "nic", "address", "email")
# Allowed range for each model input. A ticket outside it is rejected before any call.
FEATURE_RANGES = {
    "signal_margin_db": (-40, 40), "loss_of_signal_alarm": (0, 1), "modem_online": (0, 1),
    "packet_loss_pct": (0, 100), "sync_drops_7d": (0, 1000), "repeat_calls_30d": (0, 100),
    "neighbours_affected_pct": (0, 100), "remote_reset_done": (0, 1),
}

TEMPLATES = {
    "field_visit": (
        "The model recommends a field visit. Review the line measurements before assigning a crew.",
        ["Confirm the customer is available", "Test the line from the cabinet to the premises", "Inspect the modem and cabling"],
        "We have checked your connection and a technician visit is needed. Our team will contact you to arrange it."),
    "remote_fix": (
        "The model does not recommend a field visit. Continue with remote diagnosis.",
        ["Check for an outage in the area", "Run a remote line test", "Repeat the remote reset if it is safe to do so"],
        "We are working on your connection fault remotely and will update you as soon as we know more."),
    "manual_review": (
        "No model decision is available. A fault desk agent must decide on this ticket.",
        ["Check for an outage in the area", "Run a remote line test", "Decide whether a field visit is needed"],
        "We have received your fault report. Our team is reviewing it and will contact you."),
}


@dataclass
class Settings:
    endpoint: str
    writer_model: str
    guard_model: str
    ml: Any      # client for the classifier endpoint
    writer: Any  # client for the foundation model that writes the note
    guard: Any   # client for the foundation model that screens input and output


def template_note(decision: str) -> dict:
    summary, checks, message = TEMPLATES[decision]
    return {"decision": decision, "likely_fault": "unclear", "summary": summary, "checks": checks,
            "customer_message": message}


def validate_ticket(ticket: dict):
    features = ticket["features"]
    for name, (low, high) in FEATURE_RANGES.items():
        value = features.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{name} must be a number from {low} to {high}")
    if features.get("access_tech") not in ("fibre", "copper"):
        raise ValueError("access_tech must be fibre or copper")
    if not isinstance(ticket.get("notes"), str) or len(ticket["notes"]) > 2000:
        raise ValueError("notes must be text of at most 2000 characters")


def triage(ticket: dict, settings: Settings) -> dict:
    validate_ticket(ticket)
    features = {k: ticket["features"][k] for k in [*FEATURE_RANGES, "access_tech"]}
    result = {"ticket_id": ticket["ticket_id"], "decision": "manual_review", "ml": None,
              "note": None, "note_source": "template", "fallback_reason": None, "redacted": {}}

    try:
        result["ml"] = predict(settings.ml, settings.endpoint, features)
        result["decision"] = result["ml"]["decision"]
    except DependencyError as error:
        # Never guess a decision. A person takes over, and there is nothing for the note model to explain.
        result["fallback_reason"] = f"ML endpoint unavailable: {error}"

    if result["ml"]:
        try:
            result["note"] = generated_note(ticket, features, result["decision"], settings, result["redacted"])
            result["note_source"] = "foundation_model"
        except DependencyError as error:
            result["fallback_reason"] = f"foundation model unavailable: {error}"
        except GuardBlocked as error:
            result["fallback_reason"] = f"guardrail blocked: {error}"
        except UnsafeOutput as error:
            result["fallback_reason"] = f"unsafe output: {error}"
        except InvalidOutput as error:
            result["fallback_reason"] = f"invalid output: {error}"
    if result["note"] is None:
        result["note"] = template_note(result["decision"])
    log.info(json.dumps({k: result[k] for k in ("ticket_id", "decision", "note_source", "fallback_reason", "redacted")}))
    return result


def generated_note(ticket: dict, features: dict, decision: str, settings: Settings, counts: dict) -> dict:
    customer = {k: ticket.get(k) for k in PERSONAL}
    notes, found = redact(ticket["notes"], customer)
    counts.update(found)  # recorded even if the note is rejected later
    if find_personal_data(notes, customer):  # fail closed
        raise UnsafeOutput("personal data left after redaction, nothing was sent")
    facts = json.dumps({"decision": decision, "region": ticket.get("region"), "measurements": features,
                        "agent_notes": notes}, indent=1)
    log.debug("text sent to the foundation model:\n%s", facts)
    screen(settings.guard, settings.guard_model, "input", notes)

    problem = None
    for attempt in range(2):  # a badly formatted answer gets one more try; an unsafe one does not
        raw = write_note(settings.writer, settings.writer_model, facts, problem)
        log.debug("answer %d from the foundation model:\n%s", attempt + 1, redact(raw, customer)[0])
        check_safe(raw, find_personal_data(raw, customer))
        try:
            note = parse_note(raw, decision, facts)
            break
        except InvalidOutput as error:
            problem = str(error)
            if attempt == 1:
                raise
    screen(settings.guard, settings.guard_model, "output", all_text(note))
    return note
