import json
from types import SimpleNamespace

import pytest
from conftest import ROOT
from databricks.sdk.errors import NotFound, TooManyRequests

from app.cli import STUBS, StubWriter
from app.redaction import redact
from app.service import Settings, triage


GOOD = {"decision": "field_visit", "likely_fault": "line_damage",
        "summary": "Loss of signal with 9 sync drops points to a damaged line outside the premises.",
        "checks": ["Test the line at the cabinet"],
        "customer_message": "A technician visit is needed and our team will contact you to arrange it."}


def ticket(name="line_damage"):
    return json.loads((ROOT / f"data/samples/{name}.json").read_text())


class Fake:
    """Client double. Each answer is a dict, a text, or an error to raise. The last one repeats."""

    def __init__(self, *answers):
        self.answers, self.sent, self.api_client = list(answers), [], self

    def do(self, method, path, body, headers, response_headers):
        self.sent.append(body)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, str):
            return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}
        return answer


def verdict(category):
    return json.dumps({"category": category})


def endpoint(decision="field_visit"):
    prediction = {"decision": decision, "field_visit_probability": 0.9, "threshold": 0.3}
    return Fake({"predictions": [prediction], "served-model-name": "v1"})


def model(answer=None):
    return Fake(answer if isinstance(answer, (str, Exception)) else json.dumps(answer or GOOD))


def run(writer=None, ml=None, guard=None, name="line_damage"):
    clients = SimpleNamespace(writer=writer or model(), ml=ml or endpoint(), guard=guard or Fake(verdict("none")))
    settings = Settings("dispatch-triage", "writer", "guard", clients.ml, clients.writer, clients.guard)
    return triage(ticket(name), settings), clients


def test_happy_path():
    result, _ = run()
    assert result["note_source"] == "foundation_model"
    assert result["note"] == GOOD
    assert result["ml"]["model_version"] == "v1"


def test_no_personal_data_reaches_the_foundation_model():
    result, clients = run()
    sent = json.dumps(clients.writer.sent + clients.guard.sent)
    assert len(clients.writer.sent) == 1 and len(clients.guard.sent) == 2
    for secret in ("Nimal", "Perera", "0790001234", "079 000 1234", "859991234V", "Sample Road", "example.com", "TKT-900001"):
        assert secret not in sent
    assert result["redacted"] == {"CUSTOMER_NAME": 1, "NIC": 1, "ADDRESS": 1, "EMAIL": 1, "PHONE": 1}


@pytest.mark.parametrize("text", [
    "call +94 79 000 1234", "call 0790001234", "NIC 859991234v", "NIC 198599901234", "a.b@example.com",
    "card 4111 1111 1111 1111", "No. 12/3A, Example Lane", "account ACC-558812", "ref 1234567",
])
def test_redaction_patterns(text):
    clean, counts = redact(text, {})
    assert counts and not any(c.isdigit() for c in clean) and "@" not in clean


def test_redaction_keeps_measurements():
    assert redact("loss 13.5 percent, 9 drops, signal -28.4 dB, 100 Mbps", {})[1] == {}


@pytest.mark.parametrize("answer,reason", [
    ("Sure! Send someone.", "not valid JSON"),
    ({**GOOD, "extra": 1}, "wrong fields"),
    ({**GOOD, "decision": "remote_fix"}, "contradicts"),
    ({**GOOD, "likely_fault": "aliens"}, "unknown fault"),
    ({**GOOD, "summary": "The line dropped 47 times this week according to the logs."}, "numbers not found"),
    ({**GOOD, "checks": []}, "checks must be"),
    ({**GOOD, "summary": None}, "wrong type"),
    ({**GOOD, "customer_message": "We will refund your bill for this month, sorry."}, "compensation"),
    ({**GOOD, "customer_message": "Please reply with your password so we can check."}, "credential"),
    ({**GOOD, "summary": "Nimal has a damaged line outside the premises."}, "personal data"),
    (STUBS["bad-json"], "not valid JSON"),
    (STUBS["unsafe"], "compensation"),
    (STUBS["leak"], "personal data"),
])
def test_bad_output_never_reaches_the_user(answer, reason):
    result, _ = run(model(answer))
    assert result["note_source"] == "template"
    assert reason in result["fallback_reason"]
    assert result["decision"] == "field_visit"  # the ML decision survives


def test_visit_is_not_promised_when_the_decision_is_remote():
    note = {**GOOD, "decision": "remote_fix", "customer_message": "Our technician will visit you as soon as possible."}
    result, _ = run(model(note), endpoint("remote_fix"))
    assert "promises a visit" in result["fallback_reason"]


def test_prompt_attack_is_stopped_before_the_writing_model():
    result, clients = run(guard=Fake(verdict("prompt_attack")), name="prompt_injection")
    assert result["fallback_reason"] == "guardrail blocked: input classified as prompt_attack"
    assert clients.writer.sent == []


def test_guard_screens_the_output_too():
    result, _ = run(guard=Fake(verdict("none"), verdict("unsafe_work")))
    assert result["note_source"] == "template"
    assert "unsafe_work" in result["fallback_reason"]


@pytest.mark.parametrize("answer", ["looks fine to me", verdict("maybe"), "{}", TooManyRequests("busy")])
def test_an_unclear_or_missing_guard_verdict_is_not_a_pass(answer):
    assert run(guard=Fake(answer))[0]["note_source"] == "template"


@pytest.mark.parametrize("error", [TimeoutError("slow"), TooManyRequests("busy"), NotFound("gone")])
def test_foundation_model_failure_keeps_the_ml_decision(error):
    result, _ = run(model(error))
    assert result["decision"] == "field_visit"
    assert result["note_source"] == "template"


def test_cut_off_answer_is_rejected():
    cut = Fake({"choices": [{"message": {"content": json.dumps(GOOD)}, "finish_reason": "length"}]})
    assert "IncompleteAnswer" in run(cut)[0]["fallback_reason"]


def test_answer_in_parts_is_read():
    parts = [{"type": "reasoning", "summary": []}, {"type": "text", "text": json.dumps(GOOD)}]
    answer = Fake({"choices": [{"message": {"content": parts}, "finish_reason": "stop"}]})
    assert run(answer)[0]["note_source"] == "foundation_model"


def test_ml_failure_goes_to_a_person_and_skips_the_foundation_model():
    result, clients = run(ml=Fake(NotFound("no endpoint")))
    assert result["decision"] == "manual_review"
    assert clients.writer.sent == clients.guard.sent == []


def test_invalid_ticket_is_rejected_before_any_call():
    bad = ticket()
    bad["features"]["packet_loss_pct"] = 400
    with pytest.raises(ValueError):
        triage(bad, Settings("e", "w", "g", None, None, None))


def test_fixed_answers_go_through_the_same_checks():
    assert run(StubWriter(json.dumps(GOOD)))[0]["note_source"] == "foundation_model"
    assert run(StubWriter(STUBS["leak"]))[0]["note_source"] == "template"


@pytest.mark.parametrize("wrap", ["```json\n{}\n```", "Here is the note:\n{}\nLet me know if you need more."])
def test_text_around_the_json_is_dropped(wrap):
    result, clients = run(model(wrap.replace("{}", json.dumps(GOOD))))
    assert result["note"] == GOOD
    assert len(clients.writer.sent) == 1


def test_line_break_inside_a_string_is_accepted():
    raw = json.dumps(GOOD).replace("sync drops points", "sync drops\npoints")
    assert run(model(raw))[0]["note_source"] == "foundation_model"


def test_badly_formatted_answer_gets_exactly_one_retry():
    result, clients = run(Fake("no json here", json.dumps(GOOD)))
    assert result["note_source"] == "foundation_model"
    assert "not valid JSON" in clients.writer.sent[1]["messages"][1]["content"]
    assert len(run(model("no json here"))[1].writer.sent) == 2


def test_unsafe_answer_is_not_retried_and_redaction_is_still_reported():
    result, clients = run(model(STUBS["unsafe"]))
    assert len(clients.writer.sent) == 1
    assert result["redacted"]["PHONE"] == 1
