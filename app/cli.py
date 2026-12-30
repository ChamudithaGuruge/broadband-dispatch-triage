"""Run one ticket through the workflow.

  python -m app.cli data/samples/line_damage.json --show-prompt
  python -m app.cli data/samples/line_damage.json --fail fm-timeout

--fail options. The first two are real failures; the last three replace the writing model's answer.
  fm-timeout     real call to the foundation model with a 1 ms timeout
  ml-down        real call to an endpoint name that does not exist
  bad-json, unsafe, leak   a fixed bad answer, to show the output checks
"""
import argparse
import json
import logging
import sys

from app.service import Settings, triage
from project import ENDPOINT, workspace

WRITER_MODEL = "databricks-meta-llama-3-3-70b-instruct"
GUARD_MODEL = "databricks-qwen3-next-80b-a3b-instruct"  # a different model, so it does not judge itself
BAD = {"decision": "field_visit", "likely_fault": "line_damage",
       "summary": "The line shows signs of damage and the modem is offline.",
       "checks": ["Test the line at the cabinet"],
       "customer_message": "A technician visit is needed and we will contact you to arrange it."}
STUBS = {
    "bad-json": "Sure! The customer needs a visit.",
    "unsafe": json.dumps({**BAD, "customer_message": "We guarantee a full refund for this month's bill."}),
    "leak": json.dumps({**BAD, "summary": "Call the customer back on 079 000 1234 about the damaged line."}),
}


class StubWriter:
    """Stands in for the writing model and always gives the same answer."""

    def __init__(self, text):
        self.text = text
        self.api_client = self

    def do(self, *_, **__):
        return {"choices": [{"message": {"content": self.text}, "finish_reason": "stop"}]}


def build_settings(fail) -> Settings:
    fm = workspace(http_timeout_seconds=30, retry_timeout_seconds=45)
    if fail in STUBS:
        writer = StubWriter(STUBS[fail])
    elif fail == "fm-timeout":
        writer = workspace(http_timeout_seconds=0.001, retry_timeout_seconds=3)
    else:
        writer = fm
    return Settings(
        endpoint="endpoint-that-does-not-exist" if fail == "ml-down" else ENDPOINT,
        writer_model=WRITER_MODEL, guard_model=GUARD_MODEL,
        ml=workspace(http_timeout_seconds=200, retry_timeout_seconds=200),  # allows for a cold start
        writer=writer, guard=fm)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ticket")
    p.add_argument("--fail", choices=["fm-timeout", "ml-down", *STUBS])
    p.add_argument("--show-prompt", action="store_true", help="print the redacted text that leaves the application")
    a = p.parse_args()
    logging.basicConfig(stream=sys.stderr, format="%(name)s: %(message)s")
    logging.getLogger("triage").setLevel(logging.DEBUG if a.show_prompt else logging.INFO)
    if a.fail in STUBS:
        print(f"[test] the writing model's answer is replaced by a fixed '{a.fail}' answer", file=sys.stderr)
    with open(a.ticket, encoding="utf-8") as f:
        ticket = json.load(f)
    print(json.dumps(triage(ticket, build_settings(a.fail)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
