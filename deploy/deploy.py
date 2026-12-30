"""Deploy an approved model version to the serving endpoint. Rollback is the same command with an older version.

  python -m deploy.deploy                 # latest approved version
  python -m deploy.deploy --version 1     # roll back to approved version 1
  python -m deploy.deploy --verify-only   # show which version is live and smoke test it
"""
from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

from deploy.registry import approval_of, list_versions
from project import ENDPOINT, MODEL, registry, workspace

CASES = Path(__file__).resolve().parents[1] / "data/samples/smoke_cases.json"


def pick_version(client, model: str, version: int | None) -> int:
    """Return the version to deploy. Anything that is not approved is refused."""
    approved = [n for n, v in list_versions(client, model).items() if approval_of(v) == "approved"]
    if not approved:
        raise SystemExit("no approved model version exists")
    chosen = version or max(approved)
    if chosen not in approved:
        raise SystemExit(f"v{chosen} is not an approved version. Approved: {sorted(approved)}")
    return chosen


def live_version(w, endpoint: str) -> int | None:
    """The registry version in the endpoint's active configuration. This is the proof of what is live."""
    try:
        config = w.serving_endpoints.get(endpoint).config
    except NotFound:
        return None
    if not config or not config.served_entities:
        return None
    entity = config.served_entities[0]
    if entity.entity_name != MODEL:
        raise RuntimeError(f"the endpoint serves {entity.entity_name}, not {MODEL}")
    return int(entity.entity_version)


def smoke_test(w, endpoint: str, version: int):
    """Two tickets with an obvious answer. Also checks the response came from the expected version."""
    cases = json.loads(CASES.read_text())
    response = w.serving_endpoints.query(endpoint, dataframe_records=[c["features"] for c in cases])
    served_by = response.served_model_name
    if served_by != f"v{version}":
        raise RuntimeError(f"expected an answer from v{version}, got {served_by}")
    if len(response.predictions) != len(cases):
        raise RuntimeError("wrong number of predictions")
    for case, got in zip(cases, response.predictions):
        if got["decision"] != case["expected"]:
            raise RuntimeError(f"smoke case '{case['name']}' expected {case['expected']}, got {got}")
        print(f"smoke test ok: {case['name']} -> {got['decision']} ({got['field_visit_probability']}) from {served_by}")


def apply_version(w, endpoint: str, version: int, exists: bool):
    entity = ServedEntityInput(name=f"v{version}", entity_name=MODEL, entity_version=str(version),
                               workload_size="Small", scale_to_zero_enabled=True)
    if exists:
        w.serving_endpoints.update_config(endpoint, served_entities=[entity]).result(timedelta(minutes=35))
    else:
        w.serving_endpoints.create(
            endpoint, config=EndpointCoreConfigInput(name=endpoint, served_entities=[entity])).result(timedelta(minutes=35))


def endpoint_exists(w, endpoint: str) -> bool:
    try:
        w.serving_endpoints.get(endpoint)
        return True
    except NotFound:
        return False


def deploy(w, client, version: int, endpoint: str = ENDPOINT):
    previous = live_version(w, endpoint)
    try:
        apply_version(w, endpoint, version, endpoint_exists(w, endpoint))
        if live_version(w, endpoint) != version:
            raise RuntimeError("the live configuration does not hold the requested version")
        smoke_test(w, endpoint, version)
    except Exception as error:
        if previous and live_version(w, endpoint) != previous:
            print(f"release check failed ({error}); restoring v{previous}")
            apply_version(w, endpoint, previous, True)
        raise
    client.set_registered_model_alias(MODEL, "production", str(version))
    print(f"live: {MODEL} version {version}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=int)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    # The first call after idle time waits for the endpoint to start.
    w = workspace(http_timeout_seconds=200)
    if a.verify_only:
        version = live_version(w, ENDPOINT)
        if not version:
            raise SystemExit("nothing is deployed")
        smoke_test(w, ENDPOINT, version)
        print(f"live: {MODEL} version {version}")
        return
    client = registry()
    deploy(w, client, pick_version(client, MODEL, a.version))


if __name__ == "__main__":
    main()
