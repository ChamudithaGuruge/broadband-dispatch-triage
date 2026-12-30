"""Runs the real pipeline steps, MLflow registry and MLflow scoring server on this machine.
Only the Databricks serving API is replaced, by a double that scores through that scoring server."""
import json
import shutil
from types import SimpleNamespace

import mlflow
import pytest
from conftest import ROOT
from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import QueryEndpointResponse
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from mlflow.pyfunc.scoring_server import init
from steps import run_step

from deploy import deploy as release
from deploy.approve import decide
from deploy.registry import approval_of, list_versions
from pipeline.job import build
from project import MODEL


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run the job's steps twice, so the registry holds versions 1 and 2."""
    base = tmp_path_factory.mktemp("pipeline")
    mlflow.set_tracking_uri(f"sqlite:///{base}/mlflow.db")
    mlflow.set_registry_uri(f"sqlite:///{base}/mlflow.db")
    mlflow.create_experiment("test", artifact_location=(base / "artifacts").as_uri())
    source = base / "source"
    source.mkdir()
    shutil.copy(ROOT / "data/raw/tickets.csv", source)
    shutil.copy(ROOT / "config/gates.json", source)
    for n in (1, 2):
        settings = dict(code=ROOT / "ml", source=source, run=base / f"run{n}", experiment="test",
                        model_name=MODEL, git_sha="abc123")
        results = {step: run_step(step, **settings) for step in ("prepare", "train", "evaluate", "register")}
        assert results["register"]["version"] == n
    return SimpleNamespace(base=base, settings=settings, client=MlflowClient(), report=results["evaluate"])


@pytest.fixture
def client(pipeline):
    for n in (1, 2):
        pipeline.client.set_model_version_tag(MODEL, str(n), "approval", "pending")
    return pipeline.client


class Serving:
    """Serving endpoint double. Scoring goes through MLflow's own server, with the packaged model."""

    def __init__(self, broken=()):
        self.version, self.broken, self.serving_endpoints = None, broken, self

    def get(self, _):
        if self.version is None:
            raise NotFound("no endpoint")
        entity = SimpleNamespace(entity_name=MODEL, entity_version=str(self.version))
        return SimpleNamespace(config=SimpleNamespace(served_entities=[entity]))

    def create(self, _, config):
        return self.update_config(_, config.served_entities)

    def update_config(self, _, served_entities):
        self.version = int(served_entities[0].entity_version)
        assert served_entities[0].as_dict()["scale_to_zero_enabled"] is True
        return SimpleNamespace(result=lambda timeout: None)

    def query(self, _, dataframe_records):
        app = init(mlflow.pyfunc.load_model(f"models:/{MODEL}/{self.version}"))
        response = TestClient(app).post("/invocations", json={"dataframe_records": dataframe_records})
        assert response.status_code == 200, response.text
        body = response.json()
        if self.version in self.broken:
            for p in body["predictions"]:
                p["decision"] = "field_visit" if p["decision"] == "remote_fix" else "remote_fix"
        return QueryEndpointResponse.from_dict({**body, "served-model-name": f"v{self.version}"})


def approve(client, pipeline, *versions):
    for n in versions:
        decide(client, MODEL, n, "approved", "reviewed", "tester", pipeline.report)


def test_new_versions_wait_for_approval(client):
    versions = list_versions(client, MODEL)
    assert list(versions) == [2, 1]
    assert all(approval_of(v) == "pending" for v in versions.values())
    with pytest.raises(SystemExit):
        release.pick_version(client, MODEL, None)


def test_only_approved_versions_can_be_deployed(client, pipeline):
    approve(client, pipeline, 1)
    assert release.pick_version(client, MODEL, None) == 1  # not the newer pending version
    for refused in (2, 99):
        with pytest.raises(SystemExit):
            release.pick_version(client, MODEL, refused)


def test_deploy_then_roll_back(client, pipeline):
    approve(client, pipeline, 1, 2)
    w = Serving()
    release.deploy(w, client, release.pick_version(client, MODEL, None))
    assert release.live_version(w, "x") == 2
    release.deploy(w, client, release.pick_version(client, MODEL, 1))
    assert release.live_version(w, "x") == 1
    assert int(client.get_model_version_by_alias(MODEL, "production").version) == 1


def test_failed_smoke_test_restores_the_previous_version(client):
    w = Serving(broken=(2,))
    release.deploy(w, client, 1)
    with pytest.raises(RuntimeError):
        release.deploy(w, client, 2)
    assert release.live_version(w, "x") == 1


def test_a_failing_report_cannot_be_approved_or_registered(client, pipeline):
    failed = {**pipeline.report, "gate": {**pipeline.report["gate"], "passed": 0}}
    with pytest.raises(SystemExit):
        decide(client, MODEL, 1, "approved", "please", "tester", failed)
    run = pipeline.base / "failed"
    shutil.copytree(pipeline.settings["run"], run)
    (run / "evaluation.json").write_text(json.dumps(failed))
    settings = {**pipeline.settings, "run": run}
    for step in ("register", "block"):
        with pytest.raises(RuntimeError):
            run_step(step, **settings)
    assert len(list_versions(client, MODEL)) == 2


def test_job_registers_only_behind_the_gate():
    job = build("/Workspace/code", "/Volumes/source", "abc123", "/Users/me/experiment")
    tasks = {t.task_key: t.as_dict() for t in job["tasks"]}
    assert tasks["register"]["depends_on"] == [{"task_key": "gate", "outcome": "true"}]
    assert tasks["block"]["depends_on"] == [{"task_key": "gate", "outcome": "false"}]
    assert tasks["gate"]["condition_task"]["left"] == "{{tasks.evaluate.values.gate_passed}}"
    assert tasks["train"]["notebook_task"]["notebook_path"] == "/Workspace/code/step"
    # The notebook reads exactly the values that the job provides.
    given = {p.name for p in job["parameters"]} | set(tasks["train"]["notebook_task"]["base_parameters"])
    assert given == {"step", "code", "source", "run", "experiment", "model_name", "git_sha"}


def test_invisible_characters_in_the_reason_are_removed(client, pipeline, monkeypatch):
    from deploy import approve
    me = SimpleNamespace(me=lambda: SimpleNamespace(user_name="tester"))
    monkeypatch.setattr(approve, "registry", lambda: client)
    monkeypatch.setattr(approve, "workspace", lambda: SimpleNamespace(current_user=me))
    monkeypatch.setattr(approve, "evaluation_report", lambda *_: pipeline.report)
    monkeypatch.setattr("sys.argv", ["approve", "--version", "1", "--decision", "approved", "--reason", "\x16Good recall. "])
    approve.main()
    assert client.get_model_version(MODEL, "1").tags["approval_reason"] == "Good recall."
