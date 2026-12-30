"""Upload this commit, update the Databricks job, run it and report the outcome."""
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from databricks.sdk.errors import DatabricksError, NotFound
from databricks.sdk.service.catalog import VolumeType
from databricks.sdk.service.jobs import JobSettings
from databricks.sdk.service.workspace import ImportFormat, Language

from pipeline.job import build
from project import JOB, SCHEMA, VOLUME, workspace

ROOT = Path(__file__).resolve().parents[1]


def git_sha() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if not sha:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return (sha or "local")[:12]


def ensure_storage(w):
    catalog, schema = SCHEMA.split(".")
    volume = VOLUME.rsplit("/", 1)[1]
    try:
        w.schemas.get(SCHEMA)
    except NotFound:
        w.schemas.create(name=schema, catalog_name=catalog)
    try:
        w.volumes.read(f"{SCHEMA}.{volume}")
    except NotFound:
        w.volumes.create(catalog_name=catalog, schema_name=schema, name=volume, volume_type=VolumeType.MANAGED)


def upload(w, home: str, sha: str) -> tuple:
    """Code goes to the workspace, data and gates to the volume. Every run gets its own folders."""
    stamp = f"{sha}-{int(time.time())}"
    code, source = f"{home}/code/{stamp}", f"{VOLUME}/source/{stamp}"
    w.workspace.mkdirs(code)
    for path in sorted((ROOT / "ml").glob("*.py")):
        w.workspace.upload(f"{code}/{path.name}", io.BytesIO(path.read_bytes()), format=ImportFormat.RAW)
    w.workspace.upload(f"{code}/step", io.BytesIO((ROOT / "pipeline/step.py").read_bytes()),
                       format=ImportFormat.SOURCE, language=Language.PYTHON)
    w.files.create_directory(source)
    for path in (ROOT / "data/raw/tickets.csv", ROOT / "config/gates.json"):
        w.files.upload(f"{source}/{path.name}", io.BytesIO(path.read_bytes()), overwrite=True)
    return f"/Workspace{code}", source


def main():
    w = workspace()
    home = f"/Users/{w.current_user.me().user_name}/dispatch-triage"
    ensure_storage(w)
    sha = git_sha()
    code, source = upload(w, home, sha)
    settings = build(code, source, sha, f"{home}/experiment")
    job = next(iter(w.jobs.list(name=JOB)), None)
    if job:
        w.jobs.reset(job.job_id, JobSettings(name=JOB, **settings))
        job_id = job.job_id
    else:
        job_id = w.jobs.create(name=JOB, **settings).job_id

    run_id = w.jobs.run_now(job_id).run_id
    print(f"job {job_id}, run {run_id}, commit {sha}", flush=True)
    while True:
        run = w.jobs.get_run(run_id)
        if run.state.life_cycle_state.value in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            break
        time.sleep(15)

    for task in run.tasks or []:
        result = task.state.result_state.value if task.state.result_state else task.state.life_cycle_state.value
        print(f"{task.task_key:<10}{result}")
        if task.condition_task:
            print(f"  gate_passed == 1 -> {task.condition_task.outcome}")
            continue
        try:
            output = w.jobs.get_run_output(task.run_id)
        except DatabricksError:
            continue  # skipped tasks have no output
        if output.notebook_output and output.notebook_output.result:
            print("  " + json.dumps(json.loads(output.notebook_output.result), indent=2).replace("\n", "\n  "))
        if output.error:
            print(f"  {output.error}")
    outcome = run.state.result_state.value if run.state.result_state else run.state.life_cycle_state.value
    print(f"pipeline {outcome}")
    sys.exit(0 if outcome == "SUCCESS" else 1)


if __name__ == "__main__":
    main()
