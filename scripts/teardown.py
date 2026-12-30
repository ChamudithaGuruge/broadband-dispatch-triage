"""Delete everything this project created in Databricks. Save your evidence first."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from databricks.sdk.errors import DatabricksError  # noqa: E402
from project import ENDPOINT, JOB, MODEL, SCHEMA, workspace  # noqa: E402

if input(f"Delete the endpoint, job, model, files and schema {SCHEMA}? Type yes: ") != "yes":
    sys.exit("nothing was deleted")
w = workspace()
home = f"/Users/{w.current_user.me().user_name}/dispatch-triage"


def delete_job():
    for job in list(w.jobs.list(name=JOB)):
        w.jobs.delete(job.job_id)


def delete_model():
    for v in list(w.model_versions.list(MODEL)):
        w.model_versions.delete(MODEL, v.version)
    w.registered_models.delete(MODEL)


failed = False
for name, action in {
    "endpoint": lambda: w.serving_endpoints.delete(ENDPOINT),
    "job": delete_job,
    "model": delete_model,
    "volume": lambda: w.volumes.delete(f"{SCHEMA}.artifacts"),
    "schema": lambda: w.schemas.delete(SCHEMA),
    "workspace folder": lambda: w.workspace.delete(home, recursive=True),
}.items():
    try:
        action()
        print(f"deleted {name}")
    except DatabricksError as error:
        failed = True
        print(f"could not delete {name}: {error}")
sys.exit(1 if failed else 0)
