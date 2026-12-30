"""Names shared by the pipeline, the deployment and the application."""
import os

from databricks.sdk import WorkspaceClient
from databricks.sdk.config import Config

SCHEMA = "workspace.dispatch"
MODEL = f"{SCHEMA}.field_visit_classifier"
VOLUME = "/Volumes/workspace/dispatch/artifacts"
ENDPOINT = "dispatch-triage"
JOB = "dispatch-triage-training"


def workspace(**config) -> WorkspaceClient:
    """Host and token come from the DATABRICKS_HOST and DATABRICKS_TOKEN environment variables."""
    return WorkspaceClient(config=Config(**config))


def registry():
    """MLflow client for the Unity Catalog model registry."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    from mlflow import MlflowClient
    return MlflowClient(tracking_uri="databricks", registry_uri="databricks-uc")
