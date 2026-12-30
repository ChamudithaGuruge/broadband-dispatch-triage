"""The pipeline steps. The Databricks job runs them through pipeline/step.py; the tests run them locally."""
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from evaluate import evaluate
from inference import features, predict
from prepare import prepare
from train import train

# The endpoint installs exactly the versions used for training.
SERVING_PACKAGES = ["mlflow==3.19.0", "scikit-learn==1.6.1", "pandas==2.2.3", "numpy==2.1.3"]


def prepare_step(source: Path, run: Path, **_) -> dict:
    parts = prepare(pd.read_csv(source / "tickets.csv"))
    run.mkdir(parents=True, exist_ok=True)
    for name, frame in parts.items():
        frame.to_csv(run / f"{name}.csv", index=False)
    return {name: len(frame) for name, frame in parts.items()}


def train_step(code: Path, run: Path, experiment: str, git_sha: str, **_) -> dict:
    train_df, validation_df = (pd.read_csv(run / f"{n}.csv") for n in ("train", "validation"))
    bundle = train(train_df, validation_df)
    joblib.dump(bundle, "/tmp/bundle.joblib")
    example = features(train_df.head(2))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(tags={"git_sha": git_sha}) as active:
        mlflow.log_param("threshold", bundle["threshold"])
        info = mlflow.pyfunc.log_model(
            name="model", python_model=str(code / "served_model.py"), code_paths=[str(code / "inference.py")],
            artifacts={"bundle": "/tmp/bundle.joblib"}, pip_requirements=SERVING_PACKAGES,
            signature=infer_signature(example, predict(bundle, example)))
    result = {"model_uri": info.model_uri, "mlflow_run": active.info.run_id, "threshold": bundle["threshold"]}
    (run / "train.json").write_text(json.dumps(result))
    return result


def evaluate_step(source: Path, run: Path, **_) -> dict:
    trained = json.loads((run / "train.json").read_text())
    test = pd.read_csv(run / "test.csv")
    # Load the packaged model, so the artifact that is judged is the artifact that is served.
    predictions = mlflow.pyfunc.load_model(trained["model_uri"]).predict(features(test))
    report = evaluate(predictions, test, json.loads((source / "gates.json").read_text()))
    (run / "evaluation.json").write_text(json.dumps(report, indent=2))
    with mlflow.start_run(run_id=trained["mlflow_run"]):
        mlflow.log_metrics(report["metrics"])
    return report


def register_step(run: Path, model_name: str, git_sha: str, **_) -> dict:
    report = json.loads((run / "evaluation.json").read_text())
    if report["gate"]["passed"] != 1:  # second lock, in case the job graph is edited
        raise RuntimeError("the evaluation did not pass, refusing to register")
    trained = json.loads((run / "train.json").read_text())
    version = mlflow.register_model(trained["model_uri"], model_name).version
    client = MlflowClient()
    tags = {"approval": "pending", "git_sha": git_sha, "evaluation_path": str(run / "evaluation.json")}
    for key, value in tags.items():
        client.set_model_version_tag(model_name, str(version), key, value)
    return {"model": model_name, "version": int(version), "approval": "pending"}


def block_step(run: Path, **_):
    report = json.loads((run / "evaluation.json").read_text())
    failed = [c["metric"] for c in report["gate"]["checks"] if not c["passed"]]
    raise RuntimeError(f"release blocked, nothing was registered. Failed criteria: {failed}")


STEPS = {"prepare": prepare_step, "train": train_step, "evaluate": evaluate_step,
         "register": register_step, "block": block_step}


def run_step(step: str, **settings) -> dict:
    paths = {k: Path(settings.pop(k)) for k in ("code", "source", "run")}
    return STEPS[step](**paths, **settings)
