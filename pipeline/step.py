# Databricks notebook source
# MAGIC %pip install -q "mlflow[databricks]==3.19.0" scikit-learn==1.6.1 pandas==2.2.3 numpy==2.1.3

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Thin wrapper: all logic is in ml/steps.py, which the tests also run.
import json
import sys

import mlflow

settings = {k: dbutils.widgets.get(k) for k in
            ("step", "code", "source", "run", "experiment", "model_name", "git_sha")}
sys.path.insert(0, settings["code"])
mlflow.set_registry_uri("databricks-uc")

from steps import run_step

result = run_step(**settings)
if settings["step"] == "evaluate":
    dbutils.jobs.taskValues.set(key="gate_passed", value=str(result["gate"]["passed"]))
print(json.dumps(result, indent=2))
dbutils.notebook.exit(json.dumps(result))
