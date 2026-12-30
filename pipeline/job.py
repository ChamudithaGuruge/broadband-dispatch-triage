"""Databricks job: prepare -> train -> evaluate -> gate -> register, or block. No compute is named, so it is serverless."""
from databricks.sdk.service.jobs import (
    ConditionTask, ConditionTaskOp, JobParameterDefinition, NotebookTask, Source, Task, TaskDependency)

from project import MODEL, VOLUME


def build(code: str, source: str, git_sha: str, experiment: str) -> dict:
    """The job is updated before every run, so its definition always points at one commit's code."""
    def notebook(step, *depends_on):
        return Task(
            task_key=step,
            depends_on=list(depends_on),
            timeout_seconds=1800,
            max_retries=0,
            notebook_task=NotebookTask(
                notebook_path=f"{code}/step", source=Source.WORKSPACE,
                base_parameters={"step": step, "run": f"{VOLUME}/runs/{{{{job.run_id}}}}"}))

    after = TaskDependency
    return {
        "max_concurrent_runs": 1,
        "parameters": [
            JobParameterDefinition(name="code", default=code),
            JobParameterDefinition(name="source", default=source),
            JobParameterDefinition(name="git_sha", default=git_sha),
            JobParameterDefinition(name="experiment", default=experiment),
            JobParameterDefinition(name="model_name", default=MODEL),
        ],
        "tasks": [
            notebook("prepare"),
            notebook("train", after("prepare")),
            notebook("evaluate", after("train")),
            Task(task_key="gate", depends_on=[after("evaluate")], condition_task=ConditionTask(
                op=ConditionTaskOp.EQUAL_TO, left="{{tasks.evaluate.values.gate_passed}}", right="1")),
            notebook("register", after("gate", outcome="true")),
            notebook("block", after("gate", outcome="false")),
        ],
    }
