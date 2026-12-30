# Evidence by rubric line

`scripts/run_all.sh` writes the text files in `docs/evidence/` during the cloud run and hides the workspace address and user name. The screenshots come from the same run.

| Criterion | Marks | Code | Evidence |
|---|---|---|---|
| Automated cloud ML pipeline | 10 | `pipeline/job.py`, `ml-pipeline.yml` | [Run 1](evidence/pipeline-run-1.txt), [run 2](evidence/pipeline-run-2.txt); [job graph](evidence/job-graph.png) |
| Evaluation gate and failure test | 10 | `ml/gate.py`, `ml/local_gate_test.py` | [Local failure test](evidence/local-gate-test.txt), [cloud metrics](evidence/approval-v2.txt) |
| Registry, versioning, approval | 10 | `ml/steps.py`, `deploy/approve.py` | [Registry](evidence/registry.txt), [approval](evidence/approval-v1.txt); [model page](evidence/model-registry.png) |
| Separate CI/CD deployment | 10 | `deploy-model.yml`, `deploy/deploy.py` | [Release of v2](https://github.com/ChamudithaGuruge/broadband-dispatch-triage/actions/runs/52693366409), [rollback to v1](https://github.com/ChamudithaGuruge/broadband-dispatch-triage/actions/runs/52693824252), [all runs](evidence/actions.png) |
| Authenticated inference, deployed version | 7 | `scripts/verify_auth.py` | [Calls with and without a token](evidence/auth.txt), [live version](evidence/live-v2.txt) |
| Rollback | 3 | `deploy/deploy.py --version` | [Live rollback to v1](evidence/rollback-to-v1.txt), [decision note](decision-note.pdf) |
| Foundation model integration | 10 | `app/clients.py`, `app/service.py` | [Line damage](evidence/app-line-damage.txt), [area outage](evidence/app-area-outage.txt) |
| Output validation | 8 | `app/validation.py` | [Bad JSON](evidence/app-fail-bad-json.txt), `tests/test_app.py` |
| Personal data protection | 8 | `app/redaction.py`, `ml/prepare.py` | [Text sent to the model](evidence/app-line-damage.txt) |
| Output safety and guardrails | 8 | `app/validation.py`, `app/clients.py` | [Prompt injection](evidence/app-prompt-injection.txt), [unsafe](evidence/app-fail-unsafe.txt), [leak](evidence/app-fail-leak.txt) |
| Dependency failure | 6 | `app/service.py` | [Model timeout](evidence/app-fail-fm-timeout.txt), [endpoint down](evidence/app-fail-ml-down.txt) |
| Architecture, reproducibility | 6 | `docs/architecture.png`, `README.md` | In the repository |
| Demonstration | 4 | `docs/DEMO.md` | Video sent through the separate demo submission |
