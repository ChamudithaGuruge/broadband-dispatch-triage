# Broadband dispatch triage

A fault desk assistant. A classifier served on Databricks decides whether a broadband ticket needs a **field visit** or a **remote fix**. A hosted foundation model then writes the handover note and the customer message. All data is synthetic.

![Architecture](docs/architecture.png)

[Proposal](PROPOSAL.md) · [One-page decision note](docs/decision-note.pdf) · [Evidence by rubric line](docs/EVIDENCE.md) · [Demo script](docs/DEMO.md)

## Layout

| Path | Contents |
|---|---|
| `ml/` | Data generator, pipeline steps, release gate, served model |
| `config/gates.json` | Release criteria, used by the cloud job and the local test |
| `pipeline/` | Databricks job definition, notebook wrapper and runner |
| `deploy/` | Approval, deployment, rollback, verification |
| `app/` | Redaction, authenticated clients, output checks, fallback, command line |
| `.github/workflows/` | `ml-pipeline.yml` trains and registers; `deploy-model.yml` deploys |
| `tests/` | Unit tests, plus the real pipeline steps and MLflow registry on a local database |

## Run locally (no cloud needed)

Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate    # Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
python -m pytest -q
python ml/local_gate_test.py    # healthy model passes, broken model is blocked
```

`python ml/generate_data.py` recreates `data/raw/tickets.csv`.

## Run on Databricks in one go

You need a [Databricks Free Edition](https://www.databricks.com/learn/free-edition) workspace, a GitHub account, and a personal access token from Databricks **Settings > Developer** with a short lifetime. In a GitHub Codespace:

```bash
unzip -q broadband-dispatch-triage.zip && cd broadband-dispatch-triage && bash scripts/run_all.sh
```

It creates the repository, stores the address and token as GitHub secrets, trains two versions, asks you to approve each one, deploys, rolls back, and saves the output in `docs/evidence/`. If it stops, run `bash scripts/run_all.sh` again; finished stages are skipped.

## Run step by step

Set `DATABRICKS_HOST` and `DATABRICKS_TOKEN` as environment variables and as repository secrets. Never commit them.

```bash
gh workflow run ml-pipeline.yml                       # train, evaluate, gate, register
python -m deploy.approve --list
python -m deploy.approve --version 1                  # review the results
python -m deploy.approve --version 1 --decision approved --reason "why"
gh workflow run deploy-model.yml                      # deploy the latest approved version
python -m deploy.deploy --verify-only                 # which version is live
python scripts/verify_auth.py                         # refused without a token, 200 with one

python -m app.cli data/samples/line_damage.json --show-prompt        # shows the redacted text
python -m app.cli data/samples/prompt_injection.json                 # guard model and output checks
python -m app.cli data/samples/line_damage.json --fail fm-timeout    # decision kept, template note
python -m app.cli data/samples/line_damage.json --fail ml-down       # manual review
```

## Roll back

```bash
python -m deploy.approve --list                       # find the older approved version
gh workflow run deploy-model.yml -f version=1         # same path as a normal release
python -m deploy.deploy --verify-only                 # live version, serving version, two known tickets
```

## Clean up

```bash
python scripts/teardown.py
```

Then revoke the token in Databricks and delete the two GitHub secrets.

## Reused code and contributions

- No workshop code is included. Libraries: databricks-sdk, MLflow, pandas, scikit-learn, pytest.
- The code and documents were drafted with an AI assistant (Claude, Anthropic).
- My work: I set up the Databricks workspace and the GitHub repository, ran the training pipeline, and reviewed and approved both model versions with recorded reasons. I ran the deployments and the rollback, and tested the application against the live foundation model. That test showed the output checks rejecting badly formatted answers, after which the prompt was corrected.
