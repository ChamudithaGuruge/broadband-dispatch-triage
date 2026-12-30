# Demo script (about 4 min 30 s, limit 5 min)

Before recording: open the tabs listed below, enlarge the terminal font, run `source scripts/env.sh`, and run one ticket so the endpoint is awake. Never show the token or the file that holds it.

| Time | Show | Say |
|---|---|---|
| 0:00 | `docs/architecture.png` | The problem, and that the classifier decides while the foundation model only writes. |
| 0:30 | Databricks job graph, then the model page in Unity Catalog | The gate sits before registration. Point at the versions, the approval tag and the reason. |
| 1:05 | Terminal: `python ml/local_gate_test.py` | The broken model has 0.97 recall but fails four checks, so one metric is not enough. |
| 1:35 | Deployment workflow run on GitHub | It is a separate workflow and it refuses versions that are not approved. |
| 1:55 | `python -m deploy.deploy --verify-only`, then `python scripts/verify_auth.py` | The live version is the approved one. No token is refused, a token gets 200. |
| 2:30 | `python -m app.cli data/samples/line_damage.json --show-prompt` | Point at the placeholders in the text sent, then `note_source`. |
| 3:15 | `python -m app.cli data/samples/prompt_injection.json` | Read out the actual `note_source` and `fallback_reason`. |
| 3:40 | `python -m app.cli data/samples/line_damage.json --fail fm-timeout` | A real timeout. The decision survives and a template replaces the note. |
| 4:05 | `python -m app.cli data/samples/line_damage.json --fail ml-down` | No guess is made; a person decides. |
| 4:25 | `docs/EVIDENCE.md` | Where the remaining evidence is. |
