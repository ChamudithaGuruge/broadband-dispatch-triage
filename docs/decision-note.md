# Technical decision note: broadband dispatch triage

**Use case.** A fault desk must decide whether a broadband ticket needs a field visit. A classifier makes that decision from line measurements. A foundation model then writes the handover note and customer message. It never makes or changes the decision.

**Architecture.** Databricks Free Edition was chosen because jobs, MLflow, the Unity Catalog registry, model serving and hosted foundation models share one workspace, with no bank card. The job is defined in Git and runs on serverless compute. The endpoint scales to zero, which costs nothing when idle but slows the first request. GitHub Actions trains and deploys in two separate workflows. Limitation: both use one short-lived token kept in GitHub secrets. A production system would give each workflow its own service principal.

**Registration and release criteria.** Values are measured on 1,200 held-out tickets.

| Criterion | Limit | Why |
|---|---|---|
| Recall | ≥ 0.85 | A missed visit leaves a customer offline |
| Precision | ≥ 0.60 | Crews are limited |
| ROC AUC and Brier score | ≥ 0.85, ≤ 0.15 | Ranking and probabilities must be usable |
| Cost saving against an alarm rule | ≥ 10% | Otherwise the model is not worth running |
| Recall in the worst region | ≥ 0.75 | An average can hide a badly served region |

Cost assumes that a missed visit is five times as expensive as an unnecessary one. The decision threshold is tuned on validation data only. Several criteria are needed: in the local test, a model trained on shuffled labels reached 0.97 recall by sending almost everyone, and four other checks blocked it. A passing model is registered as pending. A person approves it with a reason, and the deployment refuses any other version.

**Foundation model safety.** (1) Known customer values, then identifier patterns, are replaced locally before the call; if any remain, nothing is sent. (2) A second model screens the notes for prompt attacks. (3) The answer must be JSON with fixed fields, must repeat the classifier's decision and may not contain a number absent from the ticket. (4) It is scanned for personal data, links, credential requests and promises, and the second model screens it for unsafe advice. A badly formatted answer gets one retry. Any other failure discards the whole answer. Limitation: a name that is not in the customer record is not recognised in free text.

**Failure handling.** Calls have time limits, and retries are bounded. If a foundation model fails, the decision stands and a fixed template replaces the note. If the classifier fails, the ticket goes to manual review; the system never guesses. Each result records its source and the reason for a fallback, without personal data.

**Rollback.** Approved versions stay in the registry. To roll back, run the deployment workflow with the older version number. The endpoint keeps serving the current version until the replacement is ready. Verification has three parts: the endpoint configuration must hold the requested version, the response must name that version, and two known tickets must get the expected decisions. If a new release fails these checks, the script restores the previous version.
