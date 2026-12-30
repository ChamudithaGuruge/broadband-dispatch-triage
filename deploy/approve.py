"""Human approval step. Shows the evaluation, then records who decided and why.

  python -m deploy.approve --list
  python -m deploy.approve --version 1                 # review the results only
  python -m deploy.approve --version 1 --decision approved --reason "Meets all gates, saving vs rule reviewed"
"""
import argparse

from deploy.registry import approval_of, evaluation_report, list_versions
from project import MODEL, registry, workspace


def show(report: dict):
    for c in report["gate"]["checks"]:
        print(f"{'ok  ' if c['passed'] else 'FAIL'} {c['metric']:<22} {c['value']:.3f}  required {c['rule']}")


def decide(client, model: str, version: int, decision: str, reason: str, who: str, report: dict):
    if decision == "approved" and report["gate"]["passed"] != 1:
        raise SystemExit("refusing to approve: the evaluation did not pass the gate")
    # The approval tag goes last, so a half-finished update never counts as approved.
    for key, value in {"approved_by": who, "approval_reason": reason[:250].strip(), "approval": decision}.items():
        client.set_model_version_tag(model, str(version), key, value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--version", type=int)
    p.add_argument("--decision", choices=["approved", "rejected"])
    p.add_argument("--reason")
    a = p.parse_args()
    client = registry()
    versions = list_versions(client, MODEL)
    if a.list or not a.version:
        for number, v in versions.items():
            tags = v.tags or {}
            print(f"v{number}  {approval_of(v):<9} commit {tags.get('git_sha', '-'):<13} {tags.get('approval_reason', '')}")
        return
    if a.version not in versions:
        raise SystemExit(f"v{a.version} does not exist. Versions: {sorted(versions)}")
    w = workspace()
    report = evaluation_report(w, versions[a.version])
    show(report)
    if not a.decision:
        return
    # Pasting into a terminal can add invisible control characters, which the registry rejects.
    a.reason = "".join(c for c in a.reason or "" if c.isprintable()).strip()
    if not a.reason:
        p.error("--reason is required")
    who = w.current_user.me().user_name
    decide(client, MODEL, a.version, a.decision, a.reason, who, report)
    print(f"v{a.version} is now {a.decision}, recorded against {who}")


if __name__ == "__main__":
    main()
