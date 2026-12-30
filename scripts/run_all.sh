#!/usr/bin/env bash
# Whole cloud part of the project, made for a GitHub Codespace. Safe to run again: finished stages are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=broadband-dispatch-triage
STATE="$HOME/.dispatch-triage"; mkdir -p "$STATE" docs/evidence
say()     { printf '\n\033[1m== %s\033[0m\n' "$*"; }
is_done() { [ -e "$STATE/$1" ]; }
finish()  { touch "$STATE/$1"; }
unset GITHUB_TOKEN GH_TOKEN  # the token of a blank Codespace cannot create repositories

say "1/7 Python packages"
# Python 3.12 on purpose: the pinned packages have no ready-made builds for every newer version.
UV_PYTHON_HOST=$(command -v python3)
python3 -m pip install -q --user uv 2>/dev/null || python3 -m pip install -q uv
[ -x "$STATE/venv/bin/python" ] || python3 -m uv venv -q --seed --python 3.12 "$STATE/venv"
export PATH="$STATE/venv/bin:$PATH"
"$UV_PYTHON_HOST" -m uv pip install --python "$STATE/venv/bin/python" --only-binary :all: -r requirements.txt

say "2/7 GitHub repository"
# The workflow scope is needed to push files under .github/workflows.
gh auth status >/dev/null 2>&1 || gh auth login --hostname github.com --git-protocol https --web --scopes workflow
gh auth setup-git
OWNER=$(gh api user --jq .login); REPO="$OWNER/$NAME"
if ! gh repo view "$REPO" >/dev/null 2>&1; then
  echo "This creates the repository $REPO. The data is synthetic and no keys are included."
  read -rp "Type public (the marker can open it) or private: " visibility
  case "$visibility" in public|private) ;; *) echo "stopped"; exit 1 ;; esac
  gh repo create "$NAME" "--$visibility"
fi
[ -d .git ] || git init -q -b main
git config user.name  "$OWNER"
git config user.email "$(gh api user --jq '"\(.id)+\(.login)@users.noreply.github.com"')"
git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$REPO.git"
git add -A; git diff --cached --quiet || git commit -qm "Broadband dispatch triage"
git push -q -u origin main

say "3/7 Databricks connection"
if [ ! -s "$STATE/databricks.env" ]; then
  read -rp "Workspace address (https://dbc-....cloud.databricks.com): " host
  host=$(printf '%s' "$host" | grep -oE 'https://[^/?]+') || { echo "that is not a web address"; exit 1; }
  read -rsp "Access token (hidden while you paste it): " token; echo
  export DATABRICKS_HOST="$host" DATABRICKS_TOKEN="$token"
  python -c 'from project import workspace; workspace().current_user.me()' || { echo "Databricks refused this address or token"; exit 1; }
  (umask 077; printf 'export DATABRICKS_HOST=%q DATABRICKS_TOKEN=%q\n' "$host" "$token" > "$STATE/databricks.env")
fi
. "$STATE/databricks.env"
printf %s "$DATABRICKS_HOST"  | gh secret set DATABRICKS_HOST  --repo "$REPO"
printf %s "$DATABRICKS_TOKEN" | gh secret set DATABRICKS_TOKEN --repo "$REPO"
ME=$(python -c 'from project import workspace; print(workspace().current_user.me().user_name)')

latest() { gh run list --repo "$REPO" --workflow "$1" --event workflow_dispatch --limit 1 --json databaseId,status --jq '.[0] | "\(.databaseId // 0) \(.status // "none")"'; }
run_workflow() {  # start a run and wait, or pick up one that is still running
  local file=$1 before id status; shift
  read -r before status <<<"$(latest "$file")"
  id=$before
  if [ "$status" = completed ] || [ "$status" = none ]; then
    gh workflow run "$file" --repo "$REPO" --ref main "$@"
    while [ "$id" = "$before" ]; do sleep 4; read -r id status <<<"$(latest "$file")"; done
  fi
  echo "running: https://github.com/$REPO/actions/runs/$id"
  RUN_ID=$id
  gh run watch "$id" --repo "$REPO" --interval 20 --exit-status >/dev/null || { gh run view "$id" --repo "$REPO" --log-failed | tail -40; exit 1; }
}
mask() { sed -e "s|${DATABRICKS_HOST#https://}|<workspace>|g" -e "s|$ME|<user>|g"; }
evidence() {  # run a command, show it, and keep a copy without the address and user name
  local file=$1; shift
  { echo "\$ $*"; "$@" 2>&1; } | mask | tee "docs/evidence/$file"
}
versions() { python -m deploy.approve --list 2>/dev/null | grep -c '^v' || true; }

say "4/7 Train and register two versions"
while n=$(versions); [ "$n" -lt 2 ]; do
  run_workflow ml-pipeline.yml
  { echo "Run: https://github.com/$REPO/actions/runs/$RUN_ID"
    gh run view "$RUN_ID" --repo "$REPO" --log | grep 'Run the Databricks job' | sed -E 's/^.*Z //' | sed -n '/^job [0-9]/,$p'
  } | mask | tee "docs/evidence/pipeline-run-$((n + 1)).txt"
  [ "$(versions)" -gt "$n" ] || { echo "the run finished but no new version appeared"; exit 1; }
done

say "5/7 Your approval"
for v in 1 2; do
  is_done "approved$v" && continue
  echo "Results for v$v. You are the approver, so read them and give your own reason."
  python -m deploy.approve --version "$v"
  read -erp "Reason for approving v$v (Ctrl+C to stop): " reason
  evidence "approval-v$v.txt" python -m deploy.approve --version "$v" --decision approved --reason "$reason"
  finish "approved$v"
done
evidence registry.txt python -m deploy.approve --list

say "6/7 Deploy v2, roll back to v1, return to v2"
is_done deploy2  || { run_workflow deploy-model.yml -f version=2; evidence live-v2.txt python -m deploy.deploy --verify-only; finish deploy2; }
is_done rollback || { run_workflow deploy-model.yml -f version=1; evidence rollback-to-v1.txt python -m deploy.deploy --verify-only; finish rollback; }
is_done forward  || { run_workflow deploy-model.yml -f version=2; finish forward; }

say "7/7 Application evidence"
evidence local-gate-test.txt      python ml/local_gate_test.py
evidence auth.txt                 python scripts/verify_auth.py
evidence app-line-damage.txt      python -m app.cli data/samples/line_damage.json --show-prompt
evidence app-area-outage.txt      python -m app.cli data/samples/area_outage.json
evidence app-prompt-injection.txt python -m app.cli data/samples/prompt_injection.json
for f in fm-timeout ml-down bad-json unsafe leak; do
  evidence "app-fail-$f.txt" python -m app.cli data/samples/line_damage.json --fail "$f"
done
git add docs/evidence; git diff --cached --quiet || git commit -qm "Add evidence from the Databricks run"
git push -q

say "Finished. What each application run did:"
grep -HE '^  "(note_source|fallback_reason)"' docs/evidence/app-*.txt | sed 's/^docs.evidence.//'
echo "Repository: https://github.com/$REPO"
echo "For the demo, first run: source scripts/env.sh"
