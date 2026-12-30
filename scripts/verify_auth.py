"""Show that the endpoint refuses a request without a token and accepts one with a token."""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project import ENDPOINT, workspace  # noqa: E402


def send(url, body, headers):
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=200) as r:
            return r.status, r.read().decode(), r.headers.get("served-model-name")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()[:200], None


w = workspace()
cases = json.loads((ROOT / "data/samples/smoke_cases.json").read_text())
body = json.dumps({"dataframe_records": [cases[0]["features"]]}).encode()
url = f"{w.config.host.rstrip('/')}/serving-endpoints/{ENDPOINT}/invocations"
headers = {"Content-Type": "application/json"}

status, text, _ = send(url, body, headers)
print(f"without a token -> HTTP {status} {text}")
if status not in (401, 403):
    sys.exit("the endpoint must refuse requests without a token")
status, text, version = send(url, body, {**headers, **w.config.authenticate()})
print(f"with a token    -> HTTP {status} {text} served by {version}")
sys.exit(0 if status == 200 else 1)
