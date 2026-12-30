"""Model registry helpers. Approval is a tag on the registered version."""
from __future__ import annotations

import json


def list_versions(client, model: str) -> dict:
    """All versions with their tags, newest first."""
    numbers = sorted((int(v.version) for v in client.search_model_versions(f"name='{model}'")), reverse=True)
    return {n: client.get_model_version(model, str(n)) for n in numbers}  # search does not always return tags


def approval_of(version) -> str:
    return (version.tags or {}).get("approval", "pending")


def evaluation_report(w, version) -> dict:
    return json.loads(w.files.download(version.tags["evaluation_path"]).contents.read())
