"""Local proof that the gate blocks a bad model.

Trains a healthy model and one with shuffled labels, then applies the same evaluate() and
check() code that the Databricks job runs. Exit code 0 means: good passed, bad blocked.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from evaluate import evaluate
from inference import TARGET, predict
from prepare import prepare
from train import train

ROOT = Path(__file__).resolve().parents[1]


def run():
    gates = json.loads((ROOT / "config/gates.json").read_text())
    data = prepare(pd.read_csv(ROOT / "data/raw/tickets.csv"))
    broken = {k: v.copy() for k, v in data.items()}
    for part in ("train", "validation"):  # the test set stays honest
        broken[part][TARGET] = broken[part][TARGET].sample(frac=1, random_state=1).to_numpy()
    reports = {}
    for name, parts in (("healthy model", data), ("broken model (shuffled labels)", broken)):
        bundle = train(parts["train"], parts["validation"])
        reports[name] = evaluate(predict(bundle, data["test"]), data["test"], gates)
    return reports


if __name__ == "__main__":
    reports = run()
    for name, report in reports.items():
        passed = report["gate"]["passed"]
        print(f"\n{name}: {'PASS -> register' if passed else 'FAIL -> blocked, nothing is registered'}")
        for c in report["gate"]["checks"]:
            print(f"  {'ok  ' if c['passed'] else 'FAIL'} {c['metric']:<22} {c['value']:.3f}  required {c['rule']}")
    good, bad = (r["gate"]["passed"] for r in reports.values())
    sys.exit(0 if good and not bad else 1)
