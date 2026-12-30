import json
import math

import local_gate_test
import pandas as pd
import pytest
from conftest import ROOT
from gate import check
from inference import features
from prepare import prepare

GATES = json.loads((ROOT / "config/gates.json").read_text())


def test_healthy_model_passes_and_broken_model_is_blocked():
    good, bad = local_gate_test.run().values()
    assert good["gate"]["passed"] == 1
    assert bad["gate"]["passed"] == 0


@pytest.mark.parametrize("value", [None, math.nan])
def test_missing_or_nan_metric_fails(value):
    metrics = {name.split("_", 1)[1]: limit for name, limit in GATES.items()}
    assert check(metrics, GATES)["passed"] == 1
    assert check({**metrics, "recall": value}, GATES)["passed"] == 0


def test_prepare_drops_personal_data_and_rejects_bad_input():
    raw = pd.read_csv(ROOT / "data/raw/tickets.csv")
    parts = prepare(raw)
    for frame in parts.values():
        assert not {"customer_name", "phone", "nic", "address"} & set(frame.columns)
    ids = [set(f["ticket_id"]) for f in parts.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    with pytest.raises(ValueError):
        prepare(raw.drop(columns="modem_online"))


def test_missing_features_are_rejected():
    with pytest.raises(ValueError):
        features(pd.DataFrame([{"modem_online": 1}]))
