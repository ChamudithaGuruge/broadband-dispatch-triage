"""Feature contract and prediction logic. Evaluation and serving both call predict()."""
import pandas as pd

NUMERIC = [
    "signal_margin_db", "loss_of_signal_alarm", "modem_online", "packet_loss_pct", "sync_drops_7d",
    "repeat_calls_30d", "neighbours_affected_pct", "remote_reset_done",
]
CATEGORICAL = ["access_tech"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "field_visit_required"


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the model inputs. Numbers become floats, so 3 and 3.0 are the same request."""
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"missing features: {missing}")
    return frame[FEATURES].astype({c: "float64" for c in NUMERIC})


def predict(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    probability = bundle["pipeline"].predict_proba(features(frame))[:, 1]
    threshold = bundle["threshold"]
    return pd.DataFrame({
        "field_visit_probability": probability.round(4),
        "threshold": threshold,
        "decision": ["field_visit" if p >= threshold else "remote_fix" for p in probability],
    })
