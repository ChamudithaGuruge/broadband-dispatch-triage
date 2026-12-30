"""Validate the raw tickets, drop personal data, split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from inference import FEATURES, NUMERIC, TARGET

KEEP = ["ticket_id", "region"] + FEATURES + [TARGET]  # region is for slice checks, not a feature


def prepare(raw: pd.DataFrame) -> dict:
    missing = [c for c in KEEP if c not in raw.columns]
    if missing:
        raise ValueError(f"raw data is missing columns: {missing}")
    data = raw[KEEP]
    if data.isna().any().any():
        raise ValueError("raw data contains missing values")
    if data["ticket_id"].duplicated().any():
        raise ValueError("raw data contains duplicate tickets")
    if not set(data[TARGET].unique()) <= {0, 1}:
        raise ValueError("target must be 0 or 1")
    data[NUMERIC].astype(float)  # raises if a numeric column holds text
    train, rest = train_test_split(data, test_size=0.4, stratify=data[TARGET], random_state=42)
    validation, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=42)
    return {"train": train, "validation": validation, "test": test}
