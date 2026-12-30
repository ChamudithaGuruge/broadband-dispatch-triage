"""Train the classifier and pick the decision threshold on validation data."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from gate import ticket_cost
from inference import CATEGORICAL, NUMERIC, TARGET, features


def train(train_df, validation_df, n_estimators=200, max_depth=8) -> dict:
    pipeline = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])),
        ("model", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=5, random_state=42)),
    ])
    pipeline.fit(features(train_df), train_df[TARGET])
    scores = pipeline.predict_proba(features(validation_df))[:, 1]
    grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
    threshold = min(grid, key=lambda t: ticket_cost(validation_df[TARGET], scores >= t))
    return {"pipeline": pipeline, "threshold": float(threshold)}
