"""Score predictions for the held-out test set and apply the release criteria."""
import pandas as pd
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score

from gate import check, ticket_cost
from inference import TARGET


def evaluate(predictions: pd.DataFrame, test: pd.DataFrame, gates: dict) -> dict:
    actual = test[TARGET].to_numpy()
    scores = predictions["field_visit_probability"].to_numpy()
    decided = pd.Series((predictions["decision"] == "field_visit").to_numpy(), index=test.index)
    # Baseline to beat (an assumption): send someone whenever there is an alarm or the modem is offline.
    rule = (test["loss_of_signal_alarm"] == 1) | (test["modem_online"] == 0)
    rule_cost, model_cost = ticket_cost(actual, rule), ticket_cost(actual, decided)
    by_region = {
        region: float(recall_score(group[TARGET], decided[group.index], zero_division=0))
        for region, group in test.groupby("region")
    }
    metrics = {
        "test_rows": len(test),
        "recall": float(recall_score(actual, decided, zero_division=0)),
        "precision": float(precision_score(actual, decided, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, scores)),
        "brier": float(brier_score_loss(actual, scores)),
        "model_cost_per_ticket": model_cost,
        "rule_cost_per_ticket": rule_cost,
        "cost_saving_vs_rule": 1 - model_cost / rule_cost if rule_cost else float("nan"),
        "worst_region_recall": min(by_region.values()),
    }
    return {"metrics": metrics, "recall_by_region": by_region, "gate": check(metrics, gates)}
