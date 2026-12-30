"""Release criteria. The cloud pipeline and the local failure test both call check()."""
import numpy as np

# Assumption: a missed visit (customer stays offline, calls again) costs five times an unnecessary visit.
COST_MISSED_VISIT = 5
COST_UNNECESSARY_VISIT = 1


def ticket_cost(actual, predicted) -> float:
    actual, predicted = np.asarray(actual).astype(bool), np.asarray(predicted).astype(bool)
    missed = (actual & ~predicted).sum()
    unnecessary = (~actual & predicted).sum()
    return float((COST_MISSED_VISIT * missed + COST_UNNECESSARY_VISIT * unnecessary) / len(actual))


def check(metrics: dict, gates: dict) -> dict:
    """Compare every metric with its limit. A missing or NaN metric fails."""
    checks = []
    for name, limit in gates.items():
        kind, metric = name.split("_", 1)
        value = metrics.get(metric)
        valid = value is not None and np.isfinite(value)
        ok = valid and (value >= limit if kind == "min" else value <= limit)
        checks.append({"metric": metric, "value": value, "rule": f"{'>=' if kind == 'min' else '<='} {limit}", "passed": bool(ok)})
    return {"passed": int(all(c["passed"] for c in checks)), "checks": checks}
