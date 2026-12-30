"""Generate the synthetic broadband fault tickets. Every name, number and address is fabricated."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FIRST = ["Nimal", "Kamala", "Ruwan", "Dilani", "Farook", "Tharshini", "Suresh", "Anoma"]
LAST = ["Perera", "Silva", "Fernando", "Nadarajah", "Jayasuriya", "Cader", "Bandara", "Gunaratne"]
STREETS = ["Sample Road", "Example Lane", "Demo Mawatha", "Test Street"]
REGIONS = ["Colombo", "Kandy", "Galle", "Jaffna"]


def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tech = rng.choice(["fibre", "copper"], rows, p=[0.7, 0.3])
    area_outage = rng.random(rows) < 0.12
    line_damage = rng.random(rows) < 0.25
    cpe_fault = rng.random(rows) < 0.15

    signal_margin = rng.normal(8, 2.5, rows) - 7 * line_damage - 3 * area_outage
    los = rng.random(rows) < (0.03 + 0.55 * line_damage + 0.65 * area_outage)
    online = rng.random(rows) < (0.93 - 0.55 * line_damage - 0.75 * area_outage - 0.35 * cpe_fault).clip(0.05)
    df = pd.DataFrame({
        "ticket_id": [f"TKT-{i:06d}" for i in range(1, rows + 1)],
        "customer_name": [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(rows)],
        # 079 is used as an unallocated prefix, and day 999 cannot exist in a real NIC.
        "phone": [f"079{n:07d}" for n in rng.integers(0, 10_000_000, rows)],
        "nic": [f"{y:02d}999{n:04d}V" for y, n in zip(rng.integers(50, 99, rows), rng.integers(0, 10_000, rows))],
        "address": [f"No {rng.integers(1, 400)}, {rng.choice(STREETS)}" for _ in range(rows)],
        "region": rng.choice(REGIONS, rows, p=[0.4, 0.25, 0.2, 0.15]),
        "access_tech": tech,
        "signal_margin_db": signal_margin.round(1),
        "loss_of_signal_alarm": los.astype(int),
        "modem_online": online.astype(int),
        "packet_loss_pct": np.clip(rng.gamma(1.2, 1.5, rows) + 9 * line_damage + 4 * cpe_fault, 0, 100).round(1),
        "sync_drops_7d": rng.poisson(1 + 7 * line_damage + 4 * cpe_fault),
        "repeat_calls_30d": rng.poisson(0.4 + 0.9 * line_damage + 0.6 * cpe_fault),
        "neighbours_affected_pct": np.clip(rng.normal(3, 3, rows) + area_outage * rng.normal(65, 15, rows), 0, 100).round(1),
        "remote_reset_done": rng.integers(0, 2, rows),
    })
    # A home visit fixes line damage and faulty equipment. It does not fix an area outage.
    needs_visit = (line_damage | (cpe_fault & (df["remote_reset_done"] == 1))) & ~area_outage
    flip = rng.random(rows) < 0.04  # label noise from inconsistent closure codes
    df["field_visit_required"] = (needs_visit ^ flip).astype(int)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=6000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="data/raw/tickets.csv")
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    generate(a.rows, a.seed).to_csv(a.out, index=False)
    print(f"wrote {a.rows} synthetic tickets to {a.out}")
