"""Synthetic subscription-box data. No real company data is used.

Each customer joins in a monthly cohort and receives a first box (month 0). After that, a customer
orders boxes at a personal rate (gamma-distributed) and can become inactive after any order
(beta-distributed dropout), which is the BG/NBD story. Box values follow a Gamma-Gamma structure.

To mimic what happens in practice, some customers also churn suddenly (e.g. a failed payment)
in a way the BG/NBD model does not capture. This is what makes the raw model over-predict,
the problem the back-test and calibration step is designed to catch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate(n_customers: int = 12_000, start: str = "2022-01-01", end: str = "2023-12-01",
             horizon_end: str = "2024-12-01", seed: int = 7, shock_churn: float = 0.005) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cohorts = pd.date_range(start, end, freq="MS")
    horizon = pd.Timestamp(horizon_end)
    rows = []
    for cid in range(n_customers):
        cohort = cohorts[rng.integers(len(cohorts))]
        lam = rng.gamma(shape=1.2, scale=1 / 4.0)        # orders per month while active (~0.3)
        p_drop = rng.beta(1.3, 4.0)                      # chance of becoming inactive after an order
        mean_box = rng.gamma(6.0, 1 / 6.0) * 85          # customer's average box value, ~$85
        months_available = (horizon.year - cohort.year) * 12 + horizon.month - cohort.month
        # month 0: first box always shipped
        rows.append((cid, cohort, 0, max(rng.gamma(4.0, mean_box / 4.0), 15.0)))
        t, alive = 0.0, True
        while alive:
            t += rng.exponential(1 / lam)
            month = int(np.ceil(t))
            if month > months_available:
                break
            if rng.random() < shock_churn * month:        # extra churn the model does not see
                break
            rows.append((cid, cohort, month, max(rng.gamma(4.0, mean_box / 4.0), 15.0)))
            alive = rng.random() > p_drop
    df = pd.DataFrame(rows, columns=["customer_id", "cohort_month", "month_index", "box_value"])
    # one box per customer per month at most (monthly subscription)
    df = df.groupby(["customer_id", "cohort_month", "month_index"], as_index=False)["box_value"].sum()
    df["order_month"] = [c + pd.DateOffset(months=int(m)) for c, m in zip(df["cohort_month"], df["month_index"])]
    return df.sort_values(["customer_id", "month_index"]).reset_index(drop=True)
