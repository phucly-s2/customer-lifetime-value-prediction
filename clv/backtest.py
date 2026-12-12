"""Back-test and calibration, as done in practice for 12-month LTV forecasting.

1. For each cohort, use months 0..k as calibration data and predict months k+1..12.
2. Compare predicted vs. actual 12-month LTV on older cohorts whose full 12 months are known.
3. If the model over-predicts, find the adjustment weight that brings the error under 5%.
4. For recent cohorts, report an optimistic scenario (raw model), a pessimistic one (adjusted)
   and their average.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import BetaGeoFitter, GammaGammaFitter


def rfm(df: pd.DataFrame, last_month: int) -> pd.DataFrame:
    """Recency/frequency/monetary summary using months 0..last_month (month 0 = first box, not a repeat)."""
    d = df[df["month_index"] <= last_month]
    rep = d[d["month_index"] > 0]
    g = rep.groupby("customer_id")
    out = pd.DataFrame({"customer_id": d["customer_id"].unique()}).set_index("customer_id")
    out["frequency"] = g.size()
    out["recency"] = g["month_index"].max()
    out["monetary_value"] = g["box_value"].mean()
    out = out.fillna({"frequency": 0, "recency": 0})
    out["T"] = float(last_month)
    out["value_to_date"] = d.groupby("customer_id")["box_value"].sum()
    return out


def predict_ltv12(df: pd.DataFrame, cohort, last_month: int, weight: float = 0.0) -> float:
    """Average 12-month LTV for a cohort: actual value to date + predicted value until month 12.

    weight = share by which the predicted future value is reduced (0 = raw model).
    """
    c = df[df["cohort_month"] == cohort]
    s = rfm(c, last_month)
    bg = BetaGeoFitter().fit(s["frequency"], s["recency"], s["T"])
    rep = s[s["frequency"] > 0]
    gg = GammaGammaFitter().fit(rep["frequency"], rep["monetary_value"])
    pop_aov = rep["monetary_value"].mean()
    aov = np.where(s["frequency"] > 0,
                   gg.expected_average_value(s["frequency"].clip(lower=1), s["monetary_value"].fillna(pop_aov)),
                   gg.p_ * gg.v_ / (gg.q_ - 1))
    future = bg.expected_purchases(12 - last_month, s["frequency"], s["recency"], s["T"]) * aov
    return float((s["value_to_date"] + future * (1 - weight)).mean())


def actual_ltv12(df: pd.DataFrame, cohort) -> float:
    c = df[(df["cohort_month"] == cohort) & (df["month_index"] <= 12)]
    return float(c.groupby("customer_id")["box_value"].sum().mean())


def value_to_date(df: pd.DataFrame, cohort, last_month: int) -> float:
    """Average actual value per customer up to last_month (the part the adjustment weight does not touch)."""
    c = df[df["cohort_month"] == cohort]
    ids = c["customer_id"].unique()
    seen = c[c["month_index"] <= last_month].groupby("customer_id")["box_value"].sum()
    return float(seen.reindex(ids, fill_value=0).mean())


def calibrate_weight(df, cohorts, last_month, target=0.05, grid=np.arange(0, 0.51, 0.01)) -> float:
    """Smallest weight that brings the mean absolute error on back-test cohorts under the target.

    Prediction with weight w = value to date + (1 - w) x predicted future value.
    last_month: an int, or a dict {cohort: last observed month}.
    """
    lm = last_month if isinstance(last_month, dict) else {c: last_month for c in cohorts}
    raw = {c: predict_ltv12(df, c, lm[c]) for c in cohorts}
    seen = {c: value_to_date(df, c, lm[c]) for c in cohorts}
    act = {c: actual_ltv12(df, c) for c in cohorts}
    for w in grid:
        errs = [abs((seen[c] + (1 - w) * (raw[c] - seen[c])) / act[c] - 1) for c in cohorts]
        if np.mean(errs) < target:
            return float(round(w, 2))
    return float(grid[-1])


def ltv_curve(df: pd.DataFrame, cohort, last_month: int, weight: float = 0.0, horizon: int = 12) -> pd.Series:
    """Average cumulative value per customer for months 1..horizon after the first box.

    Months up to last_month are actual; later months are actual to date + predicted future value
    (reduced by `weight`, as in predict_ltv12). Month m includes the first box (month 0).
    """
    c = df[df["cohort_month"] == cohort]
    ids = c["customer_id"].unique()
    s = rfm(c, last_month)
    bg = BetaGeoFitter().fit(s["frequency"], s["recency"], s["T"])
    rep = s[s["frequency"] > 0]
    gg = GammaGammaFitter().fit(rep["frequency"], rep["monetary_value"])
    pop_aov = rep["monetary_value"].mean()
    aov = np.where(s["frequency"] > 0,
                   gg.expected_average_value(s["frequency"].clip(lower=1), s["monetary_value"].fillna(pop_aov)),
                   gg.p_ * gg.v_ / (gg.q_ - 1))
    out = {}
    for m in range(1, horizon + 1):
        if m <= last_month:
            seen = c[c["month_index"] <= m].groupby("customer_id")["box_value"].sum()
            out[m] = float(seen.reindex(ids, fill_value=0).mean())
        else:
            future = bg.expected_purchases(m - last_month, s["frequency"], s["recency"], s["T"]) * aov
            out[m] = float((s["value_to_date"] + future * (1 - weight)).mean())
    return pd.Series(out, name="cumulative_value")


def actual_curve(df: pd.DataFrame, cohort, horizon: int = 12) -> pd.Series:
    c = df[df["cohort_month"] == cohort]
    ids = c["customer_id"].unique()
    return pd.Series({m: float(c[c["month_index"] <= m].groupby("customer_id")["box_value"].sum().reindex(ids, fill_value=0).mean())
                      for m in range(1, horizon + 1)}, name="actual")
