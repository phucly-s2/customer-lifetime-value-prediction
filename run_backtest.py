"""Back-test the 12-month LTV model on 2022 cohorts, then forecast 2023 cohorts with two scenarios.

Mirrors a real set-up: in December 2023, the June/July/August 2023 cohorts have 5/4/3 months of history.
The same months of history are used for the 2022 back-test cohorts, whose full 12 months are known.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from clv.backtest import actual_ltv12, calibrate_weight, predict_ltv12
from clv.data import generate

OUT = Path("results"); OUT.mkdir(exist_ok=True)
df = generate()
history = {6: 5, 7: 4, 8: 3}   # cohort month -> months of history available
test = {pd.Timestamp(f"2022-{m:02d}-01"): k for m, k in history.items()}
live = {pd.Timestamp(f"2023-{m:02d}-01"): k for m, k in history.items()}

# One adjustment weight per length of history, calibrated on all Jan-Aug 2022 cohorts (8 cohorts each)
calib_cohorts = list(pd.date_range("2022-01-01", "2022-08-01", freq="MS"))
weights = {k: calibrate_weight(df, calib_cohorts, k) for k in sorted(set(history.values()))}
lines = ["## 1. Back-test on 2022 cohorts", "",
         "| Cohort | Months of history | Raw model | Adjusted model | Actual | Raw error | Adjusted error |",
         "|---|---|---|---|---|---|---|"]
for c, k in test.items():
    raw, adj, act = predict_ltv12(df, c, k), predict_ltv12(df, c, k, weights[k]), actual_ltv12(df, c)
    lines.append(f"| {c:%b %Y} | M0–M{k} | ${raw:,.0f} | ${adj:,.0f} | ${act:,.0f} | {raw/act-1:+.1%} | {adj/act-1:+.1%} |")
lines += ["", "Adjustment weights (share of predicted future value removed), calibrated on Jan–Aug 2022 cohorts: "
          + ", ".join(f"**{v:.0%}** with {k} months of history" for k, v in weights.items()) + ".", "",
          "## 2. Forecast for 2023 cohorts", "",
          "| Cohort | Optimistic (raw) | Pessimistic (adjusted) | Aggregate (average) | Actual, known later | Adjusted error | Aggregate error |",
          "|---|---|---|---|---|---|---|"]
agg_rows = []
for c, k in live.items():
    opt, pes, act = predict_ltv12(df, c, k), predict_ltv12(df, c, k, weights[k]), actual_ltv12(df, c)
    agg = (opt + pes) / 2
    agg_rows.append((c, opt, pes, agg, act))
    lines.append(f"| {c:%b %Y} | ${opt:,.0f} | ${pes:,.0f} | ${agg:,.0f} | ${act:,.0f} | {pes/act-1:+.1%} | {agg/act-1:+.1%} |")
(OUT / "backtest.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
labels = [f"{c:%b %Y}" for c, *_ in agg_rows]
x = range(len(labels))
for i, (name, color) in enumerate([("Optimistic", "#9ec5e8"), ("Pessimistic", "#2a6f97"), ("Aggregate", "#1b3a57"), ("Actual", "#c44536")]):
    ax.bar([j + (i - 1.5) * 0.2 for j in x], [row[i + 1] for row in agg_rows], width=0.2, label=name, color=color)
ax.set_xticks(list(x), labels)
ax.set_ylabel("12-month LTV per customer ($)")
ax.set_title("12-month LTV forecast vs. actual, 2023 cohorts (synthetic data)")
ax.legend(frameon=False, ncol=4, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "forecast_vs_actual.png")

# 12-month value curve: month 1 -> 12, for each 2023 cohort
from clv.backtest import actual_curve, ltv_curve  # noqa: E402

plt.rcParams.update({"text.parse_math": False, "axes.titlelocation": "left"})
BLUE, ORANGE, GRAY, TEXT2 = "#257de0", "#f47230", "#9a9a9a", "#666666"
fig, axes = plt.subplots(1, 3, figsize=(11, 4), dpi=160, sharey=True)
months = list(range(1, 13))
for ax, (c, k) in zip(axes, live.items()):
    opt, pes = ltv_curve(df, c, k), ltv_curve(df, c, k, weights[k])
    agg, act = (opt + pes) / 2, actual_curve(df, c)
    ax.fill_between(months[k - 1:], pes.loc[k:], opt.loc[k:], color=BLUE, alpha=0.15, lw=0,
                    label="Range: pessimistic – optimistic")
    ax.plot(months[:k], act.loc[:k], color="#191919", lw=2.2, label="Actual to date")
    ax.plot(months[k - 1:], agg.loc[k:], color=BLUE, lw=2, ls="--", label="Forecast (aggregate)")
    ax.plot(months, act, "o", color=ORANGE, ms=3.5, label="Actual, known later")
    ax.axvline(k, color=GRAY, lw=0.8, ls=":")
    ax.text(k + 0.15, 5, f"forecast from M{k}", color=TEXT2, fontsize=8, va="bottom")
    ax.text(12.2, agg[12], f"${agg[12]:,.0f}", color=BLUE, fontsize=9, va="center")
    ax.set_title(f"{c:%b %Y} cohort ({k} months of history)", fontsize=10)
    ax.set_xticks(months); ax.set_xlim(0.5, 13.3)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Month since first box")
axes[0].set_ylabel("Cumulative value per customer ($)")
axes[0].yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
axes[0].set_ylim(bottom=0)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Predicted customer value over the next 12 months (synthetic data)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "ltv_curve_12m.png")

curve_lines = ["", "## 3. Predicted cumulative value by month (aggregate scenario)", "",
               "| Cohort | " + " | ".join(f"M{m}" for m in months) + " |", "|---|" + "---|" * 12]
for c, k in live.items():
    agg = (ltv_curve(df, c, k) + ltv_curve(df, c, k, weights[k])) / 2
    curve_lines.append(f"| {c:%b %Y} | " + " | ".join(f"${v:,.0f}" for v in agg) + " |")
with open(OUT / "backtest.md", "a") as f:
    f.write("\n".join(curve_lines) + "\n")
print("\n".join(curve_lines))
