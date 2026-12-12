# Customer Lifetime Value Prediction (BG/NBD + Gamma-Gamma)

Forecasts the **12-month lifetime value (LTV)** of new customers in a subscription-box business, back-tests the forecast against cohorts whose outcome is known, and **calibrates the model when it systematically over-predicts**. The forecast is the kind used as an input to a revenue model.

> Rebuilt from scratch on **synthetic data** (`clv/data.py`). No company data, code or figures are included.

## Approach

| Step | What it does |
|---|---|
| 1. RFM summary | For each customer: **R**ecency (month of last repeat box), **F**requency (number of repeat boxes), **M**onetary value (average box value) |
| 2. BG/NBD | Predicts how many more boxes each customer will order, allowing for customers who quietly stop ordering |
| 3. Gamma-Gamma | Predicts each customer's average box value, pulling extreme values towards the population mean |
| 4. 12-month LTV | Actual value to date + predicted boxes × predicted box value, up to month 12 |
| 5. Back-test | Predicts 2022 cohorts from their first 3–5 months and compares with their actual 12-month LTV |
| 6. Calibration | Finds the adjustment weight on predicted future value that brings the back-test error under 5% |
| 7. Scenarios | For new cohorts: optimistic (raw model), pessimistic (adjusted) and their average |

Both models are implemented directly from the papers' likelihood functions with NumPy and SciPy, without the unmaintained `lifetimes` package. A test checks that the BG/NBD fit recovers known parameters on simulated data and predicts the hold-out period within 5%.

## Results (synthetic data)

![Forecast vs actual](results/forecast_vs_actual.png)

**Back-test on 2022 cohorts.** The raw model over-predicts by 15–32%. Most of the error comes from customers predicted to keep ordering who had in fact churned. The data generator includes this kind of sudden churn (for example after a failed payment), which the BG/NBD model doesn't capture. Removing 31–35% of the predicted future value, calibrated on eight 2022 cohorts, brings the error down to 0–6%.

**Forecast for 2023 cohorts.** These are scored against their actual 12-month LTV, which was observed later:

| Cohort | Optimistic | Pessimistic (adjusted) | Aggregate | Actual | Adjusted error |
|---|---|---|---|---|---|
| Jun 2023 | $317 | $275 | $296 | $253 | +9.0% |
| Jul 2023 | $315 | $265 | $290 | $258 | +2.4% |
| Aug 2023 | $322 | $260 | $291 | $239 | +8.8% |

**Predicted value over the next 12 months.** The chart shows cumulative value per customer from month 1 to month 12:

- **Actual to date:** the cohort's real history.
- **Forecast:** the aggregate scenario, inside the pessimistic–optimistic range.
- **Actual, known later:** the realised values, for comparison.

![12-month value curve](results/ltv_curve_12m.png)

The curve flattens over time as customers churn. Cohorts with less history have a wider range. The realised value tracks the pessimistic edge, which is why the calibration step matters.

Full output, including the month-by-month values: [`results/backtest.md`](results/backtest.md).

**Takeaways**

- An uncalibrated model can look reasonable but consistently over-predict. Back-testing on cohorts with known outcomes catches this before the forecast is used.
- The adjustment should depend on how much history a cohort has. Less history means more over-prediction (35% with 3 months vs. 31% with 5).
- On this synthetic data, the adjusted scenario is the most accurate, and averaging it with the raw model brings back part of the bias. On real data, which scenario to trust should be decided by the back-test.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q        # model tests, including parameter recovery on simulated data
python run_backtest.py     # writes results/backtest.md and the charts
```

## Structure

```
clv/data.py       synthetic subscription data (BG/NBD + Gamma-Gamma process, plus unmodelled churn)
clv/models.py     BG/NBD and Gamma-Gamma maximum-likelihood fitters
clv/backtest.py   RFM summary, 12-month LTV, calibration, month-by-month value curve
run_backtest.py   back-test, 2023 forecast and charts
```

## References

- Fader, Hardie & Lee (2005). "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model. *Marketing Science*.
- Fader, Hardie & Lee (2005). RFM and CLV: Using Iso-Value Curves for Customer Base Analysis. *Journal of Marketing Research*.
- Fader & Hardie (2013). The Gamma-Gamma Model of Monetary Value.
