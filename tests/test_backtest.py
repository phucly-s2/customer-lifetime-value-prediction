import pytest
import pandas as pd

from clv.backtest import actual_ltv12, predict_ltv12
from clv.data import generate


def test_adjustment_lowers_prediction_and_data_is_reproducible():
    df = generate(n_customers=3000, seed=3)
    assert df.equals(generate(n_customers=3000, seed=3))
    c = pd.Timestamp("2022-06-01")
    assert predict_ltv12(df, c, 5, weight=0.3) < predict_ltv12(df, c, 5)
    assert actual_ltv12(df, c) > 0


def test_ltv_curve_is_cumulative_and_matches_ltv12():
    from clv.backtest import actual_curve, ltv_curve, predict_ltv12
    from clv.data import generate
    import pandas as pd
    df = generate(n_customers=3000)
    c = pd.Timestamp("2022-06-01")
    curve = ltv_curve(df, c, last_month=4)
    assert list(curve.index) == list(range(1, 13))
    assert (curve.diff().dropna() >= -1e-9).all()                      # cumulative value never decreases
    assert curve[12] == pytest.approx(predict_ltv12(df, c, 4))          # month 12 = the 12-month LTV forecast
    act = actual_curve(df, c)
    assert curve[4] == pytest.approx(act[4])                            # history months are actuals
