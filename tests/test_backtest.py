import pandas as pd

from clv.backtest import actual_ltv12, predict_ltv12
from clv.data import generate


def test_adjustment_lowers_prediction_and_data_is_reproducible():
    df = generate(n_customers=3000, seed=3)
    assert df.equals(generate(n_customers=3000, seed=3))
    c = pd.Timestamp("2022-06-01")
    assert predict_ltv12(df, c, 5, weight=0.3) < predict_ltv12(df, c, 5)
    assert actual_ltv12(df, c) > 0
