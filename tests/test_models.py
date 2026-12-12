from __future__ import annotations

import numpy as np

from clv.models import BetaGeoFitter, GammaGammaFitter


def _simulate_bgnbd(n=8000, T=12.0, H=12.0, seed=1, r=0.8, alpha=3.0, a=0.9, b=3.0):
    rng = np.random.default_rng(seed)
    x, tx, fut = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        lam, p, t = rng.gamma(r, 1 / alpha), rng.beta(a, b), 0.0
        while True:
            t += rng.exponential(1 / lam)
            if t > T + H:
                break
            if t <= T:
                x[i] += 1
                tx[i] = t
            else:
                fut[i] += 1
            if rng.random() < p:
                break
    return x, tx, np.full(n, T), fut, H


def test_bgnbd_recovers_parameters_and_predicts_holdout():
    x, tx, T, fut, H = _simulate_bgnbd()
    bg = BetaGeoFitter().fit(x, tx, T)
    assert abs(bg.r_ - 0.8) < 0.15 and abs(bg.alpha_ - 3.0) < 0.6
    pred = bg.expected_purchases(H, x, tx, T).mean()
    assert abs(pred / fut.mean() - 1) < 0.05


def test_prob_alive_is_one_without_repeat_purchases():
    x, tx, T, *_ = _simulate_bgnbd(n=2000)
    bg = BetaGeoFitter().fit(x, tx, T)
    assert np.allclose(bg.prob_alive(np.zeros(3), np.zeros(3), np.full(3, 12.0)), 1.0)


def test_gamma_gamma_shrinks_towards_population_mean():
    rng = np.random.default_rng(0)
    freq = rng.integers(1, 10, 3000)
    mean_value = rng.gamma(6, 15, 3000)
    gg = GammaGammaFitter().fit(freq, mean_value)
    pop = mean_value.mean()
    # a customer with one very high order is pulled towards the population mean
    est = gg.expected_average_value(np.array([1]), np.array([500.0]))[0]
    assert pop < est < 500
