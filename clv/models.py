"""BG/NBD (Fader, Hardie & Lee 2005) and Gamma-Gamma (Fader, Hardie & Lee 2005b), fitted by maximum likelihood.

Implemented from the papers' formulas with numpy/scipy, so there is no dependency on unmaintained packages.
Time unit: months.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1


class BetaGeoFitter:
    """Repeat purchases (x) by recency (t_x) and age (T); each customer may drop out after a purchase."""

    def fit(self, x, t_x, T):
        x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))

        def nll(log_params):
            r, alpha, a, b = np.exp(log_params)
            ln_a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
            ln_a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
            ln_a3 = -(r + x) * np.log(alpha + T)
            ln_a4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + t_x), -np.inf)
            return -np.sum(ln_a1 + ln_a2 + np.logaddexp(ln_a3, ln_a4))

        res = minimize(nll, np.log([0.5, 1.0, 0.8, 2.5]), method="L-BFGS-B",
                       bounds=[(-6, 6)] * 4)  # keeps parameters in a sensible range
        self.r_, self.alpha_, self.a_, self.b_ = np.exp(res.x)
        self.converged_ = res.success
        return self

    def expected_purchases(self, t, x, t_x, T):
        """Expected repeat purchases in the next t months, given each customer's history."""
        r, alpha, a, b = self.r_, self.alpha_, self.a_, self.b_
        x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))
        hyp = hyp2f1(r + x, b + x, a + b + x - 1, t / (alpha + T + t))
        first = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp)
        denom = 1 + np.where(x > 0, a / np.maximum(b + x - 1, 1e-12) * ((alpha + T) / (alpha + t_x)) ** (r + x), 0)
        return first / denom

    def prob_alive(self, x, t_x, T):
        r, alpha, a, b = self.r_, self.alpha_, self.a_, self.b_
        x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))
        term = np.where(x > 0, a / np.maximum(b + x - 1, 1e-12) * ((alpha + T) / (alpha + t_x)) ** (r + x), 0)
        return 1 / (1 + term)


class GammaGammaFitter:
    """Average order value, assuming spend per order is independent of purchase frequency."""

    def fit(self, frequency, monetary_value):
        x, m = np.asarray(frequency, float), np.asarray(monetary_value, float)

        def nll(log_params):
            p, q, v = np.exp(log_params)
            ll = (gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(v)
                  + (p * x - 1) * np.log(m) + p * x * np.log(x) - (p * x + q) * np.log(x * m + v))
            return -np.sum(ll)

        res = minimize(nll, np.log([2.0, 3.0, 100.0]), method="L-BFGS-B", bounds=[(-6, 6), (np.log(1.01), 8), (-6, 10)])
        self.p_, self.q_, self.v_ = np.exp(res.x)
        return self

    def expected_average_value(self, frequency, monetary_value):
        x, m = np.asarray(frequency, float), np.asarray(monetary_value, float)
        p, q, v = self.p_, self.q_, self.v_
        return (p * (v + x * m)) / (p * x + q - 1)
