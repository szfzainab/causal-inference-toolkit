"""Data-generating processes with a *known* true effect, used to validate every estimator."""
from __future__ import annotations

import numpy as np
import pandas as pd


def did_panel(n_units=200, n_periods=10, treat_share=0.5, treat_time=6, effect=2.0,
              seed=0, dynamic=False) -> pd.DataFrame:
    """Panel with unit FE, common time shocks, and selection on levels (not trends).

    Naive treated-vs-control comparisons are biased because treated units have
    higher baseline outcomes; DiD removes this.
    """
    rng = np.random.default_rng(seed)
    units = np.arange(n_units)
    treated = rng.random(n_units) < treat_share
    alpha = rng.normal(0, 1, n_units) + 3 * treated          # selection on levels
    gamma = np.cumsum(rng.normal(0.3, 0.5, n_periods))        # common shocks
    rows = []
    for i in units:
        for t in range(n_periods):
            on = treated[i] and t >= treat_time
            tau = effect * (1 + 0.5 * (t - treat_time)) if (dynamic and on) else effect * on
            y = alpha[i] + gamma[t] + tau + rng.normal(0, 1)
            rows.append((i, t, int(treated[i]), int(t >= treat_time), int(on), y,
                         treat_time if treated[i] else np.nan))
    return pd.DataFrame(rows, columns=["unit", "time", "treated", "post", "D", "y", "first_treated"])


def iv_data(n=5000, effect=1.5, strength=0.8, confounding=1.0, seed=0) -> pd.DataFrame:
    """Unobserved ability `u` raises both schooling `d` and wages `y` -> OLS is biased upward.

    The instrument `z` (e.g. distance to college) shifts `d` but not `y` directly.
    """
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    z = rng.normal(size=n)
    d = strength * z + confounding * u + rng.normal(size=n)
    y = effect * d + 2 * confounding * u + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "z": z})


def rd_data(n=4000, effect=0.4, cutoff=0.0, seed=0) -> pd.DataFrame:
    """Scholarship awarded when test score x >= cutoff; outcome is non-linear in x."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    y = 0.5 + 0.8 * x - 0.6 * x ** 2 + 0.3 * x ** 3 + effect * (x >= cutoff) + rng.normal(0, 0.3, n)
    return pd.DataFrame({"x": x, "y": y})


def synth_panel(n_donors=20, n_periods=30, treat_time=20, effect=-3.0, seed=0) -> pd.DataFrame:
    """Factor model: the treated unit is a convex mix of donors plus noise, then hit by a shock."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_periods)
    factors = np.column_stack([np.ones(n_periods), t / n_periods,
                               np.sin(t / 3), np.cumsum(rng.normal(0, 0.3, n_periods))])
    loadings = rng.normal(1, 0.5, (n_donors, factors.shape[1]))
    donors = factors @ loadings.T + rng.normal(0, 0.2, (n_periods, n_donors))
    w_true = rng.dirichlet(np.ones(4))
    idx = rng.choice(n_donors, 4, replace=False)
    treated = donors[:, idx] @ w_true + rng.normal(0, 0.2, n_periods)
    treated = treated + effect * (t >= treat_time)
    panel = pd.DataFrame(donors, columns=[f"donor_{j}" for j in range(n_donors)])
    panel.insert(0, "treated", treated)
    panel.index.name = "time"
    return panel
