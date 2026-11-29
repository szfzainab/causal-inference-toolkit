"""Synthetic control (Abadie, Diamond & Hainmueller 2010) with placebo-in-space inference."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class SynthResult:
    weights: pd.Series          # donor weights (non-negative, sum to 1)
    treated_path: pd.Series
    synthetic_path: pd.Series
    gap: pd.Series              # treated - synthetic
    pre_rmspe: float
    post_rmspe: float
    att: float                  # mean post-treatment gap
    placebo_pvalue: float | None = None

    @property
    def ratio(self) -> float:
        return self.post_rmspe / self.pre_rmspe


def _simplex_weights(X1: np.ndarray, X0: np.ndarray) -> np.ndarray:
    """min ||X1 - X0 w||^2  s.t.  w >= 0, sum(w) = 1."""
    J = X0.shape[1]
    obj = lambda w: np.sum((X1 - X0 @ w) ** 2)
    grad = lambda w: -2 * X0.T @ (X1 - X0 @ w)
    res = minimize(obj, np.full(J, 1 / J), jac=grad, method="SLSQP",
                   bounds=[(0, 1)] * J,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 1000, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def synth(panel: pd.DataFrame, treated_unit, treatment_time,
          placebo: bool = True) -> SynthResult:
    """panel: wide DataFrame, index = time, columns = units, values = outcome.

    Matches on the full pre-treatment outcome path. If `placebo`, every donor
    is in turn treated as fake-treated; the p-value is the share of units whose
    post/pre RMSPE ratio is at least as large as the treated unit's.
    """
    pre = panel.index < treatment_time
    post = ~pre

    def fit(unit):
        donors = [c for c in panel.columns if c != unit and c != treated_unit] \
            if unit != treated_unit else [c for c in panel.columns if c != unit]
        X1 = panel.loc[pre, unit].to_numpy()
        X0 = panel.loc[pre, donors].to_numpy()
        w = _simplex_weights(X1, X0)
        synth_path = panel[donors].to_numpy() @ w
        gap = panel[unit].to_numpy() - synth_path
        pre_r = float(np.sqrt(np.mean(gap[pre] ** 2)))
        post_r = float(np.sqrt(np.mean(gap[post] ** 2)))
        return donors, w, synth_path, gap, pre_r, post_r

    donors, w, sp, gap, pre_r, post_r = fit(treated_unit)
    res = SynthResult(
        weights=pd.Series(w, index=donors).sort_values(ascending=False),
        treated_path=panel[treated_unit],
        synthetic_path=pd.Series(sp, index=panel.index),
        gap=pd.Series(gap, index=panel.index),
        pre_rmspe=pre_r, post_rmspe=post_r, att=float(gap[post].mean()),
    )
    if placebo:
        ratios = [post_r / pre_r]
        for u in panel.columns:
            if u == treated_unit:
                continue
            *_, p_pre, p_post = fit(u)
            ratios.append(p_post / max(p_pre, 1e-12))
        res.placebo_pvalue = float(np.mean(np.array(ratios) >= ratios[0]))
    return res
