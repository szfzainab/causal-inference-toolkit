"""Difference-in-differences: the classic 2x2, two-way fixed effects, and event studies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._ols import ols


@dataclass
class Estimate:
    effect: float
    se: float
    ci: tuple[float, float]
    pvalue: float
    n: int

    def __str__(self) -> str:
        return (f"effect = {self.effect:.4f} (se {self.se:.4f}), "
                f"95% CI [{self.ci[0]:.4f}, {self.ci[1]:.4f}], p = {self.pvalue:.4f}, n = {self.n}")


def _demean_two_way(df: pd.DataFrame, cols: list[str], unit: str, time: str,
                    tol: float = 1e-10, max_iter: int = 500) -> pd.DataFrame:
    """Remove unit and time fixed effects by alternating projections.

    Works for balanced and unbalanced panels (for a balanced panel it converges
    in a single pass).
    """
    out = df[cols].astype(float).copy()
    for _ in range(max_iter):
        before = out.to_numpy().copy()
        out = out - out.groupby(df[unit]).transform("mean")
        out = out - out.groupby(df[time]).transform("mean")
        if np.max(np.abs(out.to_numpy() - before)) < tol:
            break
    return out


def did_2x2(df: pd.DataFrame, outcome: str, treated: str, post: str,
            cluster: str | None = None) -> Estimate:
    """Canonical 2x2 DiD:  y = a + b*treated + c*post + delta*(treated*post) + e.

    `delta` is the average treatment effect on the treated under parallel trends.
    """
    d = df[[outcome, treated, post]].astype(float)
    X = np.column_stack([np.ones(len(d)), d[treated], d[post], d[treated] * d[post]])
    names = ["const", "treated", "post", "did"]
    kw = {"se_type": "cluster", "clusters": df[cluster].to_numpy()} if cluster else {}
    r = ols(d[outcome].to_numpy(), X, names, **kw)
    return Estimate(r.coef("did"), r.stderr("did"), r.conf_int("did"), r.pvalue("did"), r.n)


def twfe_did(df: pd.DataFrame, outcome: str, treatment: str, unit: str, time: str) -> Estimate:
    """Two-way fixed-effects DiD with errors clustered by unit.

    Caution: with staggered adoption *and* effects that change over time, TWFE
    can be biased (Goodman-Bacon 2021). Use `event_study` to inspect dynamics.
    """
    dm = _demean_two_way(df, [outcome, treatment], unit, time)
    r = ols(dm[outcome].to_numpy(), dm[[treatment]].to_numpy(), [treatment],
            se_type="cluster", clusters=df[unit].to_numpy())
    # Degrees-of-freedom note: FE absorbed by demeaning; cluster SEs remain valid
    # because clustering is at (or above) the unit level.
    return Estimate(r.coef(treatment), r.stderr(treatment), r.conf_int(treatment),
                    r.pvalue(treatment), r.n)


def event_study(df: pd.DataFrame, outcome: str, unit: str, time: str, first_treated: str,
                leads: int = 4, lags: int = 4, ref: int = -1) -> pd.DataFrame:
    """Dynamic DiD with relative-time dummies (binned at the end points).

    `first_treated` holds the period a unit is first treated (NaN = never treated).
    Returns one row per relative period with the estimate and 95% CI; the
    reference period `ref` is normalised to zero.
    """
    d = df.copy()
    rel = d[time] - d[first_treated]
    rel = rel.clip(lower=-leads, upper=lags)
    periods = [k for k in range(-leads, lags + 1) if k != ref]
    dummy_cols = []
    for k in periods:
        c = f"rel_{k}"
        d[c] = ((rel == k) & d[first_treated].notna()).astype(float)
        dummy_cols.append(c)
    dm = _demean_two_way(d, [outcome] + dummy_cols, unit, time)
    r = ols(dm[outcome].to_numpy(), dm[dummy_cols].to_numpy(), dummy_cols,
            se_type="cluster", clusters=d[unit].to_numpy())
    rows = [{"rel_time": ref, "estimate": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0}]
    for k, c in zip(periods, dummy_cols):
        lo, hi = r.conf_int(c)
        rows.append({"rel_time": k, "estimate": r.coef(c), "se": r.stderr(c),
                     "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).sort_values("rel_time").reset_index(drop=True)
