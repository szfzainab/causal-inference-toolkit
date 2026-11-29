"""Instrumental variables via two-stage least squares (2SLS)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._ols import ols


@dataclass
class IVResult:
    effect: float
    se: float
    ci: tuple[float, float]
    pvalue: float
    first_stage_F: float
    ols_effect: float
    n: int

    def __str__(self) -> str:
        weak = "  <-- weak instrument warning (F < 10)" if self.first_stage_F < 10 else ""
        return (f"2SLS effect = {self.effect:.4f} (se {self.se:.4f}), 95% CI "
                f"[{self.ci[0]:.4f}, {self.ci[1]:.4f}]\n"
                f"naive OLS   = {self.ols_effect:.4f}\n"
                f"first-stage F = {self.first_stage_F:.1f}{weak}")


def tsls(y, d, z, controls=None) -> IVResult:
    """Just- or over-identified 2SLS with heteroskedasticity-robust (HC1) errors.

    y : outcome, d : endogenous regressor, z : (n,) or (n, m) instruments,
    controls : optional (n, p) exogenous covariates (a constant is added).
    """
    y, d = np.asarray(y, float), np.asarray(d, float)
    Z = np.asarray(z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    n = len(y)
    W = np.ones((n, 1)) if controls is None else np.column_stack([np.ones(n), controls])

    # First stage: d on instruments + controls, robust F-test on the instruments.
    Xf = np.column_stack([Z, W])
    fs = ols(d, Xf)
    m = Z.shape[1]
    b, V = fs.params[:m], fs.cov[:m, :m]
    F = float(b @ np.linalg.solve(V, b) / m)

    # Second stage with the correct 2SLS sandwich (residuals use actual d).
    X = np.column_stack([d, W])
    P = Xf @ np.linalg.pinv(Xf.T @ Xf) @ Xf.T
    Xhat = P @ X
    A = np.linalg.pinv(Xhat.T @ Xhat)
    beta = A @ Xhat.T @ y
    u = y - X @ beta
    k = X.shape[1]
    meat = (Xhat * u[:, None]).T @ (Xhat * u[:, None])
    cov = A @ meat @ A * n / (n - k)
    se = float(np.sqrt(cov[0, 0]))
    zc = stats.norm.ppf(0.975)
    eff = float(beta[0])
    p = float(2 * (1 - stats.norm.cdf(abs(eff / se))))

    naive = ols(y, X).params[0]
    return IVResult(eff, se, (eff - zc * se, eff + zc * se), p, F, float(naive), n)
