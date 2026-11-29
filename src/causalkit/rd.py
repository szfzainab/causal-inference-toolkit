"""Sharp regression discontinuity with local linear regression."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._ols import ols


@dataclass
class RDResult:
    effect: float
    se: float
    ci: tuple[float, float]
    pvalue: float
    bandwidth: float
    n_left: int
    n_right: int

    def __str__(self) -> str:
        return (f"RD effect = {self.effect:.4f} (se {self.se:.4f}), 95% CI "
                f"[{self.ci[0]:.4f}, {self.ci[1]:.4f}], h = {self.bandwidth:.3f}, "
                f"n = {self.n_left} left / {self.n_right} right")


def _kernel(u: np.ndarray, kind: str) -> np.ndarray:
    a = np.abs(u)
    if kind == "triangular":
        return np.clip(1 - a, 0, None)
    if kind == "uniform":
        return (a <= 1).astype(float)
    if kind == "epanechnikov":
        return np.clip(0.75 * (1 - u ** 2), 0, None)
    raise ValueError(kind)


def rule_of_thumb_bandwidth(x: np.ndarray, cutoff: float) -> float:
    """Simple, transparent default: a Silverman-style bandwidth on the centred running variable.

    For publication work, compare against MSE-optimal bandwidths (Calonico,
    Cattaneo & Titiunik 2014) and report sensitivity — see `bandwidth_sensitivity`.
    """
    xc = np.asarray(x, float) - cutoff
    return float(1.84 * np.std(xc) * len(xc) ** (-1 / 5))


def rd_sharp(y, x, cutoff: float = 0.0, bandwidth: float | None = None,
             kernel: str = "triangular") -> RDResult:
    """Local linear RD: separate slopes on each side, effect = jump at the cutoff."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    h = bandwidth or rule_of_thumb_bandwidth(x, cutoff)
    xc = x - cutoff
    w = _kernel(xc / h, kernel)
    keep = w > 0
    xc, yk, wk = xc[keep], y[keep], w[keep]
    right = (xc >= 0).astype(float)
    X = np.column_stack([np.ones_like(xc), right, xc, right * xc])
    r = ols(yk, X, ["const", "jump", "slope_left", "slope_diff"], weights=wk)
    eff, se = r.coef("jump"), r.stderr("jump")
    z = stats.norm.ppf(0.975)
    p = float(2 * (1 - stats.norm.cdf(abs(eff / se))))
    return RDResult(eff, se, (eff - z * se, eff + z * se), p, h,
                    int((right == 0).sum()), int(right.sum()))


def bandwidth_sensitivity(y, x, cutoff=0.0, multipliers=(0.5, 0.75, 1.0, 1.5, 2.0)):
    """Re-estimate at several bandwidths — a robustness table referees expect."""
    h0 = rule_of_thumb_bandwidth(np.asarray(x, float), cutoff)
    return [(m * h0, rd_sharp(y, x, cutoff, m * h0)) for m in multipliers]
