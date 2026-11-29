"""Small, dependency-light OLS engine with robust and cluster-robust standard errors.

Every estimator in causalkit is built on top of this one function, so the
standard-error logic lives in exactly one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class OLSResult:
    params: np.ndarray
    se: np.ndarray
    names: list[str]
    n: int
    cov: np.ndarray = field(repr=False)
    resid: np.ndarray = field(repr=False)

    def coef(self, name: str) -> float:
        return float(self.params[self.names.index(name)])

    def stderr(self, name: str) -> float:
        return float(self.se[self.names.index(name)])

    def conf_int(self, name: str, level: float = 0.95) -> tuple[float, float]:
        z = stats.norm.ppf(0.5 + level / 2)
        b, s = self.coef(name), self.stderr(name)
        return b - z * s, b + z * s

    def pvalue(self, name: str) -> float:
        t = self.coef(name) / self.stderr(name)
        return float(2 * (1 - stats.norm.cdf(abs(t))))


def ols(
    y: np.ndarray,
    X: np.ndarray,
    names: list[str] | None = None,
    weights: np.ndarray | None = None,
    se_type: str = "HC1",
    clusters: np.ndarray | None = None,
) -> OLSResult:
    """Weighted least squares with HC1 or one-way cluster-robust (CR1) errors.

    Parameters
    ----------
    y : (n,) outcome
    X : (n, k) regressors (include a constant column yourself)
    weights : optional (n,) non-negative weights (used by RD kernels)
    se_type : "HC1" (heteroskedasticity-robust) or "cluster"
    clusters : (n,) cluster labels, required when se_type == "cluster"
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    names = names or [f"x{j}" for j in range(k)]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)

    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = XtX_inv @ Xw.T @ yw
    resid = y - X @ beta
    uw = resid * sw  # weighted residuals

    if se_type == "HC1":
        meat = (Xw * uw[:, None]).T @ (Xw * uw[:, None])
        cov = XtX_inv @ meat @ XtX_inv * n / (n - k)
    elif se_type == "cluster":
        if clusters is None:
            raise ValueError("clusters must be given when se_type='cluster'")
        clusters = np.asarray(clusters)
        groups = np.unique(clusters)
        G = len(groups)
        meat = np.zeros((k, k))
        for g in groups:
            m = clusters == g
            s = Xw[m].T @ uw[m]
            meat += np.outer(s, s)
        adj = G / (G - 1) * (n - 1) / (n - k)
        cov = XtX_inv @ meat @ XtX_inv * adj
    else:
        raise ValueError(f"unknown se_type {se_type!r}")

    return OLSResult(beta, np.sqrt(np.diag(cov)), names, n, cov, resid)
