"""Every estimator must recover a known true effect, and the OLS engine must match statsmodels."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import causalkit as ck
from causalkit._ols import ols
from causalkit import simulate as sim


# ---------- OLS engine vs. statsmodels ----------
def test_ols_hc1_matches_statsmodels():
    rng = np.random.default_rng(1)
    X = sm.add_constant(rng.normal(size=(500, 2)))
    y = X @ [1, 2, -1] + rng.normal(size=500) * (1 + np.abs(X[:, 1]))
    ours = ols(y, X)
    ref = sm.OLS(y, X).fit(cov_type="HC1")
    np.testing.assert_allclose(ours.params, ref.params, rtol=1e-8)
    np.testing.assert_allclose(ours.se, ref.bse, rtol=1e-6)


def test_ols_cluster_matches_statsmodels():
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(50), 10)
    X = sm.add_constant(rng.normal(size=(500, 1)))
    y = X @ [0.5, 1.0] + rng.normal(size=50)[g] + rng.normal(size=500)
    ours = ols(y, X, se_type="cluster", clusters=g)
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g})
    np.testing.assert_allclose(ours.se, ref.bse, rtol=1e-6)


# ---------- Difference-in-differences ----------
def test_did_2x2_recovers_effect():
    df = sim.did_panel(effect=2.0, seed=3)
    est = ck.did_2x2(df, "y", "treated", "post", cluster="unit")
    assert est.ci[0] < 2.0 < est.ci[1]


def test_twfe_recovers_effect_and_beats_naive():
    df = sim.did_panel(effect=2.0, seed=4)
    est = ck.twfe_did(df, "y", "D", "unit", "time")
    naive = df[df.post == 1].groupby("treated").y.mean().diff().iloc[-1]
    assert abs(est.effect - 2.0) < 0.3
    assert abs(naive - 2.0) > 1.0  # selection bias makes the naive comparison wrong


def test_event_study_pretrends_flat():
    df = sim.did_panel(effect=2.0, seed=5)
    es = ck.event_study(df, "y", "unit", "time", "first_treated", leads=4, lags=3)
    pre = es[es.rel_time < -1]
    assert (pre.ci_low < 0).all() and (pre.ci_high > 0).all()
    assert es.loc[es.rel_time == 0, "estimate"].item() == pytest.approx(2.0, abs=0.4)


def test_did_coverage_monte_carlo():
    hits = 0
    for s in range(100):
        e = ck.did_2x2(sim.did_panel(n_units=100, effect=1.0, seed=100 + s),
                       "y", "treated", "post", cluster="unit")
        hits += e.ci[0] < 1.0 < e.ci[1]
    assert 0.88 <= hits / 100 <= 0.99  # nominal 95%


# ---------- IV ----------
def test_iv_fixes_omitted_variable_bias():
    df = sim.iv_data(effect=1.5, seed=6)
    r = ck.tsls(df.y, df.d, df.z)
    assert r.ci[0] < 1.5 < r.ci[1]
    assert r.ols_effect > 1.9            # OLS biased upward by ability
    assert r.first_stage_F > 100


def test_iv_matches_manual_wald_estimator():
    df = sim.iv_data(seed=7)
    r = ck.tsls(df.y, df.d, df.z)
    wald = np.cov(df.y, df.z)[0, 1] / np.cov(df.d, df.z)[0, 1]
    assert r.effect == pytest.approx(wald, rel=1e-8)


def test_weak_instrument_flagged():
    df = sim.iv_data(strength=0.02, seed=8)
    assert ck.tsls(df.y, df.d, df.z).first_stage_F < 10


# ---------- RD ----------
def test_rd_recovers_jump():
    df = sim.rd_data(effect=0.4, seed=9)
    r = ck.rd_sharp(df.y, df.x)
    assert r.ci[0] < 0.4 < r.ci[1]


def test_rd_no_effect_when_none():
    df = sim.rd_data(effect=0.0, seed=10)
    assert ck.rd_sharp(df.y, df.x).pvalue > 0.01


def test_rd_bandwidth_sensitivity_stable():
    df = sim.rd_data(effect=0.4, seed=11)
    effects = [r.effect for _, r in ck.bandwidth_sensitivity(df.y, df.x)]
    assert max(effects) - min(effects) < 0.25


# ---------- Synthetic control ----------
def test_synth_weights_on_simplex_and_effect():
    panel = sim.synth_panel(effect=-3.0, seed=12)
    r = ck.synth(panel, "treated", 20, placebo=True)
    assert r.weights.min() >= 0 and r.weights.sum() == pytest.approx(1.0)
    assert r.att == pytest.approx(-3.0, abs=0.8)
    assert r.pre_rmspe < 0.6
    assert r.placebo_pvalue <= 0.1
