"""Reproduce the README figure and results table: each estimator vs. the known truth.

Run:  python examples/run_simulations.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import causalkit as ck
from causalkit import simulate as sim

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
})

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
rows = []

# 1. Event study
df = sim.did_panel(effect=2.0, seed=1, dynamic=True)
es = ck.event_study(df, "y", "unit", "time", "first_treated", leads=5, lags=3)
true = [0 if k < 0 else 2.0 * (1 + 0.5 * k) for k in es.rel_time]
a = ax[0, 0]
a.axhline(0, color=GREY, lw=1)
a.axvline(-0.5, color=GREY, lw=1, ls="--")
a.fill_between(es.rel_time, es.ci_low, es.ci_high, color=BLUE, alpha=0.15, lw=0)
a.plot(es.rel_time, es.estimate, color=BLUE, lw=2, marker="o", ms=6, label="Estimate (95% CI)")
a.plot(es.rel_time, true, color=ORANGE, lw=2, ls="--", label="True effect")
a.set(title="Event-study DiD: flat pre-trends, growing effect",
      xlabel="Periods relative to treatment", ylabel="Effect on outcome")
a.legend(frameon=False)
twfe = ck.twfe_did(sim.did_panel(effect=2.0, seed=1), "y", "D", "unit", "time")
rows.append(("Two-way FE DiD", 2.0, twfe.effect, twfe.ci))

# 2. IV
d = sim.iv_data(effect=1.5, seed=2)
iv = ck.tsls(d.y, d.d, d.z)
a = ax[0, 1]
labels = ["True effect", "Naive OLS", "2SLS (IV)"]
vals = [1.5, iv.ols_effect, iv.effect]
cols = [ORANGE, GREY, BLUE]
a.bar(labels, vals, color=cols, width=0.55)
a.errorbar([2], [iv.effect], yerr=[[iv.effect - iv.ci[0]], [iv.ci[1] - iv.effect]],
           color=INK, capsize=6, lw=1.5)
for i, v in enumerate(vals):
    a.text(i, (iv.ci[1] if i == 2 else v) + 0.06, f"{v:.2f}", ha="center", color=INK)
a.grid(axis="x", visible=False)
a.set(title=f"IV removes ability bias (first-stage F = {iv.first_stage_F:.0f})",
      ylabel="Return to schooling")
rows.append(("2SLS (IV)", 1.5, iv.effect, iv.ci))

# 3. RD
r = sim.rd_data(effect=0.4, seed=3)
rd = ck.rd_sharp(r.y, r.x)
a = ax[1, 0]
bins = np.linspace(-1, 1, 41)
mid = (bins[:-1] + bins[1:]) / 2
means = [r.y[(r.x >= lo) & (r.x < hi)].mean() for lo, hi in zip(bins[:-1], bins[1:])]
a.scatter(mid, means, color=GREY, s=22, zorder=2, label="Binned means")
h = rd.bandwidth
for side in (-1, 1):
    m = (np.sign(r.x) == side) & (np.abs(r.x) <= h)
    w = np.sqrt(np.clip(1 - np.abs(r.x[m]) / h, 0, None))  # same triangular kernel as rd_sharp
    coef = np.polyfit(r.x[m], r.y[m], 1, w=w)
    xs = np.linspace(0, side * h, 50)
    a.plot(xs, np.polyval(coef, xs), color=BLUE, lw=2.5, zorder=3)
a.axvline(0, color=GREY, lw=1, ls="--")
a.set(title=f"Sharp RD: jump = {rd.effect:.2f} (true 0.40)",
      xlabel="Test score (centred at cutoff)", ylabel="Outcome")
rows.append(("Sharp RD", 0.4, rd.effect, rd.ci))

# 4. Synthetic control
p = sim.synth_panel(effect=-3.0, seed=4)
sc = ck.synth(p, "treated", 20)
a = ax[1, 1]
a.plot(p.index, sc.treated_path, color=INK, lw=2, label="Treated unit")
a.plot(p.index, sc.synthetic_path, color=BLUE, lw=2, ls="--", label="Synthetic control")
a.axvline(19.5, color=GREY, lw=1, ls="--")
a.set(title=f"Synthetic control: ATT = {sc.att:.2f} (true -3.00), placebo p = {sc.placebo_pvalue:.2f}",
      xlabel="Time", ylabel="Outcome")
a.title.set_fontsize(9.5)
a.legend(frameon=False)
rows.append(("Synthetic control", -3.0, sc.att, (np.nan, np.nan)))

fig.tight_layout()
fig.savefig(OUT / "estimators_vs_truth.png", dpi=160)

print(f"{'Estimator':<20}{'True':>8}{'Estimate':>10}   95% CI")
for name, t, e, ci in rows:
    ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if not np.isnan(ci[0]) else "(placebo inference)"
    print(f"{name:<20}{t:>8.2f}{e:>10.3f}   {ci_s}")
