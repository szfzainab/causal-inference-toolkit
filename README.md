# causalkit: Causal Inference from Scratch

![tests](https://github.com/szfzainab/causal-inference-toolkit/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Transparent implementations of the core estimators of modern applied economics: difference-in-differences, event studies, instrumental variables, regression discontinuity and synthetic control. Every one is validated against simulated data where the true causal effect is known.**

Most applied work calls these methods through black-box packages. This library builds each one from linear algebra up, so every standard error and every assumption is visible, and then proves that it works.

![Each estimator recovers the known true effect](docs/figures/estimators_vs_truth.png)

| Estimator | True effect | Estimate | 95% CI |
|---|---:|---:|---|
| Two-way FE DiD | 2.00 | 2.036 | [1.848, 2.224] |
| 2SLS (IV) | 1.50 | 1.463 | [1.382, 1.544] |
| Sharp RD (local linear) | 0.40 | 0.347 | [0.257, 0.437] |
| Synthetic control | −3.00 | −2.869 | placebo p = 0.05 (minimum possible with 20 donors) |

*Reproduce with `python examples/run_simulations.py`.*

---

## What's inside

| Module | Method | Key features |
|---|---|---|
| `did.py` | Difference-in-differences | 2×2 DiD, two-way fixed effects (alternating-projections demeaning, works on unbalanced panels), event study with binned endpoints |
| `iv.py` | Two-stage least squares | Correct 2SLS sandwich variance, robust first-stage F, weak-instrument warning, side-by-side naive OLS |
| `rd.py` | Sharp regression discontinuity | Local linear with triangular / uniform / Epanechnikov kernels, bandwidth-sensitivity table |
| `synth.py` | Synthetic control | Simplex-constrained donor weights, RMSPE diagnostics, placebo-in-space p-values |
| `_ols.py` | OLS engine | HC1 robust and CR1 cluster-robust errors, weighted least squares; one shared engine for all estimators |
| `simulate.py` | Data-generating processes | Each DGP builds in the bias the method is meant to fix (selection on levels, ability bias, non-linear running variable) |

## How correctness is verified

`pytest` runs 13 checks on every push (GitHub Actions):

- **Engine accuracy:** coefficients and HC1 / clustered standard errors match `statsmodels` to 1e-6.
- **Unbiasedness:** each estimator's confidence interval contains the true effect.
- **Bias correction:** the naive comparison is shown to be wrong where the method is right (e.g. OLS overstates the return to schooling, 2SLS does not).
- **Inference calibration:** a 100-draw Monte Carlo confirms DiD 95% intervals cover the truth roughly 95% of the time.
- **Identities:** just-identified 2SLS equals the Wald ratio cov(y, z) / cov(d, z) exactly.
- **Diagnostics:** weak instruments are flagged; RD estimates are stable across bandwidths; placebo pre-trends are flat.

## Quick start

```bash
git clone https://github.com/szfzainab/causal-inference-toolkit.git
cd causal-inference-toolkit
pip install -e ".[dev]"
pytest                               # run the validation suite
python examples/run_simulations.py   # regenerate the figure
```

```python
import causalkit as ck
from causalkit import simulate as sim

df = sim.did_panel(effect=2.0)
print(ck.twfe_did(df, "y", "D", "unit", "time"))
# effect = 1.9768 (se 0.0949), 95% CI [1.7908, 2.1629], p = 0.0000, n = 2000

iv = sim.iv_data(effect=1.5)
print(ck.tsls(iv.y, iv.d, iv.z))     # prints 2SLS, naive OLS and first-stage F
```

## Known limitations (deliberate scope)

- TWFE is biased under staggered adoption with heterogeneous effects (Goodman-Bacon 2021). The event study makes this visible; Callaway–Sant'Anna is on the roadmap.
- The RD bandwidth is a transparent rule of thumb, not the MSE-optimal selector of Calonico, Cattaneo & Titiunik (2014). Hence the sensitivity table.
- Synthetic control matches on the outcome path only (no covariate V-matrix optimisation).

## Roadmap

- [ ] Callaway & Sant'Anna (2021) staggered DiD
- [ ] Fuzzy RD and McCrary density test
- [ ] Wild cluster bootstrap for few-cluster inference
- [ ] Real-data replications (Card & Krueger 1994 minimum wage; Abadie et al. 2010 California Prop 99)

## References

Angrist & Pischke (2009) *Mostly Harmless Econometrics* · Abadie, Diamond & Hainmueller (2010) *JASA* · Imbens & Lemieux (2008) *J. Econometrics* · Goodman-Bacon (2021) *J. Econometrics* · Cunningham (2021) *Causal Inference: The Mixtape*

---

Built by **Syeda Zainab Fatima**, BSc Economics, Data & Computer Science, LUMS. Released under the MIT licence.
