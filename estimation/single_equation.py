"""Single-equation data checks on HP-filtered gaps (plan tasks P3.9, P3.14).

So far: the sensitivity of beta5 (foreign demand in the IS curve, eq 10) to the
YF construction (P3.9). OLS with Newey-West errors of

    Y_t = c + beta1 * Y_{t-1} + beta5 * YF_t + e_t,    Y = HP(1600) gap of LGDP

for each YF variant in the foreign panel. A plausibility check, not an estimate:
the forward term, the real-rate and REER gaps are left out (P3.14 adds them).

Usage:
    beta5_sensitivity(panel, foreign, "1995Q1", "2013Q4")    # DataFrame: variant, beta5, se, beta1, n
"""

import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.filters.hp_filter import hpfilter

HP_LAMBDA = 1600
HAC_LAGS = 4


def output_gap(lgdp, lamb=HP_LAMBDA):
    s = lgdp.dropna()
    return hpfilter(s, lamb=lamb)[0].reindex(lgdp.index)


def beta5_sensitivity(panel, foreign, start=None, end=None):
    """beta5 and its HAC s.e. for the panel YF and every YF_* variant of the foreign panel."""
    y = output_gap(panel["LGDP"])
    variants = {"YF (panel)": panel["YF"], **{c: foreign[c] for c in foreign.columns if c.startswith("YF_")}}
    rows = []
    for name, yf in variants.items():
        d = pd.DataFrame({"y": y, "y1": y.shift(1), "yf": yf}).loc[start:end].dropna()
        X = sm.add_constant(d[["y1", "yf"]])
        fit = sm.OLS(d["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
        rows.append({"variant": name, "beta5": fit.params["yf"], "se": fit.bse["yf"],
                     "beta1": fit.params["y1"], "n": int(fit.nobs)})
    return pd.DataFrame(rows)
