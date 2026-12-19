"""Single-equation data checks on HP-filtered gaps (plan tasks P3.9, P3.14).

Plausibility bounds for the P3.15 priors, not final estimates. Gaps and trends
are HP(1600) on the panel; each equation is estimated by 2SLS (OLS where nothing
is endogenous) with Newey-West (Bartlett, 4 lags) standard errors, instrumenting
leads and contemporaneous endogenous terms with lags 1-2 (session-5 decisions):

- beta5 (P3.9)   Y = c + beta1 Y(-1) + beta5 YF                                 OLS, per YF variant
- Okun (eq 20)   UNR_GAP = c + alpha1 UNR_GAP(-1) + alpha2 Y                     OLS (Y does not respond to
                 RES_UNR_GAP)
- Phillips (16)  PIE - PIE(-1) = c + lambda1 (PIE(+1) - PIE(-1)) + lambda2 Y - lambda3 dLZ_GAP
                 (the homogeneity lambda1 + (1-lambda1) = 1 imposed); all three regressors instrumented
- Policy (17)    D = c + g1 D(-1) + b1 (PIE4(+3) - PIETAR) - b2 LS_GAP + b3 Y,  D = DOT_LS - DOT_LS_BAR;
                 gamma1 = g1, gamma2 = b1/(1-g1), gamma3 = b2/(1-g1), gamma4 = b3/(1-g1) (delta method)
- UIP (18)       RS - RS(-1) = c + kappa (A - RS(-1)) + c2 DOT_LS(+1) + c3 DOT_LS(-1),
                 A = RR_US + PIEF(+1) + RR_BAR(+1) - RR_US_BAR(+1); c2 = -kappa psi1, c3 = -kappa (1-psi1)
                 (eq 19 substituted), so psi1 = c2 / (c2 + c3)

Usage:
    beta5_sensitivity(panel, foreign, "1995Q1", "2013Q4")    # DataFrame: variant, beta5, se, beta1, n
    checks(panel, "1995Q1", "2013Q4")                         # DataFrame: equation, parameter, value, se, n
    python -m estimation.single_equation                      # both samples for the loaded panel
"""

import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.filters.hp_filter import hpfilter

HP_LAMBDA = 1600
HAC_LAGS = 4
IV_LAGS = (1, 2)
PIETAR = 2.0


def output_gap(lgdp, lamb=HP_LAMBDA):
    s = lgdp.dropna()
    return hpfilter(s, lamb=lamb)[0].reindex(lgdp.index)


def hp_trend(x, lamb=HP_LAMBDA):
    s = x.dropna()
    return hpfilter(s, lamb=lamb)[1].reindex(x.index)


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


# --- 2SLS with Newey-West errors ---------------------------------------------------------------------

def newey_west(scores, lags=HAC_LAGS):
    """Bartlett-weighted long-run covariance of the rows of `scores` (n x k)."""
    S = scores.T @ scores
    for j in range(1, lags + 1):
        G = scores[j:].T @ scores[:-j]
        S += (1 - j / (lags + 1)) * (G + G.T)
    return S


def iv(y, exog, endog=None, instruments=None, lags=HAC_LAGS):
    """2SLS (OLS when endog is None) with a constant; returns (params Series, cov DataFrame, n)."""
    cols = [y, exog] + ([endog, instruments] if endog is not None else [])
    d = pd.concat(cols, axis=1).dropna()
    yv = d[y.name].to_numpy()
    extra = [d[endog.columns]] if endog is not None else []
    X = np.column_stack([np.ones(len(d)), d[exog.columns], *extra])
    names = ["const", *exog.columns] + (list(endog.columns) if endog is not None else [])
    if endog is None:
        Xh = X
    else:
        Z = np.column_stack([np.ones(len(d)), d[exog.columns], d[instruments.columns]])
        Xh = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    A = np.linalg.inv(Xh.T @ X)
    b = A @ Xh.T @ yv
    u = yv - X @ b
    V = A @ newey_west(Xh * u[:, None], lags) @ A.T
    return pd.Series(b, names), pd.DataFrame(V, names, names), len(d)


def _lags(frame, lags=IV_LAGS):
    return pd.concat({f"{c}_l{k}": frame[c].shift(k) for c in frame.columns for k in lags}, axis=1)


def _delta(f, b, V):
    """Value and delta-method s.e. of f(b) (numerical gradient)."""
    v = f(b)
    g = np.array([(f(b + e) - f(b - e)) / (2 * 1e-6) for e in np.eye(len(b)) * 1e-6])
    return float(v), float(np.sqrt(max(g @ V.to_numpy() @ g, 0.0)))


# --- equations on model-named series ------------------------------------------------------------------

def okun(s):
    b, V, n = iv(s["UNR_GAP"].rename("y"), pd.DataFrame({"lag": s["UNR_GAP"].shift(1), "Y": s["Y"]}))
    return {"alpha1": (b["lag"], np.sqrt(V.loc["lag", "lag"])), "alpha2": (b["Y"], np.sqrt(V.loc["Y", "Y"])),
            "n": n}


def phillips(s):
    pie, dlz = s["PIE"], s["LZ_GAP"].diff()
    y = (pie - pie.shift(1)).rename("y")
    endog = pd.DataFrame({"lead": pie.shift(-1) - pie.shift(1), "Y": s["Y"], "dLZ": dlz})
    inst = _lags(pd.DataFrame({"dpie": pie - pie.shift(1), "Y": s["Y"], "dLZ": dlz}))
    b, V, n = iv(y, pd.DataFrame(index=s.index), endog, inst)
    se = np.sqrt(np.diag(V))
    return {"lambda1": (b["lead"], se[1]), "lambda2": (b["Y"], se[2]), "lambda3": (-b["dLZ"], se[3]), "n": n}


def policy_rule(s, pietar=PIETAR):
    D = (s["DOT_LS"] - s["DOT_LS_BAR"]).rename("y")
    gap_pie = s["PIE4"].shift(-3) - pietar
    exog = pd.DataFrame({"lag": D.shift(1)})
    endog = pd.DataFrame({"pie": gap_pie, "lsgap": -s["LS_GAP"], "Y": s["Y"]})
    inst = _lags(pd.DataFrame({"pie4": s["PIE4"], "lsgap": s["LS_GAP"], "Y": s["Y"]}))
    b, V, n = iv(D, exog, endog, inst)
    idx = [list(b.index).index(k) for k in ("lag", "pie", "lsgap", "Y")]
    bb, VV = b.iloc[idx].to_numpy(), V.iloc[idx, idx]
    out = {"gamma1": (bb[0], float(np.sqrt(VV.iloc[0, 0])))}
    for j, k in ((1, "gamma2"), (2, "gamma3"), (3, "gamma4")):
        out[k] = _delta(lambda v, j=j: v[j] / (1 - v[0]), bb, VV)
    out["n"] = n
    return out


def uip(s):
    rs = s["RS"]
    a = s["RR_US"] + s["PIEF"].shift(-1) + s["RR_BAR"].shift(-1) - s["RR_US_BAR"].shift(-1)
    y = (rs - rs.shift(1)).rename("y")
    exog = pd.DataFrame({"dls_lag": s["DOT_LS"].shift(1)})
    endog = pd.DataFrame({"gap": a - rs.shift(1), "dls_lead": s["DOT_LS"].shift(-1)})
    inst = _lags(pd.DataFrame({"a": a.shift(1) - rs.shift(1), "dls": s["DOT_LS"], "rs": rs.diff()}))
    b, V, n = iv(y, exog, endog, inst)
    idx = [list(b.index).index(k) for k in ("gap", "dls_lead", "dls_lag")]
    bb, VV = b.iloc[idx].to_numpy(), V.iloc[idx, idx]
    return {"kappa": (bb[0], float(np.sqrt(VV.iloc[0, 0]))),
            "psi1": _delta(lambda v: v[1] / (v[1] + v[2]), bb, VV), "n": n}


# --- from the panel -----------------------------------------------------------------------------------

def hp_series(panel, start=None, end=None):
    """Model-named series from the panel; gaps and trends by HP(1600) over start..end."""
    p = panel.loc[start:end]
    lz = p["LS"] - p["LCPIF"] + p["LCPI"]
    pie = 4 * p["LCPI"].diff()
    ls_bar = hp_trend(p["LS"])
    unr = p["UNR"]
    rr = p["RS"] - pie.shift(-1)
    return pd.DataFrame({
        "Y": output_gap(p["LGDP"]), "UNR_GAP": unr - hp_trend(unr), "PIE": pie,
        "PIE4": p["LCPI"].diff(4), "LZ_GAP": lz - hp_trend(lz), "DOT_LS": 4 * p["LS"].diff(),
        "DOT_LS_BAR": 4 * ls_bar.diff(), "LS_GAP": p["LS"] - ls_bar, "RS": p["RS"],
        "RR_BAR": hp_trend(rr), "RR_US": p["RR_US"], "RR_US_BAR": p["RR_US_BAR"],
        "PIEF": 4 * p["LCPIF"].diff()})


EQUATIONS = {"okun": okun, "phillips": phillips, "policy_rule": policy_rule, "uip": uip}


def checks(panel, start=None, end=None, series=None):
    """Long frame: equation, parameter, value, se, n (P3.14)."""
    s = hp_series(panel, start, end) if series is None else series
    rows = []
    for eq, f in EQUATIONS.items():
        r = f(s)
        n = r.pop("n")
        rows += [{"equation": eq, "parameter": k, "value": float(v), "se": float(se), "n": n}
                 for k, (v, se) in r.items()]
    return pd.DataFrame(rows)


def main(argv=None):
    from data.panel import load_panel
    from estimation.samples import load_samples

    panel = load_panel()
    for name, (start, end) in load_samples()[0].items():
        print(f"Single-equation checks, {name} sample {start}-{end or panel.index[-1]}:")
        print(checks(panel, start, end).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
